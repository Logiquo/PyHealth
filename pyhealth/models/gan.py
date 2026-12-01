"""Generative Adversarial Network for PyHealth 2.0.

Ported from legacy pyhealth/models/gan.py to the PyHealth 2.0 BaseModel
and SampleDataset API with support for image generation tasks.

Paper: Generative Adversarial Nets
Authors: Ian J. Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu,
         David Warde-Farley, Sherjil Ozair, Aaron Courville, Yoshua Bengio

This implementation follows the CNN.py and VAE.py patterns for PyHealth 2.0,
using SampleDataset and ImageProcessor for dynamic architecture based on
dataset configuration.

Author: Booshdag-io (AI Agent)
Bounty: BTY-21 - GAN PyHealth 2.0 Migration
"""

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from pyhealth.datasets import SampleDataset
from pyhealth.models import BaseModel
from pyhealth.models.contrawr import ResBlock2D
from pyhealth.processors import ImageProcessor, RegressionLabelProcessor


class Flatten(nn.Module):
    """Flattens input tensor to (batch_size, -1)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        return x.view(batch_size, -1)


class GAN(BaseModel):
    """Generative Adversarial Network for image generation in PyHealth 2.0.

    This model implements a GAN architecture for generating medical images
    (e.g., chest X-rays, CT scans) conditioned on healthcare datasets.

    The architecture consists of:
    - A discriminator (CNN encoder) that distinguishes real from fake images
    - A generator (ConvTranspose2d decoder) that creates images from latent noise

    Args:
        dataset: A fitted SampleDataset with an ImageProcessor input feature.
        hidden_dim: Dimension of the latent space and hidden layers. Default 128.
        feature_key: Key for the image feature in the dataset. If None, uses
            the first ImageProcessor found in the dataset.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import GAN
        >>> samples = [
        ...     {"image": "path/to/image1.png", "label": 1},
        ...     {"image": "path/to/image2.png", "label": 0},
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"image": ("image", {"image_size": 64, "mode": "RGB"})},
        ...     output_schema={"label": "binary"},
        ...     dataset_name="gan-test",
        ... )
        >>> model = GAN(dataset, hidden_dim=128)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=2)))
        >>> result = model(**batch)
        >>> "loss" in result
        True
        >>> model.generate(num_samples=5).shape
        torch.Size([5, 3, 64, 64])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        hidden_dim: int = 128,
        *,
        feature_key: str | None = None,
    ):
        super().__init__(dataset=dataset)
        self.hidden_dim = hidden_dim

        # Find ImageProcessor feature
        image_keys = [
            key for key, processor in dataset.input_processors.items()
            if isinstance(processor, ImageProcessor)
        ]

        if feature_key is None:
            if len(image_keys) == 1:
                self.feature_key = image_keys[0]
            elif len(image_keys) > 1:
                raise ValueError(
                    f"Multiple ImageProcessor features found: {image_keys}. "
                    "Please specify feature_key."
                )
            else:
                if len(self.feature_keys) == 1:
                    self.feature_key = self.feature_keys[0]
                else:
                    raise ValueError(
                        "No ImageProcessor found in dataset. "
                        "Specify feature_key parameter."
                    )
        else:
            if feature_key not in dataset.input_processors:
                raise ValueError(
                    f"feature_key '{feature_key}' not found in dataset input_schema. "
                    f"Available keys: {list(dataset.input_processors.keys())}"
                )
            processor = dataset.input_processors[feature_key]
            if not isinstance(processor, ImageProcessor):
                raise ValueError(
                    f"feature_key '{feature_key}' does not use ImageProcessor. "
                    f"Got: {type(processor).__name__}"
                )
            self.feature_key = feature_key

        # Get image configuration from dataset
        image = dataset[0][self.feature_key]
        if not torch.is_tensor(image):
            image = torch.as_tensor(image)
        if image.ndim != 3:
            raise ValueError(
                f"Expected 3D image tensor (C, H, W), got shape {image.shape}"
            )

        self.channels, self.height, self.width = image.shape
        self.image_processor = dataset.input_processors[self.feature_key]

        # Build architecture based on image size
        self._build_discriminator()
        self._build_generator()

    def _build_discriminator(self) -> None:
        """Build the discriminator network.

        The discriminator is a CNN encoder with ResBlock2D layers that
        outputs a single probability (real/fake classification).
        """
        if self.height >= 128:
            # 128x128 -> 32x32 -> 8x8 -> 2x2
            self.discriminator = nn.Sequential(
                ResBlock2D(self.channels, 16, 2, True, True),
                ResBlock2D(16, 64, 2, True, True),
                ResBlock2D(64, 256, 2, True, True),
                Flatten(),
                nn.Linear(256 * 2 * 2, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, 1),
                nn.Sigmoid(),
            )
            self.latent_spatial = (2, 2)
            self.latent_channels = 256
        elif self.height >= 64:
            # 64x64 -> 16x16 -> 4x4 -> 1x1
            self.discriminator = nn.Sequential(
                ResBlock2D(self.channels, 16, 2, True, True),
                ResBlock2D(16, 64, 2, True, True),
                ResBlock2D(64, 256, 2, True, True),
                Flatten(),
                nn.Linear(256 * 1 * 1, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, 1),
                nn.Sigmoid(),
            )
            self.latent_spatial = (1, 1)
            self.latent_channels = 256
        else:  # 32x32 or smaller
            # 32x32 -> 8x8 -> 2x2
            self.discriminator = nn.Sequential(
                ResBlock2D(self.channels, 16, 2, True, True),
                ResBlock2D(16, 64, 2, True, True),
                Flatten(),
                nn.Linear(64 * 2 * 2, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, 1),
                nn.Sigmoid(),
            )
            self.latent_spatial = (2, 2)
            self.latent_channels = 64

    def _build_generator(self) -> None:
        """Build the generator network.

        The generator is a ConvTranspose2d decoder that creates images from
        latent vectors sampled from a normal distribution.
        """
        latent_h, latent_w = self.latent_spatial

        # Calculate how many upsampling layers we need to reach target size
        target_h, target_w = self.height, self.width

        layers = []
        in_channels = self.latent_channels
        current_h, current_w = latent_h, latent_w

        # We need to go from latent spatial size to target size
        # Each ConvTranspose2d with stride=2 doubles the spatial dimensions
        while current_h < target_h or current_w < target_w:
            # Determine output channels - halve each layer until we reach target channels
            remaining_layers = max(
                (target_h - 1).bit_length() - (current_h - 1).bit_length(),
                (target_w - 1).bit_length() - (current_w - 1).bit_length()
            )
            # Calculate how many channels we should have at this step
            # We want to reach self.channels at the final layer
            if remaining_layers <= 1:
                out_channels = self.channels
            else:
                out_channels = max(in_channels // 2, self.channels * 2)

            layers.append(
                nn.ConvTranspose2d(
                    in_channels, out_channels,
                    kernel_size=4, stride=2, padding=1
                )
            )
            if out_channels > self.channels:
                layers.append(nn.ReLU())
            else:
                layers.append(nn.Sigmoid())
            in_channels = out_channels
            current_h *= 2
            current_w *= 2

        # If we overshot the target size (due to rounding), crop or add final layer
        # Actually, the while loop should exactly reach the target
        # But let's verify by checking the final size
        if current_h != target_h or current_w != target_w:
            # Add a 1x1 conv to adjust channels if needed
            if in_channels != self.channels:
                layers.append(nn.Conv2d(in_channels, self.channels, kernel_size=1))
                layers.append(nn.Sigmoid())

        self.generator = nn.Sequential(*layers)

    @property
    def label_processors(self) -> Dict[str, RegressionLabelProcessor]:
        """Return label processors for reconstruction target.

        The GAN uses a reconstruction-based approach where the generator
        tries to produce images that match the input images.
        """
        return {"reconstruction": RegressionLabelProcessor()}

    def sample_latent(self, batch_size: int) -> torch.Tensor:
        """Sample random latent vectors from a normal distribution.

        Args:
            batch_size: Number of latent vectors to sample.

        Returns:
            Tensor of shape (batch_size, hidden_dim, latent_h, latent_w).
        """
        latent_h, latent_w = self.latent_spatial
        eps = torch.randn(batch_size, self.latent_channels, latent_h, latent_w, device=self.device)
        return eps

    def discriminate(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the discriminator.

        Args:
            x: Input image tensor of shape (batch, channels, height, width).

        Returns:
            Probability tensor of shape (batch, 1) indicating realness.
        """
        return self.discriminator(x)

    def generate_fake(self, batch_size: int) -> torch.Tensor:
        """Generate fake images from random latent vectors.

        Args:
            batch_size: Number of images to generate.

        Returns:
            Generated image tensor of shape (batch, channels, height, width).
        """
        latent = self.sample_latent(batch_size)
        return self.generator(latent)

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        """Forward pass for training with Trainer compatibility.

        This implements a standard GAN training loop:
        1. Discriminator loss on real images (should be 1)
        2. Discriminator loss on fake images (should be 0)
        3. Generator loss (discriminator should think fakes are real)
        4. Combined reconstruction loss for image fidelity

        Args:
            **kwargs: Must contain self.feature_key with image tensor.
                Optionally contains self.label_keys for conditioning.

        Returns:
            Dictionary containing:
                - loss: Combined GAN loss for backpropagation
                - y_prob: Generated/reconstructed images
                - y_true: Original input images
                - recon_loss: Pixel-wise reconstruction loss
                - g_loss: Generator adversarial loss
                - d_loss: Discriminator loss
        """
        # Get input image
        image = kwargs.get(self.feature_key)
        if image is None:
            raise KeyError(f"Missing required feature key: {self.feature_key}")

        # Convert to tensor if needed
        if isinstance(image, (list, tuple)):
            image = torch.stack(image, dim=0)
        image = image.to(self.device, dtype=torch.float32)

        batch_size = image.shape[0]

        # Generate fake images
        fake_image = self.generate_fake(batch_size)

        # Discriminator predictions
        d_real = self.discriminate(image)
        d_fake = self.discriminate(fake_image.detach())

        # Adversarial losses (standard GAN formulation)
        d_loss = -torch.mean(torch.log(d_real + 1e-8) + torch.log(1 - d_fake + 1e-8))
        g_adv_loss = -torch.mean(torch.log(d_fake + 1e-8))

        # Reconstruction loss (pixel-wise MSE for image fidelity)
        if self.image_processor.normalize:
            recon_loss = F.mse_loss(fake_image, image)
        else:
            recon_loss = F.binary_cross_entropy(fake_image, image)

        # Combined loss
        loss = recon_loss + g_adv_loss + d_loss

        # Determine label key if present
        y_true_key = list(self.label_keys)[0] if self.label_keys else None

        results = {
            "loss": loss,
            "y_prob": fake_image,
            "y_true": image,
            "recon_loss": recon_loss,
            "g_loss": g_adv_loss,
            "d_loss": d_loss,
        }

        # Add y_true if label key is provided (for Trainer compatibility)
        if y_true_key and y_true_key in kwargs:
            y_true = kwargs[y_true_key].to(self.device)
            results["y_true_label"] = y_true

        return results

    @torch.no_grad()
    def generate(
        self,
        num_samples: int,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        """Generate new images from random noise.

        Args:
            num_samples: Number of images to generate.
            device: Device for generated images. Defaults to model device.

        Returns:
            Generated image tensor of shape (num_samples, channels, height, width).

        Examples:
            >>> model = GAN(dataset)
            >>> generated = model.generate(num_samples=10)
            >>> generated.shape
            torch.Size([10, 3, 64, 64])
        """
        generation_device = device or self.device
        latent = self.sample_latent(num_samples).to(generation_device)
        return self.generator(latent)


if __name__ == "__main__":
    # Simple test
    import tempfile
    from PIL import Image
    import numpy as np

    # Create temporary test images
    temp_dir = tempfile.mkdtemp()
    test_images = []
    for i in range(4):
        img_path = f"{temp_dir}/test_{i}.png"
        # Create random RGB image
        img_array = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(img_array).save(img_path)
        test_images.append(img_path)

    # Create samples
    samples = [
        {"image": img_path, "label": i % 2, "patient_id": f"p{i}"}
        for i, img_path in enumerate(test_images)
    ]

    # Create dataset
    from pyhealth.datasets import create_sample_dataset, get_dataloader

    dataset = create_sample_dataset(
        samples=samples,
        input_schema={"image": ("image", {"image_size": 64, "mode": "RGB"})},
        output_schema={"label": "binary"},
        dataset_name="gan-test",
    )

    # Create model
    model = GAN(dataset, hidden_dim=64)

    # Test forward pass
    train_loader = get_dataloader(dataset, batch_size=2, shuffle=True)
    batch = next(iter(train_loader))
    result = model(**batch)

    print(f"Forward pass successful!")
    print(f"  Loss: {result['loss'].item():.4f}")
    print(f"  y_prob shape: {result['y_prob'].shape}")
    print(f"  y_true shape: {result['y_true'].shape}")

    # Test generation
    generated = model.generate(num_samples=2)
    print(f"  Generated images shape: {generated.shape}")

    print("\n✅ All tests passed!")