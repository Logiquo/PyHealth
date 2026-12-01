"""Unit tests for GAN PyHealth 2.0 migration.

This module tests the GAN model implementation for compatibility with
PyHealth 2.0 BaseSampleDataset and Trainer.

Test Cases:
1. Model initialization with SampleDataset
2. Forward pass returns correct tensor shapes
3. Discriminator and generator architectures
4. Generate method produces valid images
5. Compatibility with different image sizes (32x32, 64x64, 128x128)
"""

import unittest
import tempfile
import os
from pathlib import Path

import torch
import numpy as np
from PIL import Image

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import GAN


class TestGAN(unittest.TestCase):
    """Test suite for GAN model."""

    @classmethod
    def setUpClass(cls):
        """Create temporary test images."""
        cls.temp_dir = tempfile.mkdtemp()
        cls.test_images_rgb = []
        cls.test_images_gray = []

        # Create RGB test images (64x64)
        for i in range(8):
            img_array = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            img_path = os.path.join(cls.temp_dir, f"test_rgb_{i}.png")
            Image.fromarray(img_array).save(img_path)
            cls.test_images_rgb.append(img_path)

            # Create grayscale test image
            gray_array = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
            gray_path = os.path.join(cls.temp_dir, f"test_gray_{i}.png")
            Image.fromarray(gray_array).save(gray_path)
            cls.test_images_gray.append(gray_path)

        # Create smaller images (32x32)
        cls.test_images_32 = []
        for i in range(4):
            img_array = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
            img_path = os.path.join(cls.temp_dir, f"test_32_{i}.png")
            Image.fromarray(img_array).save(img_path)
            cls.test_images_32.append(img_path)

    @classmethod
    def tearDownClass(cls):
        """Clean up temporary files."""
        import shutil
        shutil.rmtree(cls.temp_dir)

    def test_init_with_dataset(self):
        """Test GAN initialization with valid Dataset."""
        samples = [
            {"image": img, "label": i % 2, "patient_id": f"p{i}"}
            for i, img in enumerate(self.test_images_rgb[:4])
        ]
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={"image": ("image", {"image_size": 64, "mode": "RGB"})},
            output_schema={"label": "binary"},
            dataset_name="gan-test-init",
        )

        model = GAN(dataset, hidden_dim=64)
        self.assertIsInstance(model, GAN)
        self.assertEqual(model.hidden_dim, 64)
        self.assertEqual(model.feature_key, "image")

    def test_forward_pass_shapes(self):
        """Test that forward pass returns correct tensor shapes."""
        samples = [
            {"image": img, "label": i % 2, "patient_id": f"p{i}"}
            for i, img in enumerate(self.test_images_rgb[:4])
        ]
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={"image": ("image", {"image_size": 64, "mode": "RGB"})},
            output_schema={"label": "binary"},
            dataset_name="gan-test-forward",
        )

        model = GAN(dataset, hidden_dim=64)
        loader = get_dataloader(dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))

        result = model(**batch)

        # Check required keys
        self.assertIn("loss", result)
        self.assertIn("y_prob", result)
        self.assertIn("y_true", result)

        # Check shapes
        self.assertEqual(result["y_prob"].shape, (2, 3, 64, 64))
        self.assertEqual(result["y_true"].shape, (2, 3, 64, 64))

        # Check loss is scalar
        self.assertEqual(result["loss"].dim(), 0)

    def test_generate_method(self):
        """Test image generation."""
        samples = [
            {"image": img, "label": i % 2, "patient_id": f"p{i}"}
            for i, img in enumerate(self.test_images_rgb[:2])
        ]
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={"image": ("image", {"image_size": 64, "mode": "RGB"})},
            output_schema={"label": "binary"},
            dataset_name="gan-test-generate",
        )

        model = GAN(dataset, hidden_dim=64)
        generated = model.generate(num_samples=5)

        self.assertEqual(generated.shape, (5, 3, 64, 64))
        # Check values are in valid range [0, 1] for Sigmoid output
        self.assertTrue((generated >= 0).all())
        self.assertTrue((generated <= 1).all())

    def test_different_image_sizes(self):
        """Test GAN with different image sizes."""
        sizes = [
            (32, 3),
            (64, 3),
            (128, 3),
        ]

        for size, channels in sizes:
            with self.subTest(size=size):
                # Create images of specified size
                temp_files = []
                for i in range(2):
                    img_array = np.random.randint(0, 255, (size, size, channels), dtype=np.uint8)

                    img_path = os.path.join(self.temp_dir, f"test_{size}_{i}.png")
                    if channels == 3:
                        Image.fromarray(img_array).save(img_path)
                    else:
                        Image.fromarray(img_array.squeeze()).save(img_path)
                    temp_files.append(img_path)

                mode = "RGB" if channels == 3 else "L"
                samples = [
                    {"image": img, "label": i % 2, "patient_id": f"p{i}"}
                    for i, img in enumerate(temp_files)
                ]

                dataset = create_sample_dataset(
                    samples=samples,
                    input_schema={"image": ("image", {"image_size": size, "mode": mode})},
                    output_schema={"label": "binary"},
                    dataset_name=f"gan-test-{size}",
                )

                model = GAN(dataset, hidden_dim=64)
                generated = model.generate(num_samples=2)

                self.assertEqual(generated.shape[2:], (size, size))

    def test_discriminate_method(self):
        """Test discriminator method."""
        samples = [
            {"image": img, "label": i % 2, "patient_id": f"p{i}"}
            for i, img in enumerate(self.test_images_rgb[:2])
        ]
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={"image": ("image", {"image_size": 64, "mode": "RGB"})},
            output_schema={"label": "binary"},
            dataset_name="gan-test-discrim",
        )

        model = GAN(dataset, hidden_dim=64)

        # Test with real images
        loader = get_dataloader(dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        real_pred = model.discriminate(batch["image"])
        self.assertEqual(real_pred.shape, (2, 1))
        self.assertTrue((real_pred >= 0).all())
        self.assertTrue((real_pred <= 1).all())

        # Test with generated images
        fake_images = model.generate_fake(2)
        fake_pred = model.discriminate(fake_images)
        self.assertEqual(fake_pred.shape, (2, 1))

    def test_generate_fake_method(self):
        """Test generate_fake method."""
        samples = [
            {"image": img, "label": i % 2, "patient_id": f"p{i}"}
            for i, img in enumerate(self.test_images_rgb[:2])
        ]
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={"image": ("image", {"image_size": 64, "mode": "RGB"})},
            output_schema={"label": "binary"},
            dataset_name="gan-test-fake",
        )

        model = GAN(dataset, hidden_dim=64)
        fake_images = model.generate_fake(4)

        self.assertEqual(fake_images.shape, (4, 3, 64, 64))

    def test_single_channel_image(self):
        """Test with grayscale images."""
        samples = [
            {"image": img, "label": i % 2, "patient_id": f"p{i}"}
            for i, img in enumerate(self.test_images_gray[:4])
        ]
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={"image": ("image", {"image_size": 64, "mode": "L"})},
            output_schema={"label": "binary"},
            dataset_name="gan-test-gray",
        )

        model = GAN(dataset, hidden_dim=64)
        self.assertEqual(model.channels, 1)

        loader = get_dataloader(dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))

        result = model(**batch)
        self.assertEqual(result["y_prob"].shape, (2, 1, 64, 64))

    def test_device_handling(self):
        """Test model device handling."""
        samples = [
            {"image": img, "label": i % 2, "patient_id": f"p{i}"}
            for i, img in enumerate(self.test_images_rgb[:2])
        ]
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={"image": ("image", {"image_size": 64, "mode": "RGB"})},
            output_schema={"label": "binary"},
            dataset_name="gan-test-device",
        )

        model = GAN(dataset, hidden_dim=64)

        # Check device property exists
        self.assertEqual(model.device, model._dummy_param.device)

        # Test forward pass on correct device
        loader = get_dataloader(dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))

        result = model(**batch)
        self.assertEqual(result["y_prob"].device, model.device)


if __name__ == "__main__":
    unittest.main(verbosity=2)