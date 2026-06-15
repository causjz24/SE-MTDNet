"""
Data augmentation utilities for paired image-mask segmentation datasets.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageEnhance
from scipy.ndimage import rotate


SUPPORTED_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


def adjust_brightness(image: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Brightness(image).enhance(factor)


def add_gaussian_noise(image: Image.Image, sigma: float, mean: float = 0.0) -> Image.Image:
    image_array = np.asarray(image).astype(np.float32)
    noise = np.random.normal(mean, sigma, image_array.shape)
    noisy_image = np.clip(image_array + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_image)


def apply_mean_filter(image: Image.Image, kernel_size: int = 3) -> Image.Image:
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")

    image_array = np.asarray(image)
    kernel = np.ones((kernel_size, kernel_size), np.float32) / float(kernel_size * kernel_size)
    filtered = cv2.filter2D(image_array, -1, kernel)
    return Image.fromarray(filtered)


def rotate_array(image: Image.Image, angle: float, is_mask: bool = False) -> Image.Image:
    image_array = np.asarray(image)
    interpolation_order = 0 if is_mask else 1
    rotated = rotate(
        image_array,
        angle=angle,
        reshape=False,
        order=interpolation_order,
        mode="nearest",
    )
    return Image.fromarray(np.clip(rotated, 0, 255).astype(np.uint8))


def iter_image_files(folder: Path) -> Iterable[Path]:
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path


def save_pair(
    image: Image.Image,
    mask: Image.Image,
    prefix: str,
    filename: str,
    output_image_dir: Path,
    output_mask_dir: Path,
) -> None:
    image.save(output_image_dir / f"{prefix}_{filename}")
    mask.save(output_mask_dir / f"{prefix}_{filename}")


def augment_dataset(
    image_dir: Path,
    mask_dir: Path,
    output_image_dir: Path,
    output_mask_dir: Path,
    brightness_factor: float = 1.5,
    noise_sigma: float = 25.0,
    rotation_angle: float = 45.0,
    kernel_size: int = 3,
) -> None:
    output_image_dir.mkdir(parents=True, exist_ok=True)
    output_mask_dir.mkdir(parents=True, exist_ok=True)

    image_files = list(iter_image_files(image_dir))
    if not image_files:
        raise FileNotFoundError(f"No supported image files found in: {image_dir}")

    processed = 0
    skipped = 0

    for image_path in image_files:
        mask_path = mask_dir / image_path.name
        if not mask_path.exists():
            print(f"Skipping {image_path.name}: matching mask not found.")
            skipped += 1
            continue

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)

        save_pair(
            image.rotate(180),
            mask.rotate(180),
            "rotated180",
            image_path.name,
            output_image_dir,
            output_mask_dir,
        )

        save_pair(
            adjust_brightness(image, brightness_factor),
            mask,
            "brightened",
            image_path.name,
            output_image_dir,
            output_mask_dir,
        )

        save_pair(
            rotate_array(image, rotation_angle, is_mask=False),
            rotate_array(mask, rotation_angle, is_mask=True),
            f"rotated{int(rotation_angle)}",
            image_path.name,
            output_image_dir,
            output_mask_dir,
        )

        save_pair(
            add_gaussian_noise(image, sigma=noise_sigma),
            mask,
            "noised",
            image_path.name,
            output_image_dir,
            output_mask_dir,
        )

        save_pair(
            apply_mean_filter(image, kernel_size=kernel_size),
            mask,
            "filtered",
            image_path.name,
            output_image_dir,
            output_mask_dir,
        )

        processed += 1

    print(f"Augmentation completed. Processed: {processed}, skipped: {skipped}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Augment paired image and mask datasets.")
    parser.add_argument("--image-dir", type=Path, required=True, help="Input image directory.")
    parser.add_argument("--mask-dir", type=Path, required=True, help="Input mask directory.")
    parser.add_argument(
        "--output-image-dir",
        type=Path,
        default=None,
        help="Output image directory. Defaults to --image-dir.",
    )
    parser.add_argument(
        "--output-mask-dir",
        type=Path,
        default=None,
        help="Output mask directory. Defaults to --mask-dir.",
    )
    parser.add_argument("--brightness-factor", type=float, default=1.5)
    parser.add_argument("--noise-sigma", type=float, default=25.0)
    parser.add_argument("--rotation-angle", type=float, default=45.0)
    parser.add_argument("--kernel-size", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    augment_dataset(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        output_image_dir=args.output_image_dir or args.image_dir,
        output_mask_dir=args.output_mask_dir or args.mask_dir,
        brightness_factor=args.brightness_factor,
        noise_sigma=args.noise_sigma,
        rotation_angle=args.rotation_angle,
        kernel_size=args.kernel_size,
    )


if __name__ == "__main__":
    main()
