"""
Crop GeoTIFF images into overlapping patches.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from osgeo import gdal


def read_tif(file_path: str):
    """Open a GeoTIFF dataset with GDAL."""
    dataset = gdal.Open(file_path)
    if dataset is None:
        raise FileNotFoundError(f"Unable to open file: {file_path}")
    return dataset


def get_gdal_datatype(array: np.ndarray):
    """Infer the GDAL data type from a NumPy array."""
    dtype_name = array.dtype.name
    if "int8" in dtype_name or dtype_name == "uint8":
        return gdal.GDT_Byte
    if "int16" in dtype_name or dtype_name == "uint16":
        return gdal.GDT_UInt16
    return gdal.GDT_Float32


def update_geotransform(geotransform, x_offset: int, y_offset: int):
    """Update the geotransform according to the crop offset."""
    origin_x = geotransform[0] + x_offset * geotransform[1] + y_offset * geotransform[2]
    origin_y = geotransform[3] + x_offset * geotransform[4] + y_offset * geotransform[5]
    return (origin_x, geotransform[1], geotransform[2], origin_y, geotransform[4], geotransform[5])


def write_tiff(array: np.ndarray, geotransform, projection: str, output_path: str):
    """Write a single-band or multi-band array to a GeoTIFF file."""
    if array.ndim == 2:
        bands = 1
        height, width = array.shape
    elif array.ndim == 3:
        bands, height, width = array.shape
    else:
        raise ValueError(f"Unsupported array shape: {array.shape}")

    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(output_path, int(width), int(height), int(bands), get_gdal_datatype(array))
    if dataset is None:
        raise RuntimeError(f"Unable to create output file: {output_path}")

    dataset.SetGeoTransform(geotransform)
    dataset.SetProjection(projection)

    if bands == 1:
        dataset.GetRasterBand(1).WriteArray(array)
    else:
        for band_index in range(bands):
            dataset.GetRasterBand(band_index + 1).WriteArray(array[band_index])

    dataset.FlushCache()
    dataset = None


def crop_array(array: np.ndarray, x_offset: int, y_offset: int, crop_size: int):
    """Crop a patch from a single-band or multi-band array."""
    if array.ndim == 2:
        return array[y_offset:y_offset + crop_size, x_offset:x_offset + crop_size]
    return array[:, y_offset:y_offset + crop_size, x_offset:x_offset + crop_size]


def generate_offsets(length: int, crop_size: int, repetition_rate: float):
    """Generate crop offsets along one image dimension."""
    if length < crop_size:
        raise ValueError(f"Image dimension {length} is smaller than crop size {crop_size}.")

    stride = int(crop_size * (1 - repetition_rate))
    if stride <= 0:
        raise ValueError("The repetition rate must be smaller than 1.0.")

    offsets = list(range(0, length - crop_size + 1, stride))
    last_offset = length - crop_size
    if offsets[-1] != last_offset:
        offsets.append(last_offset)
    return offsets


def crop_tif(input_path: str, output_dir: str, crop_size: int, repetition_rate: float):
    """Crop a GeoTIFF into overlapping patches."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = read_tif(input_path)
    width = dataset.RasterXSize
    height = dataset.RasterYSize
    projection = dataset.GetProjection()
    geotransform = dataset.GetGeoTransform()
    image = dataset.ReadAsArray(0, 0, width, height)

    x_offsets = generate_offsets(width, crop_size, repetition_rate)
    y_offsets = generate_offsets(height, crop_size, repetition_rate)

    patch_id = 1
    for y_offset in y_offsets:
        for x_offset in x_offsets:
            cropped = crop_array(image, x_offset, y_offset, crop_size)
            patch_transform = update_geotransform(geotransform, x_offset, y_offset)
            output_path = output_dir / f"{patch_id}.tif"
            write_tiff(cropped, patch_transform, projection, str(output_path))
            patch_id += 1

    print(f"Finished cropping. Total patches: {patch_id - 1}. Output directory: {output_dir}")


# Backward-compatible aliases for older scripts.
readTif = read_tif
writeTiff = write_tiff
TifCrop = crop_tif


def parse_args():
    parser = argparse.ArgumentParser(description="Crop a GeoTIFF into overlapping patches.")
    parser.add_argument("--input", required=True, help="Path to the input GeoTIFF file.")
    parser.add_argument("--output", required=True, help="Directory used to save cropped patches.")
    parser.add_argument("--crop-size", type=int, default=512, help="Patch size in pixels.")
    parser.add_argument("--repetition-rate", type=float, default=0.2, help="Overlap ratio between adjacent patches.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    crop_tif(args.input, args.output, args.crop_size, args.repetition_rate)
