import argparse
import csv
import glob
import os
import re

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
import torch
from skimage import morphology
from tqdm import tqdm

from dataset import load_image
from models import MTDNet


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run shifted-offset TTA stitching for patch-based segmentation outputs."
    )
    parser.add_argument("--val-path", required=True, help="Directory containing input TIFF patches.")
    parser.add_argument("--model-file", required=True, help="Path to the trained model checkpoint.")
    parser.add_argument("--save-path", required=True, help="Directory for stitched outputs and metrics.")
    parser.add_argument("--model-type", default="rcf", choices=["rcf"], help="Model type.")
    parser.add_argument("--num-classes", type=int, default=2, help="Number of model output classes.")
    parser.add_argument("--cuda-no", type=int, default=0, help="CUDA device index.")
    parser.add_argument("--patch-size", type=int, default=256, help="Patch size used during inference.")
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Sliding-window stride. If omitted, it is inferred from patch coordinates.",
    )
    parser.add_argument(
        "--coord-order",
        default="x_y",
        choices=["x_y", "y_x"],
        help="Coordinate order encoded in patch filenames.",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold for binarization.")
    parser.add_argument(
        "--min-object-size",
        type=int,
        default=1000,
        help="Minimum object size retained after post-processing. Set to 0 to disable removal.",
    )
    parser.add_argument(
        "--sigma-ratio",
        type=float,
        default=0.25,
        help="Gaussian center-weight sigma divided by patch size for TTA fusion.",
    )
    parser.add_argument(
        "--offsets",
        default=None,
        help="Optional offsets formatted as 'x,y;x,y'. If omitted, four half-stride offsets are used.",
    )
    parser.add_argument(
        "--save-probability",
        action="store_true",
        help="Save the stitched probability map as uint16 TIFF.",
    )
    return parser.parse_args()


def build_model(model_type, num_classes):
    if model_type == "rcf":
        return MTDNet(num_classes=num_classes)
    raise ValueError(f"Unsupported model type: {model_type}")


def collect_tif_files(folder):
    patterns = ["*.tif", "*.tiff", "*.TIF", "*.TIFF"]
    files = []
    for pattern in patterns:
        files.extend(glob.glob(os.path.join(folder, pattern)))
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f"No TIFF files found in: {folder}")
    return files


def parse_xy_from_filename(file_path, coord_order="x_y"):
    name = os.path.basename(file_path)
    match = re.search(r"(\d+)_(\d+)\.[a-zA-Z0-9]+$", name)
    if not match:
        raise ValueError(f"Cannot parse coordinates from filename: {name}")

    first_value = int(match.group(1))
    second_value = int(match.group(2))

    if coord_order == "x_y":
        return first_value, second_value
    if coord_order == "y_x":
        return second_value, first_value
    raise ValueError("coord_order must be either 'x_y' or 'y_x'.")


def build_canvas_info(file_names, patch_size, coord_order="x_y"):
    placements = []
    max_x, max_y = 0, 0
    for file_path in file_names:
        x, y = parse_xy_from_filename(file_path, coord_order=coord_order)
        placements.append((file_path, x, y))
        max_x = max(max_x, x)
        max_y = max(max_y, y)
    canvas_height = max_y + patch_size
    canvas_width = max_x + patch_size
    return placements, canvas_height, canvas_width


def infer_stride_from_starts(starts):
    starts = sorted(set(starts))
    diffs = [starts[i] - starts[i - 1] for i in range(1, len(starts))]
    positive_diffs = [diff for diff in diffs if diff > 0]
    if not positive_diffs:
        return None
    return int(min(positive_diffs))


def parse_offsets(offset_text):
    if offset_text is None:
        return None

    offsets = []
    for item in offset_text.split(";"):
        item = item.strip()
        if not item:
            continue
        values = item.split(",")
        if len(values) != 2:
            raise ValueError("Offsets must be formatted as 'x,y;x,y'.")
        offsets.append((int(values[0]), int(values[1])))

    if not offsets:
        raise ValueError("No valid offsets were provided.")
    return offsets


def create_center_weight(patch_size, sigma_ratio=0.25, eps=1e-6):
    yy, xx = np.mgrid[0:patch_size, 0:patch_size]
    center = (patch_size - 1) / 2.0
    sigma = patch_size * sigma_ratio
    weight = np.exp(-((xx - center) ** 2 + (yy - center) ** 2) / (2 * sigma ** 2))
    weight = weight.astype(np.float32)
    weight = weight / (weight.max() + eps)
    return np.maximum(weight, eps)


def reconstruct_input_canvas(placements, canvas_height, canvas_width, patch_size):
    input_sum = None
    weight_sum = np.zeros((canvas_height, canvas_width), dtype=np.float32)

    for file_path, x, y in tqdm(placements, desc="Reconstructing input canvas"):
        patch = load_image(file_path).detach().cpu().numpy().astype(np.float32)
        if patch.ndim != 3:
            raise ValueError(f"Expected a CxHxW tensor from {file_path}, got shape {patch.shape}.")

        channels, patch_height, patch_width = patch.shape
        if patch_height != patch_size or patch_width != patch_size:
            raise ValueError(
                f"Patch shape from {file_path} is {(patch_height, patch_width)}, "
                f"but patch_size is {patch_size}."
            )

        if input_sum is None:
            input_sum = np.zeros((channels, canvas_height, canvas_width), dtype=np.float32)

        input_sum[:, y:y + patch_size, x:x + patch_size] += patch
        weight_sum[y:y + patch_size, x:x + patch_size] += 1.0

    if input_sum is None:
        raise RuntimeError("Input canvas reconstruction failed because no patches were loaded.")

    weight_sum[weight_sum == 0] = 1.0
    return input_sum / weight_sum[np.newaxis, :, :]


@torch.no_grad()
def predict_probability_with_flip_tta(model, inputs):
    output_1, _, _ = model(inputs)

    output_2, _, _ = model(torch.flip(inputs, [-1]))
    output_2 = torch.flip(output_2, [-1])

    output_3, _, _ = model(torch.flip(inputs, [-2]))
    output_3 = torch.flip(output_3, [-2])

    output_4, _, _ = model(torch.flip(inputs, [-1, -2]))
    output_4 = torch.flip(output_4, [-1, -2])

    logits = (output_1 + output_2 + output_3 + output_4) / 4.0
    probability = torch.sigmoid(logits)
    return probability.detach().cpu().numpy().squeeze().astype(np.float32)


@torch.no_grad()
def shifted_offset_tta_stitch(model, input_canvas, device, patch_size, stride, offsets, center_weight):
    _, height, width = input_canvas.shape
    probability_sum = np.zeros((height, width), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)

    for offset_x, offset_y in offsets:
        x_starts = list(range(offset_x, max(width - patch_size + 1, 1), stride))
        y_starts = list(range(offset_y, max(height - patch_size + 1, 1), stride))

        if not x_starts or x_starts[-1] != width - patch_size:
            x_starts.append(width - patch_size)
        if not y_starts or y_starts[-1] != height - patch_size:
            y_starts.append(height - patch_size)

        x_starts = sorted(set(x for x in x_starts if 0 <= x <= width - patch_size))
        y_starts = sorted(set(y for y in y_starts if 0 <= y <= height - patch_size))

        for y in tqdm(y_starts, desc=f"Offset ({offset_x}, {offset_y})", leave=False):
            for x in x_starts:
                patch = input_canvas[:, y:y + patch_size, x:x + patch_size]
                patch_tensor = torch.from_numpy(patch).unsqueeze(0).to(device)
                probability_patch = predict_probability_with_flip_tta(model, patch_tensor)

                probability_sum[y:y + patch_size, x:x + patch_size] += probability_patch * center_weight
                weight_sum[y:y + patch_size, x:x + patch_size] += center_weight

    weight_sum[weight_sum == 0] = 1.0
    return probability_sum / weight_sum


def probability_to_mask(probability, threshold=0.5, min_object_size=1000):
    mask = probability > threshold
    if min_object_size and min_object_size > 0:
        mask = morphology.remove_small_objects(mask, min_size=min_object_size)
    return (mask.astype(np.uint8) * 255)


def compute_cross_tile_metrics(mask, x_starts, y_starts):
    mask = np.asarray(mask)
    height, width = mask.shape
    total_pairs = 0
    disagreement_pairs = 0
    abs_jump_sum = 0.0

    for x in sorted(set(x_starts)):
        if x <= 0 or x >= width:
            continue
        left = mask[:, x - 1].astype(np.float32)
        right = mask[:, x].astype(np.float32)
        total_pairs += left.size
        disagreement_pairs += int((left != right).sum())
        abs_jump_sum += float(np.abs(left - right).sum())

    for y in sorted(set(y_starts)):
        if y <= 0 or y >= height:
            continue
        upper = mask[y - 1, :].astype(np.float32)
        lower = mask[y, :].astype(np.float32)
        total_pairs += upper.size
        disagreement_pairs += int((upper != lower).sum())
        abs_jump_sum += float(np.abs(upper - lower).sum())

    if total_pairs == 0:
        return {
            "strategy": "shifted_offset_tta",
            "seam_disagreement_rate": np.nan,
            "seam_disagreement_percent": np.nan,
            "seam_mean_abs_jump": np.nan,
            "cross_tile_consistency": np.nan,
            "num_seam_pairs": 0,
        }

    disagreement_rate = disagreement_pairs / total_pairs
    return {
        "strategy": "shifted_offset_tta",
        "seam_disagreement_rate": disagreement_rate,
        "seam_disagreement_percent": disagreement_rate * 100.0,
        "seam_mean_abs_jump": abs_jump_sum / total_pairs,
        "cross_tile_consistency": 1.0 - disagreement_rate,
        "num_seam_pairs": total_pairs,
    }


def write_metrics_csv(metrics, output_path):
    fieldnames = [
        "strategy",
        "seam_disagreement_rate",
        "seam_disagreement_percent",
        "seam_mean_abs_jump",
        "cross_tile_consistency",
        "num_seam_pairs",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(metrics)


def main():
    args = parse_args()
    os.makedirs(args.save_path, exist_ok=True)

    file_names = collect_tif_files(args.val_path)
    placements, canvas_height, canvas_width = build_canvas_info(
        file_names=file_names,
        patch_size=args.patch_size,
        coord_order=args.coord_order,
    )

    print(f"Found {len(file_names)} patches.")
    print(f"Canvas size: width={canvas_width}, height={canvas_height}")

    input_canvas = reconstruct_input_canvas(
        placements=placements,
        canvas_height=canvas_height,
        canvas_width=canvas_width,
        patch_size=args.patch_size,
    )

    x_starts = [x for _, x, _ in placements]
    y_starts = [y for _, _, y in placements]
    stride_x = infer_stride_from_starts(x_starts)
    stride_y = infer_stride_from_starts(y_starts)

    if args.stride is not None:
        stride = args.stride
    elif stride_x is not None and stride_y is not None:
        stride = min(stride_x, stride_y)
    elif stride_x is not None:
        stride = stride_x
    elif stride_y is not None:
        stride = stride_y
    else:
        stride = args.patch_size

    offsets = parse_offsets(args.offsets)
    if offsets is None:
        half_stride = stride // 2
        offsets = [
            (0, 0),
            (half_stride, 0),
            (0, half_stride),
            (half_stride, half_stride),
        ]

    print(f"Shifted-offset TTA stride: {stride}")
    print(f"Shifted-offset TTA offsets: {offsets}")

    device = torch.device(f"cuda:{args.cuda_no}" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model_type, args.num_classes).to(device)
    checkpoint = torch.load(args.model_file, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()

    center_weight = create_center_weight(args.patch_size, sigma_ratio=args.sigma_ratio)
    probability = shifted_offset_tta_stitch(
        model=model,
        input_canvas=input_canvas,
        device=device,
        patch_size=args.patch_size,
        stride=stride,
        offsets=offsets,
        center_weight=center_weight,
    )

    mask = probability_to_mask(
        probability,
        threshold=args.threshold,
        min_object_size=args.min_object_size,
    )

    mask_path = os.path.join(args.save_path, "merged_shifted_offset_tta.tif")
    cv2.imwrite(mask_path, mask)

    if args.save_probability:
        probability_path = os.path.join(args.save_path, "merged_shifted_offset_tta_probability.tif")
        probability_uint16 = np.clip(probability * 65535, 0, 65535).astype(np.uint16)
        cv2.imwrite(probability_path, probability_uint16)

    metrics = compute_cross_tile_metrics(mask, x_starts=x_starts, y_starts=y_starts)
    metrics_path = os.path.join(args.save_path, "cross_tile_consistency_metrics.csv")
    write_metrics_csv(metrics, metrics_path)

    print("Stitching completed.")
    print(f"Mask: {mask_path}")
    if args.save_probability:
        print(f"Probability map: {probability_path}")
    print(f"Metric CSV: {metrics_path}")
    print(
        "shifted_offset_tta: "
        f"seam_disagreement_percent={metrics['seam_disagreement_percent']:.4f}, "
        f"seam_mean_abs_jump={metrics['seam_mean_abs_jump']:.4f}, "
        f"cross_tile_consistency={metrics['cross_tile_consistency']:.6f}"
    )


if __name__ == "__main__":
    main()
