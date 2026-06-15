import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import stats
from skimage import morphology
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import Datasettest
from models import MTDNet

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def align_dims(np_input, expected_dims=2):
    dim_input = len(np_input.shape)
    np_output = np_input

    if dim_input > expected_dims:
        np_output = np_input.squeeze(0)
    elif dim_input < expected_dims:
        np_output = np.expand_dims(np_input, 0)

    assert len(np_output.shape) == expected_dims
    return np_output


def binary_accuracy(pred, label):
    pred = align_dims(pred, 2)
    label = align_dims(label, 2)

    pred = pred >= 0.5
    label = label >= 0.5

    tp = float((pred * label).sum())
    fp = float((pred * (1 - label)).sum())
    fn = float(((1 - pred) * label).sum())
    tn = float(((1 - pred) * (1 - label)).sum())

    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    iou = tp / (tp + fp + fn + 1e-10)
    acc = (tp + tn) / (tp + fp + fn + tn + 1e-10)

    f1 = 0.0
    if acc > 0.99 and tp == 0:
        precision = 1.0
        recall = 1.0
        iou = 1.0

    if precision > 0 and recall > 0:
        f1 = stats.hmean([precision, recall])

    return acc, precision, recall, f1, iou


class AverageMeter:
    def __init__(self):
        self.initialized = False
        self.val = None
        self.avg = None
        self.sum = None
        self.count = None

    def initialize(self, val, count, weight):
        self.val = val
        self.avg = val
        self.count = count
        self.sum = val * weight
        self.initialized = True

    def update(self, val, count=1, weight=1):
        if not self.initialized:
            self.initialize(val, count, weight)
        else:
            self.add(val, count, weight)

    def add(self, val, count, weight):
        self.val = val
        self.count += count
        self.sum += val * weight
        self.avg = self.sum / self.count

    def value(self):
        return self.val

    def average(self):
        return self.avg


def build_model(model_type):
    if model_type == "rcf":
        return MTDNet(num_classes=2)

    raise ValueError(f"Unsupported model type: {model_type}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained segmentation model.")
    parser.add_argument("--val-path", type=str, required=True, help="Directory containing input TIFF images.")
    parser.add_argument("--model-file", type=str, required=True, help="Path to the trained model checkpoint.")
    parser.add_argument("--save-path", type=str, required=True, help="Directory for saving predicted masks.")
    parser.add_argument("--model-type", type=str, default="rcf", help="Model type.")
    parser.add_argument(
        "--distance-type",
        type=str,
        default="dist_contour",
        choices=["dist_mask", "dist_contour", "dist_signed"],
        help="Distance map type used by the dataset loader.",
    )
    parser.add_argument("--cuda-no", type=int, default=0, help="CUDA device index.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Binary threshold for predicted probabilities.")
    parser.add_argument(
        "--min-object-size",
        type=int,
        default=1000,
        help="Minimum object size used for post-processing. Set to 0 to disable.",
    )
    parser.add_argument("--use-tta", action="store_true", help="Enable flip-based test-time augmentation.")
    parser.add_argument(
        "--metrics-file",
        type=str,
        default="accuracy.txt",
        help="Name of the text file used to save per-image and average metrics.",
    )
    return parser.parse_args()


def run_inference(model, inputs, use_tta):
    if not use_tta:
        outputs = model(inputs)
        return outputs[0]

    outputs_1 = model(inputs)[0]

    flipped_x = torch.flip(inputs, [-1])
    outputs_2 = torch.flip(model(flipped_x)[0], [-1])

    flipped_y = torch.flip(inputs, [-2])
    outputs_3 = torch.flip(model(flipped_y)[0], [-2])

    flipped_xy = torch.flip(inputs, [-1, -2])
    outputs_4 = torch.flip(model(flipped_xy)[0], [-1, -2])

    return (outputs_1 + outputs_2 + outputs_3 + outputs_4) / 4.0


def get_image_name(batch_img_file_name):
    if isinstance(batch_img_file_name, (list, tuple)):
        return os.path.basename(batch_img_file_name[0])
    return os.path.basename(batch_img_file_name)


def main():
    args = parse_args()

    val_path = Path(args.val_path)
    save_path = Path(args.save_path)
    model_file = Path(args.model_file)

    if not val_path.exists():
        raise FileNotFoundError(f"Validation image directory does not exist: {val_path}")

    if not model_file.exists():
        raise FileNotFoundError(f"Model checkpoint does not exist: {model_file}")

    val_file_names = sorted(str(p) for p in val_path.glob("*.tif"))
    if not val_file_names:
        raise FileNotFoundError(f"No .tif files found in: {val_path}")

    save_path.mkdir(parents=True, exist_ok=True)

    device = torch.device(f"cuda:{args.cuda_no}" if torch.cuda.is_available() else "cpu")

    val_loader = DataLoader(Datasettest(val_file_names, args.distance_type), batch_size=1, shuffle=False)

    model = build_model(args.model_type).to(device)
    model.load_state_dict(torch.load(str(model_file), map_location=device))
    model.eval()

    acc_meter = AverageMeter()
    precision_meter = AverageMeter()
    recall_meter = AverageMeter()
    f1_meter = AverageMeter()
    iou_meter = AverageMeter()

    metrics_path = save_path / args.metrics_file

    with metrics_path.open("w", encoding="utf-8") as log_file:
        log_file.write("filename,acc,precision,recall,f1,iou\n")

        with torch.no_grad():
            for img_file_name, inputs, targets1, targets2, targets3 in tqdm(val_loader):
                inputs = inputs.to(device)
                targets1 = targets1.to(device)

                logits = run_inference(model, inputs, args.use_tta)
                pred_prob = torch.sigmoid(logits).detach().cpu().numpy().squeeze()
                target = targets1.detach().cpu().numpy().squeeze()

                pred_mask = np.zeros_like(pred_prob, dtype=np.uint8)
                pred_mask[pred_prob > args.threshold] = 255

                if args.min_object_size > 0:
                    pred_mask = morphology.remove_small_objects(
                        pred_mask.astype(bool), args.min_object_size
                    ).astype(np.uint8) * 255

                acc, precision, recall, f1, iou = binary_accuracy(pred_mask, target)

                acc_meter.update(acc)
                precision_meter.update(precision)
                recall_meter.update(recall)
                f1_meter.update(f1)
                iou_meter.update(iou)

                image_name = get_image_name(img_file_name)
                output_path = save_path / image_name
                cv2.imwrite(str(output_path), pred_mask.astype(np.uint8))

                line = (
                    f"{image_name}, Acc {acc * 100:.2f}, precision {precision * 100:.2f}, "
                    f"recall {recall * 100:.2f}, F1 {f1 * 100:.2f}, IoU {iou * 100:.2f}"
                )
                print(line)
                log_file.write(line + "\n")

        summary = (
            f"avg Acc {acc_meter.avg * 100:.2f}, Pre {precision_meter.avg * 100:.2f}, "
            f"Recall {recall_meter.avg * 100:.2f}, F1 {f1_meter.avg * 100:.2f}, "
            f"IOU {iou_meter.avg * 100:.2f}"
        )
        print(summary)
        log_file.write(summary + "\n")


if __name__ == "__main__":
    main()
