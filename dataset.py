import os

import cv2
import numpy as np
import scipy.io as sio
import tifffile
import torch
from torch.optim.optimizer import Optimizer
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_MEAN = [0.485, 0.456, 0.406, 0.5]
IMAGE_STD = [0.229, 0.224, 0.225, 0.5]


class Datasettest(Dataset):
    """Dataset for directly provided image file paths."""

    def __init__(self, file_names, distance_type):
        self.file_names = file_names
        self.distance_type = distance_type

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        image_path = self.file_names[idx]
        image = load_image(image_path)
        mask = load_mask(image_path)
        contour = load_contour(image_path)
        dist = load_distance(image_path, self.distance_type)

        return image_path, image, mask, contour, dist


class DatasetImageMaskContourDist(Dataset):
    """Dataset that loads image, mask, contour, and distance-map tensors."""

    def __init__(self, dir, file_names, distance_type):
        self.image_dir = dir
        self.file_names = file_names
        self.distance_type = distance_type

        if len(file_names) == 0:
            raise ValueError("The file_names list is empty.")

        sample_path = os.path.join(self.image_dir, file_names[0] + ".tif")
        validate_four_band_tiff(sample_path)

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        image_id = self.file_names[idx]
        image_path = os.path.join(self.image_dir, image_id + ".tif")

        image = load_image(image_path)
        mask = load_mask(image_path)
        contour = load_contour(image_path)
        dist = load_distance(image_path, self.distance_type)

        return image_id, image, mask, contour, dist


def validate_four_band_tiff(path):
    """Validate that the input TIFF is an uncompressed four-band float32 image."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Sample image not found: {path}")

    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        shape = page.shape
        dtype = page.dtype
        compression = page.compression

    if len(shape) != 3 or shape[2] != 4:
        raise ValueError(f"Expected a four-band image with shape (H, W, 4), got {shape}.")

    if dtype != np.float32:
        raise TypeError(f"Expected float32 TIFF data, got {dtype}.")

    compression_value = getattr(compression, "value", compression)
    if compression_value != 1:
        raise ValueError(
            f"Unsupported TIFF compression: {compression}. "
            "Please use an uncompressed TIFF."
        )


def load_image(path):
    """Load a four-band TIFF image and return a normalized tensor."""
    try:
        with tifffile.TiffFile(path) as tif:
            image = tif.asarray()
    except Exception as exc:
        raise RuntimeError(f"Failed to load image: {path}") from exc

    if image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(f"Expected image shape (H, W, 4), got {image.shape}.")

    image = image.transpose(2, 0, 1).astype(np.float32)
    image = torch.from_numpy(image)

    normalize = transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)
    return normalize(image)


def load_mask(path):
    """Load the binary mask corresponding to an image path."""
    mask_path = path.replace("image", "mask")
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise FileNotFoundError(f"Failed to load mask: {mask_path}")

    mask = mask.astype(np.float32) / 255.0
    return torch.from_numpy(np.expand_dims(mask, axis=0)).float()


def load_contour(path):
    """Load the contour label corresponding to an image path."""
    contour_path = path.replace("image", "contour")
    contour = cv2.imread(contour_path, cv2.IMREAD_GRAYSCALE)

    if contour is None:
        raise FileNotFoundError(f"Failed to load contour: {contour_path}")

    contour = contour.astype(np.float32) / 255.0
    return torch.from_numpy(np.expand_dims(contour, axis=0)).float()


def load_distance(path, distance_type):
    """Load a distance-map label according to the specified distance type."""
    if distance_type == "dist_mask":
        dist_path = path.replace("image", "dist_mask").replace(".tif", ".mat").replace(".tiff", ".mat")
        dist = sio.loadmat(dist_path)["D2"]

    elif distance_type == "dist_contour":
        dist_path = path.replace("image", "dist_contour")
        dist = cv2.imread(dist_path, cv2.IMREAD_GRAYSCALE)
        if dist is None:
            raise FileNotFoundError(f"Failed to load distance map: {dist_path}")
        dist = dist.astype(np.float32) / 255.0

    elif distance_type == "dist_signed":
        dist_path = path.replace("image", "dist_signed").replace(".tif", ".mat").replace(".jpg", ".mat")
        dist = sio.loadmat(dist_path)["dist_norm"]

    else:
        raise ValueError(
            f"Unsupported distance type: {distance_type}. "
            "Expected one of: dist_mask, dist_contour, dist_signed."
        )

    return torch.from_numpy(np.expand_dims(dist, axis=0)).float()


class Apollo(Optimizer):
    """Apollo optimizer implementation."""

    def __init__(
        self,
        params,
        lr,
        beta=0.9,
        eps=1e-4,
        rebound="constant",
        warmup=500,
        init_lr=1e-5,
        weight_decay=1e-4,
        weight_decay_type=None,
    ):
        if not 0.0 < lr:
            raise ValueError(f"Invalid learning rate value: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"Invalid beta parameter: {beta}")
        if rebound not in ["constant", "belief"]:
            raise ValueError(f"Invalid rebound type: {rebound}")
        if not 0.0 <= warmup:
            raise ValueError(f"Invalid warmup updates: {warmup}")

        if init_lr is None:
            init_lr = lr / 1000

        if not 0.0 <= init_lr <= lr:
            raise ValueError(f"Invalid initial learning rate: {init_lr}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight decay value: {weight_decay}")

        if weight_decay_type is None:
            weight_decay_type = "L2" if rebound == "constant" else "decoupled"

        if weight_decay_type not in ["L2", "decoupled", "stable"]:
            raise ValueError(f"Invalid weight decay type: {weight_decay_type}")

        defaults = dict(
            lr=lr,
            beta=beta,
            eps=eps,
            rebound=rebound,
            warmup=warmup,
            init_lr=init_lr,
            base_lr=lr,
            weight_decay=weight_decay,
            weight_decay_type=weight_decay_type,
        )

        super(Apollo, self).__init__(params, defaults)

    def __setstate__(self, state):
        super(Apollo, self).__setstate__(state)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None

        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue

                state = self.state[param]

                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg_grad"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                    state["approx_hessian"] = torch.zeros_like(param, memory_format=torch.preserve_format)
                    state["update"] = torch.zeros_like(param, memory_format=torch.preserve_format)

                if state["step"] < group["warmup"]:
                    curr_lr = (
                        (group["base_lr"] - group["init_lr"])
                        * state["step"]
                        / group["warmup"]
                        + group["init_lr"]
                    )
                else:
                    curr_lr = group["lr"]

                grad = param.grad

                if grad.is_sparse:
                    raise RuntimeError("Apollo does not support sparse gradients.")

                if group["weight_decay"] != 0 and group["weight_decay_type"] == "L2":
                    grad = grad.add(param, alpha=group["weight_decay"])

                beta = group["beta"]
                eps = group["eps"]
                exp_avg_grad = state["exp_avg_grad"]
                hessian = state["approx_hessian"]
                update = state["update"]

                state["step"] += 1
                bias_correction = 1 - beta ** state["step"]
                alpha = (1 - beta) / bias_correction

                delta_grad = grad - exp_avg_grad

                if group["rebound"] == "belief":
                    rebound = delta_grad.norm(p=np.inf)
                else:
                    rebound = 0.01
                    eps = eps / rebound

                exp_avg_grad.add_(delta_grad, alpha=alpha)

                denom = update.norm(p=4).add(eps)
                update.div_(denom)
                v_sq = update.mul(update)

                delta = (
                    delta_grad.div_(denom).mul_(update).sum().mul(-alpha)
                    - hessian.mul(v_sq).sum()
                )

                hessian.addcmul_(v_sq, delta)

                if group["rebound"] == "belief":
                    denom = torch.max(hessian.abs(), rebound).add_(eps / alpha)
                else:
                    denom = hessian.abs().clamp_(min=rebound)

                update.copy_(exp_avg_grad.div(denom))

                if group["weight_decay"] != 0 and group["weight_decay_type"] != "L2":
                    if group["weight_decay_type"] == "stable":
                        weight_decay = group["weight_decay"] / denom.mean().item()
                    else:
                        weight_decay = group["weight_decay"]

                    update.add_(param, alpha=weight_decay)

                param.add_(update, alpha=-curr_lr)

        return loss
