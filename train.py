import glob
import logging
import os
import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import torch
from sklearn.model_selection import train_test_split
from tensorboardX import SummaryWriter
from torch import nn
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import Apollo, DatasetImageMaskContourDist
from losses import *  # noqa: F403
from models import MTDNet
from utils import create_train_arg_parser, evaluate, visualize

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def weights_init(module):
    """Initialize convolutional layers."""
    if isinstance(module, nn.Conv2d):
        module.weight.data.normal_(0, 0.01)
        if module.weight.data.shape == torch.Size([1, 5, 1, 1]):
            torch.nn.init.constant_(module.weight, 0.2)
        if module.bias is not None:
            module.bias.data.zero_()


def load_vgg16pretrain(model, vggmodel="./vgg16convs.mat"):
    """Load VGG16 weights from a MATLAB file.

    If the pretrained first convolution expects 3 input channels, the last channel
    is copied to initialize the fourth channel.
    """
    vgg16 = sio.loadmat(vggmodel)
    torch_params = model.state_dict()

    for key in vgg16.keys():
        if not key.startswith("conv"):
            continue

        name_parts = key.split("-")
        if len(name_parts) != 2:
            continue

        layer_name, param_type = name_parts
        name_space = f"{layer_name}.{param_type}"
        data = np.squeeze(vgg16[key])

        if param_type == "weight":
            data = torch.from_numpy(data).float()
            if name_space == "conv1_1.weight" and data.shape[1] == 3:
                extra_channel = data[:, -1:].clone()
                data = torch.cat([data, extra_channel], dim=1)
        elif param_type == "bias":
            data = torch.from_numpy(data).float()
        else:
            continue

        if name_space not in torch_params:
            continue

        target_shape = torch_params[name_space].shape
        if data.shape != target_shape:
            try:
                data = data.reshape(target_shape)
            except RuntimeError:
                continue

        torch_params[name_space] = data

    model.load_state_dict(torch_params, strict=False)
    return model


def build_model(model_type):
    """Build the segmentation model."""
    if model_type == "rcf":
        return MTDNet(num_classes=1)
    raise ValueError(f"Unsupported model type: {model_type}")


def collect_parameter_groups(model):
    """Collect model parameters for layer-wise optimization."""
    parameter_groups = defaultdict(list)

    for pname, parameter in model.named_parameters():
        if pname in [
            "conv1_1.weight", "conv1_2.weight",
            "conv2_1.weight", "conv2_2.weight",
            "conv3_1.weight", "conv3_2.weight", "conv3_3.weight",
            "conv4_1.weight", "conv4_2.weight", "conv4_3.weight",
        ]:
            parameter_groups["conv1-4.weight"].append(parameter)

        elif pname in ["conv_final1.weight", "conv_final2.weight"]:
            parameter_groups["final1-2.weight"].append(parameter)

        elif pname in ["conv_final1.bias", "conv_final2.bias"]:
            parameter_groups["final1-2.bias"].append(parameter)

        elif pname in [
            "conv1_1.bias", "conv1_2.bias",
            "conv2_1.bias", "conv2_2.bias",
            "conv3_1.bias", "conv3_2.bias", "conv3_3.bias",
            "conv4_1.bias", "conv4_2.bias", "conv4_3.bias",
        ]:
            parameter_groups["conv1-4.bias"].append(parameter)

        elif pname in ["conv5_1.weight", "conv5_2.weight", "conv5_3.weight"]:
            parameter_groups["conv5.weight"].append(parameter)

        elif pname in ["conv5_1.bias", "conv5_2.bias", "conv5_3.bias"]:
            parameter_groups["conv5.bias"].append(parameter)

        elif pname in [
            "conv1_1_down.weight", "conv1_2_down.weight",
            "conv2_1_down.weight", "conv2_2_down.weight",
            "conv3_1_down.weight", "conv3_2_down.weight", "conv3_3_down.weight",
            "conv4_1_down.weight", "conv4_2_down.weight", "conv4_3_down.weight",
            "conv5_1_down.weight", "conv5_2_down.weight", "conv5_3_down.weight",
        ]:
            parameter_groups["conv_down_1-5.weight"].append(parameter)

        elif pname in [
            "conv1_1_down.bias", "conv1_2_down.bias",
            "conv2_1_down.bias", "conv2_2_down.bias",
            "conv3_1_down.bias", "conv3_2_down.bias", "conv3_3_down.bias",
            "conv4_1_down.bias", "conv4_2_down.bias", "conv4_3_down.bias",
            "conv5_1_down.bias", "conv5_2_down.bias", "conv5_3_down.bias",
        ]:
            parameter_groups["conv_down_1-5.bias"].append(parameter)

        elif pname in [
            "score_dsn1.weight", "score_dsn2.weight", "score_dsn3.weight",
            "score_dsn4.weight", "score_dsn5.weight",
        ]:
            parameter_groups["score_dsn_1-5.weight"].append(parameter)

        elif pname in [
            "score_dsn1.bias", "score_dsn2.bias", "score_dsn3.bias",
            "score_dsn4.bias", "score_dsn5.bias",
        ]:
            parameter_groups["score_dsn_1-5.bias"].append(parameter)

        elif pname == "score_final.weight":
            parameter_groups["score_final.weight"].append(parameter)

        elif pname == "score_final.bias":
            parameter_groups["score_final.bias"].append(parameter)

        elif pname in [
            "aspp.convs.0.0.weight", "aspp.convs.0.1.weight",
            "aspp.convs.1.0.weight", "aspp.convs.1.1.weight",
            "aspp.convs.2.0.weight", "aspp.convs.2.1.weight",
            "aspp.convs.3.0.weight", "aspp.convs.3.1.weight",
            "aspp.convs.4.1.weight", "aspp.convs.4.2.weight",
            "aspp.project.0.weight", "aspp.project.1.weight",
        ]:
            parameter_groups["aspp1-12.weight"].append(parameter)

        elif pname in [
            "aspp.convs.0.1.bias", "aspp.convs.1.1.bias",
            "aspp.convs.2.1.bias", "aspp.convs.3.1.bias",
            "aspp.convs.4.2.bias", "aspp.project.1.bias",
        ]:
            parameter_groups["aspp1-6.bias"].append(parameter)

        elif pname in [
            "aspp1.convs.0.0.weight", "aspp1.convs.0.1.weight",
            "aspp1.convs.1.0.weight", "aspp1.convs.1.1.weight",
            "aspp1.convs.2.0.weight", "aspp1.convs.2.1.weight",
            "aspp1.convs.3.0.weight", "aspp1.convs.3.1.weight",
            "aspp1.convs.4.1.weight", "aspp1.convs.4.2.weight",
            "aspp1.project.0.weight", "aspp1.project.1.weight",
        ]:
            parameter_groups["as1-12.weight"].append(parameter)

        elif pname in [
            "aspp1.convs.0.1.bias", "aspp1.convs.1.1.bias",
            "aspp1.convs.2.1.bias", "aspp1.convs.3.1.bias",
            "aspp1.convs.4.2.bias", "aspp1.project.1.bias",
        ]:
            parameter_groups["as1-6.bias"].append(parameter)

        elif pname in [
            "center.block.1.conv.weight", "dec5.block.1.conv.weight",
            "dec5.block.2.conv.weight", "dec4.block.1.conv.weight",
            "dec4.block.2.conv.weight", "dec3.block.2.conv.weight",
            "dec3.block.1.conv.weight", "dec2.block.2.conv.weight",
            "dec2.block.1.conv.weight", "dec1.conv.weight",
            "xdf.conv.weight", "center.block.2.conv.weight",
            "center.block.3.fc.0.weight", "center.block.3.fc.2.weight",
            "dec5.block.3.fc.0.weight", "dec5.block.3.fc.2.weight",
            "dec4.block.3.fc.0.weight", "dec4.block.3.fc.2.weight",
            "dec3.block.3.fc.0.weight", "dec3.block.3.fc.2.weight",
            "dec2.block.3.fc.0.weight", "dec2.block.3.fc.2.weight",
        ]:
            parameter_groups["dec1-22.weight"].append(parameter)

        elif pname in [
            "center.block.1.conv.bias", "dec5.block.1.conv.bias",
            "dec5.block.2.conv.bias", "dec4.block.1.conv.bias",
            "dec4.block.2.conv.bias", "dec3.block.2.conv.bias",
            "dec3.block.1.conv.bias", "dec2.block.2.conv.bias",
            "dec2.block.1.conv.bias", "dec1.conv.bias",
            "xdf.conv.bias", "center.block.2.conv.bias",
        ]:
            parameter_groups["dec1-12.bias"].append(parameter)

    return parameter_groups


def build_optimizers(args, parameter_groups):
    """Create optimizers and the learning-rate scheduler."""
    optimizer = torch.optim.SGD(
        [
            {"params": parameter_groups["conv1-4.weight"], "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": parameter_groups["conv1-4.bias"], "lr": args.lr * 2, "weight_decay": 0.0},
            {"params": parameter_groups["conv5.weight"], "lr": args.lr * 10, "weight_decay": args.weight_decay},
            {"params": parameter_groups["conv5.bias"], "lr": args.lr * 5},
            {"params": parameter_groups["conv_down_1-5.weight"], "lr": args.lr * 0.1, "weight_decay": args.weight_decay},
            {"params": parameter_groups["conv_down_1-5.bias"], "lr": args.lr * 0.2, "weight_decay": 0.0},
            {"params": parameter_groups["score_dsn_1-5.weight"], "lr": args.lr * 0.01, "weight_decay": args.weight_decay},
            {"params": parameter_groups["score_dsn_1-5.bias"], "lr": args.lr * 0.02, "weight_decay": 0.0},
            {"params": parameter_groups["score_final.weight"], "lr": args.lr * 0.001, "weight_decay": args.weight_decay},
            {"params": parameter_groups["score_final.bias"], "lr": args.lr * 0.002, "weight_decay": 0.0},
            {"params": awl.parameters(), "lr": args.lr},  # noqa: F405
        ],
        lr=args.lr * 0.001,
        momentum=args.momentum,
        weight_decay=args.weight_decay * 2,
    )

    optimizer_decoder = Apollo(
        [
            {"params": parameter_groups["final1-2.weight"], "lr": args.lr1},
            {"params": parameter_groups["dec1-22.weight"], "lr": args.lr1},
            {"params": parameter_groups["dec1-12.bias"], "lr": args.lr1},
            {"params": parameter_groups["final1-2.bias"], "lr": args.lr1},
            {"params": parameter_groups["aspp1-12.weight"], "lr": args.lr1},
            {"params": parameter_groups["aspp1-6.bias"], "lr": args.lr1},
            {"params": parameter_groups["as1-12.weight"], "lr": args.lr1},
            {"params": parameter_groups["as1-6.bias"], "lr": args.lr1},
        ],
        lr=args.lr1,
    )

    scheduler = lr_scheduler.StepLR(optimizer, step_size=args.stepsize, gamma=args.gamma)
    return optimizer, optimizer_decoder, scheduler


def update_training_plot(output_path, train_losses, val_losses, val_accs, val_ious):
    """Save training curves to disk."""
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Training Progress Monitor")

    axs[0, 0].plot(train_losses, label="Train Loss")
    axs[0, 0].set_title("Training Loss")
    axs[0, 0].set_xlabel("Epoch")
    axs[0, 0].set_ylabel("Loss")
    axs[0, 0].legend()

    axs[0, 1].plot(val_losses, label="Validation Loss")
    axs[0, 1].set_title("Validation Loss")
    axs[0, 1].set_xlabel("Epoch")
    axs[0, 1].set_ylabel("Loss")
    axs[0, 1].legend()

    axs[1, 0].plot(val_accs, label="Validation Accuracy")
    axs[1, 0].set_title("Validation Accuracy")
    axs[1, 0].set_xlabel("Epoch")
    axs[1, 0].set_ylabel("Value (%)")
    axs[1, 0].legend()

    axs[1, 1].plot(val_ious, label="Validation IoU")
    axs[1, 1].set_title("Validation IoU")
    axs[1, 1].set_xlabel("Epoch")
    axs[1, 1].set_ylabel("Value (%)")
    axs[1, 1].legend()

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def set_default_args(args):
    """Set defaults for arguments that are not provided by the parser."""
    if getattr(args, "train_path", None) is None:
        args.train_path = "./imgs/train/image"
    if getattr(args, "save_path", None) is None:
        args.save_path = "./model"
    if getattr(args, "model_type", None) is None:
        args.model_type = "rcf"
    if getattr(args, "object_type", None) is None:
        args.object_type = "segmentation"
    if getattr(args, "distance_type", None) is None:
        args.distance_type = "dist_contour"
    if getattr(args, "num_epochs", None) is None:
        args.num_epochs = 100
    return args


def main():
    torch.cuda.empty_cache()

    args = create_train_arg_parser().parse_args()
    args = set_default_args(args)

    save_dir = Path(args.save_path)
    save_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=str(save_dir / "training.log"),
        filemode="a",
        format="%(asctime)s,%(msecs)d %(name)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M",
        level=logging.INFO,
    )

    writer = SummaryWriter(log_dir=str(save_dir / "summary"))

    train_file_names = glob.glob(os.path.join(args.train_path, "*.tif"))
    if not train_file_names:
        raise FileNotFoundError(f"No .tif images found in: {args.train_path}")

    random.shuffle(train_file_names)
    img_ids = [os.path.splitext(os.path.basename(path))[0] for path in train_file_names]
    train_file, val_file = train_test_split(img_ids, test_size=0.2, random_state=41)

    cuda_select = f"cuda:{args.cuda_no}"
    device = torch.device(cuda_select if torch.cuda.is_available() else "cpu")
    if torch.cuda.device_count() > 0:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:1024"
        device = torch.device("cuda")

    model = build_model(args.model_type).to(device)
    model.apply(weights_init)

    vgg16_path = getattr(args, "vgg16_caffe", "./vgg16convs.mat")
    if vgg16_path and os.path.exists(vgg16_path):
        load_vgg16pretrain(model, vgg16_path)

    if getattr(args, "use_pretrained", False):
        model.load_state_dict(torch.load(args.pretrained_model_path, map_location=device))
        epoch_start = int(os.path.basename(args.pretrained_model_path).split(".")[0])
    else:
        epoch_start = 0

    parameter_groups = collect_parameter_groups(model)
    optimizer, optimizer_decoder, scheduler = build_optimizers(args, parameter_groups)

    train_loader = DataLoader(
        DatasetImageMaskContourDist(args.train_path, train_file, args.distance_type),
        batch_size=args.batch_size,
        drop_last=False,
        shuffle=True,
    )
    dev_loader = DataLoader(
        DatasetImageMaskContourDist(args.train_path, val_file, args.distance_type),
        drop_last=False,
        shuffle=False,
    )
    display_loader = DataLoader(
        DatasetImageMaskContourDist(args.train_path, val_file, args.distance_type),
        batch_size=args.val_batch_size,
        drop_last=False,
        shuffle=False,
    )

    metrics_path = save_dir / "training_metrics.txt"
    with metrics_path.open("w", encoding="utf-8") as file:
        file.write("epoch\tacc\tpre\trecall\tf1\tiou\tmiou\tval_loss\n")

    train_losses = []
    val_losses = []
    val_accs = []
    val_ious = []
    best_iou = 0.0
    best_epoch = -1

    criterion_mask = BCEDiceLoss()  # noqa: F405
    criterion_edge = RCFloss()  # noqa: F405
    criterion_distance = nn.MSELoss()

    for epoch in tqdm(range(epoch_start + 1, epoch_start + 1 + args.num_epochs)):
        model.train()
        running_loss = 0.0
        accumulation_counter = 0

        for _, inputs, targets1, targets2, targets3 in tqdm(train_loader):
            inputs = inputs.to(device)
            targets1 = targets1.to(device).float()
            targets2 = targets2.to(device).float()
            targets3 = targets3.to(device).float()

            accumulation_counter += 1

            with torch.set_grad_enabled(True):
                output1, output2, output3 = model(inputs.float())

                loss1 = criterion_mask(output1, targets1)
                loss2 = criterion_edge(output2, targets2)
                loss3 = criterion_distance(output3, targets3)

                loss = 0.1 * awl(loss1, loss3) + 0.1 * loss2  # noqa: F405
                loss = loss / args.itersize
                loss.backward()

            if accumulation_counter == args.itersize:
                optimizer.step()
                optimizer.zero_grad()
                optimizer_decoder.step()
                optimizer_decoder.zero_grad()
                accumulation_counter = 0

            writer.add_scalar("loss", loss.item(), epoch)
            running_loss += loss.item() * inputs.size(0)

        epoch_loss = running_loss / len(train_file_names)
        scheduler.step()

        val_acc, val_pre, val_recall, val_f1, val_iou, val_miou, val_loss = evaluate(
            device, epoch, model, dev_loader, writer
        )

        with metrics_path.open("a", encoding="utf-8") as file:
            file.write(
                f"{epoch}\t{val_acc:.2f}\t{val_pre:.2f}\t{val_recall:.2f}\t"
                f"{val_f1:.2f}\t{val_iou:.2f}\t{val_miou:.2f}\t{val_loss:.6f}\n"
            )

        if val_iou > best_iou:
            best_iou = val_iou
            best_epoch = epoch
            torch.save(model.state_dict(), save_dir / f"best_model_epoch{epoch}.pt")

        writer.add_scalar("Best_IoU", best_iou, epoch)
        writer.add_scalar("valid loss", val_loss, epoch)
        visualize(device, epoch, model, display_loader, writer, args.val_batch_size)

        print(
            f"[Epoch {epoch}] Train Loss: {epoch_loss:.6f} | Val Loss: {val_loss:.6f} | "
            f"Val IoU: {val_iou:.2f}% | Best IoU: {best_iou:.2f}% @ Epoch {best_epoch}"
        )

        logging.info("epoch:%s train_loss:%s val_loss:%s val_iou:%s", epoch, epoch_loss, val_loss, val_iou)

        train_losses.append(epoch_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        val_ious.append(val_iou)

        update_training_plot(save_dir / "training_curves.png", train_losses, val_losses, val_accs, val_ious)

    writer.close()


if __name__ == "__main__":
    main()
