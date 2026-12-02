"""Level 2: fine-tune a small pretrained Vision Transformer on WikiArt.

The model is timm's vit_tiny_patch16_224 (5.5M parameters, 12 transformer blocks)
pretrained on ImageNet. The classification head is replaced with a linear layer for
the five styles, then the whole network is fine-tuned on the artist-disjoint split.
The images are 256x256 on disk; they are resized to 224x224 to match the pretrained
positional embeddings.

Settings are chosen on validation only. The final setting is run with seeds 0, 1 and 2
and evaluated on test once per seed:

    python level2_vit.py --seed 0 --test --figure figures/level2_vit_seed0_loss.png
"""

import argparse
import random
import time
from copy import deepcopy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from mustcite import save_results
from splits import artist_disjoint_split

ROOT = Path(__file__).resolve().parent
METADATA = ROOT / "data" / "wikiart_selected" / "metadata.csv"

IMAGE_SIZE = 224
MAX_EPOCHS = 12
PATIENCE = 3
BATCH_SIZE = 64
LR = 1e-4
WEIGHT_DECAY = 0.05
DROPOUT = 0.2
DROP_PATH = 0.1
LABEL_SMOOTHING = 0.1
CLASSES = 5
LABELS = ["Abstract_Expressionism", "Cubism", "Expressionism", "Impressionism", "Realism"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class PaintingDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = Image.open(self.paths[index]).convert("RGB")
        return self.transform(image), int(self.labels[index])


def make_loaders(df, y_all, train_idx, val_idx, test_idx, batch_size, workers, seed, device):
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    paths = [str(ROOT / path) for path in df["image_path"]]

    def dataset(indices, transform):
        return PaintingDataset([paths[i] for i in indices], y_all[indices], transform)

    generator = torch.Generator().manual_seed(seed)
    pin_memory = device == "cuda"
    common = {"num_workers": workers, "pin_memory": pin_memory,
              "persistent_workers": workers > 0}
    train_loader = DataLoader(dataset(train_idx, train_transform), batch_size=batch_size,
                              shuffle=True, generator=generator, **common)
    val_loader = DataLoader(dataset(val_idx, eval_transform), batch_size=batch_size,
                            shuffle=False, **common)
    test_loader = DataLoader(dataset(test_idx, eval_transform), batch_size=batch_size,
                             shuffle=False, **common)
    return train_loader, val_loader, test_loader


def metrics_of(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=range(CLASSES), zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(CLASSES)).tolist(),
        "labels": LABELS,
    }


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, use_amp):
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss = criterion(model(images), labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        scheduler.step()
        total_loss += loss.detach().item() * len(labels)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp):
    model.eval()
    total_loss = 0.0
    predictions, targets = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        total_loss += loss.detach().item() * len(labels)
        predictions.append(logits.argmax(dim=1).cpu())
        targets.append(labels.cpu())
    y_pred = torch.cat(predictions).numpy()
    y_true = torch.cat(targets).numpy()
    return total_loss / len(loader.dataset), metrics_of(y_true, y_pred)


def train(model, criterion, optimizer, scheduler, scaler, loaders, device, use_amp, epochs, patience):
    train_loader, val_loader, _ = loaders
    history = {"train_loss": [], "val_loss": [], "val_accuracy": [], "val_macro_f1": []}
    best_score, best_epoch, best_state = -1.0, -1, None

    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler,
                                     scaler, device, use_amp)
        val_loss, val_metrics = evaluate(model, val_loader, criterion, device, use_amp)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_macro_f1"].append(val_metrics["macro_f1"])
        print(f"epoch {epoch:2d} train_loss {train_loss:.4f} val_loss {val_loss:.4f} "
              f"val_acc {val_metrics['accuracy']:.4f} val_f1 {val_metrics['macro_f1']:.4f} "
              f"({time.time() - start:.0f}s)")

        if val_metrics["macro_f1"] > best_score:
            best_score, best_epoch = val_metrics["macro_f1"], epoch
            best_state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            print(f"early stop at epoch {epoch} (best epoch {best_epoch})")
            break

    model.load_state_dict(best_state)
    return model, best_epoch, history


def save_loss_figure(path, history, best_epoch, model_name):
    fig, ax = plt.subplots(figsize=(6, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], label="train loss")
    ax.plot(epochs, history["val_loss"], label="validation loss")
    ax.axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch ({best_epoch})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(f"Level 2 {model_name}: train and validation loss")
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default="vit_tiny_patch16_224")
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--drop-path", type=float, default=DROP_PATH)
    parser.add_argument("--freeze-blocks", type=int, default=0,
                        help="Freeze the first N transformer blocks (0 = fine-tune all).")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--run-name", default=None, help="Results file prefix; defaults to level2_vit_seed<seed>.")
    parser.add_argument("--test", action="store_true", help="Also evaluate the test split once.")
    parser.add_argument("--figure", default=None, help="Optional PNG path for the loss figure.")
    args = parser.parse_args()

    set_seed(args.seed)
    device = pick_device()
    use_amp = device == "cuda"
    print(f"device: {device}, amp: {use_amp}")

    df = pd.read_csv(METADATA)
    label_of = {label: i for i, label in enumerate(LABELS)}
    y_all = df["style"].map(label_of).to_numpy()
    train_idx, val_idx, test_idx = artist_disjoint_split(df)
    print(f"split sizes: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    loaders = make_loaders(df, y_all, train_idx, val_idx, test_idx,
                           args.batch_size, args.workers, args.seed, device)
    train_loader, val_loader, test_loader = loaders

    pretrained = not args.no_pretrained
    model = timm.create_model(args.model, pretrained=pretrained, num_classes=CLASSES,
                              drop_rate=args.dropout, drop_path_rate=args.drop_path)
    if args.freeze_blocks:
        for block in model.blocks[:args.freeze_blocks]:
            for parameter in block.parameters():
                parameter.requires_grad = False
    model = model.to(device)

    total_parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters: {total_parameters:,} total, {trainable_parameters:,} trainable")

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs,
        steps_per_epoch=len(train_loader), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start = time.time()
    model, best_epoch, history = train(model, criterion, optimizer, scheduler, scaler,
                                       loaders, device, use_amp, args.epochs, args.patience)
    train_seconds = time.time() - start

    config = {
        "data": "Artificio/WikiArt_Full, 1000 images per style, 5 styles",
        "split": "artist-disjoint, 70/15/15, seed=0",
        "model": f"{args.model}, {'ImageNet-pretrained' if pretrained else 'random init'}, "
                 f"{len(model.blocks)} transformer blocks",
        "parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "frozen_blocks": args.freeze_blocks,
        "input_size": IMAGE_SIZE,
        "head": "linear to 5 styles",
        "optimizer": f"AdamW lr={args.lr}, weight_decay={args.weight_decay}",
        "scheduler": "OneCycleLR, pct_start=0.1",
        "loss": f"cross-entropy, label smoothing {LABEL_SMOOTHING}",
        "batch_size": args.batch_size,
        "max_epochs": args.epochs,
        "early_stopping_patience": args.patience,
        "dropout": args.dropout,
        "drop_path": args.drop_path,
        "augmentation": "RandomResizedCrop 224 (scale 0.65-1.0), horizontal flip, color jitter 0.2",
        "eval_resize": "resize to 224x224",
        "selection": "best validation macro-F1",
        "best_epoch": best_epoch,
        "epochs_run": len(history["train_loss"]),
        "train_seconds": round(train_seconds, 1),
        "seed": args.seed,
        "device": device,
    }

    base = args.run_name or f"level2_vit_seed{args.seed}"
    if base.endswith("_val"):
        base = base[:-4]

    val_loss, val_metrics = evaluate(model, val_loader, criterion, device, use_amp)
    val_metrics["history"] = history
    save_results(f"{base}_val", val_metrics, config)
    print(f"validation: accuracy {val_metrics['accuracy']:.4f} macro-F1 {val_metrics['macro_f1']:.4f}")

    if args.test:
        test_loss, test_metrics = evaluate(model, test_loader, criterion, device, use_amp)
        save_results(f"{base}_test", test_metrics, {**config, "evaluated_on": "test"})
        print(f"test: accuracy {test_metrics['accuracy']:.4f} macro-F1 {test_metrics['macro_f1']:.4f}")

    if args.figure:
        save_loss_figure(args.figure, history, best_epoch, args.model)
        print(f"wrote {args.figure}")


if __name__ == "__main__":
    main()
