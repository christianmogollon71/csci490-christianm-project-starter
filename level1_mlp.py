"""Level 1: a small MLP trained from scratch on downsampled WikiArt images.

Input: a 64x64 RGB painting crop. The pixels are flattened and passed through two
hidden layers (12288 -> hidden -> hidden/2 -> 5 styles). The split is the fixed
artist-disjoint split from splits.py, and every run uses the same seed for Python,
NumPy and PyTorch.

`mustcite.py` has no WikiArt loader (it only has the Task A/B/C data), so the images
come from data/wikiart_selected/metadata.csv; results are still saved with
mustcite.save_results.

Hyperparameters are chosen on validation only: pass different --lr/--hidden/--dropout
and --run-name during tuning. The final setting is then run with --test once per seed.

Run one seed on validation and test:
    python level1_mlp.py --seed 0 --test --figure figures/level1_mlp_seed0_loss.png
"""

import argparse
import random
from copy import deepcopy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn

from mustcite import save_results
from splits import artist_disjoint_split

ROOT = Path(__file__).resolve().parent
METADATA = ROOT / "data" / "wikiart_selected" / "metadata.csv"

IMAGE_SIZE = 64
CROP_PAD = 8  # train images are loaded 8px larger and randomly cropped back to 64
MAX_EPOCHS = 40
PATIENCE = 8
BATCH_SIZE = 64
WEIGHT_DECAY = 1e-3
LABEL_SMOOTHING = 0.1
CLASSES = 5
LABELS = ["Abstract_Expressionism", "Cubism", "Expressionism", "Impressionism", "Realism"]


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


def load_images(df, image_size):
    """Resize every painting to image_size and return uint8 NHWC pixels."""
    pixels = np.empty((len(df), image_size, image_size, 3), dtype=np.uint8)
    for i, path in enumerate(df.image_path):
        image = Image.open(ROOT / path).convert("RGB").resize((image_size, image_size))
        pixels[i] = np.asarray(image)
    return pixels


def to_tensor(pixels, indices, mean, std, device):
    x = torch.from_numpy(pixels[indices]).permute(0, 3, 1, 2).float().to(device) / 255.0
    x = (x - mean) / std
    return x


def random_crop(x, size):
    """Random crop per image; x is N x 3 x (size+pad) x (size+pad)."""
    pad = x.shape[-1] - size
    offsets = torch.randint(0, pad + 1, (len(x), 2), device=x.device)
    return torch.stack([x[i, :, offsets[i, 0]:offsets[i, 0] + size, offsets[i, 1]:offsets[i, 1] + size]
                        for i in range(len(x))])


def center_crop(x, size):
    start = (x.shape[-1] - size) // 2
    return x[:, :, start:start + size, start:start + size]


def augment(x):
    """Random horizontal flip plus a mild brightness/contrast jitter."""
    flip = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip, torch.flip(x, dims=[3]), x)
    scale = 1.0 + (torch.rand(len(x), 1, 1, 1, device=x.device) - 0.5) * 0.4
    shift = (torch.rand(len(x), 1, 1, 1, device=x.device) - 0.5) * 0.2
    return x * scale + shift


def make_flat_mlp(hidden, dropout):
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(IMAGE_SIZE * IMAGE_SIZE * 3, hidden),
        nn.BatchNorm1d(hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, hidden // 2),
        nn.BatchNorm1d(hidden // 2),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden // 2, CLASSES),
    )


class MixerBlock(nn.Module):
    """MLP-Mixer block: one MLP mixes patches, one MLP mixes channels. No convolutions."""

    def __init__(self, tokens, dim, dropout):
        super().__init__()
        self.norm_tokens = nn.LayerNorm(dim)
        self.mix_tokens = nn.Sequential(
            nn.Linear(tokens, tokens * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(tokens * 2, tokens))
        self.norm_channels = nn.LayerNorm(dim)
        self.mix_channels = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim))

    def forward(self, x):
        y = self.mix_tokens(self.norm_tokens(x).transpose(1, 2)).transpose(1, 2)
        x = x + y
        return x + self.mix_channels(self.norm_channels(x))


class PatchMLP(nn.Module):
    """Split the image into 8x8 patches, embed each with a linear layer, mix with MLP blocks."""

    def __init__(self, patch, dim, depth, dropout):
        super().__init__()
        tokens = (IMAGE_SIZE // patch) ** 2
        self.patch = patch
        self.embed = nn.Linear(3 * patch * patch, dim)
        self.position = nn.Parameter(torch.zeros(1, tokens, dim))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.Sequential(*[MixerBlock(tokens, dim, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, CLASSES)

    def forward(self, x):
        patches = x.unfold(2, self.patch, self.patch).unfold(3, self.patch, self.patch)
        batch, channels, rows, cols, height, width = patches.shape
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(batch, rows * cols, channels * height * width)
        x = self.embed(patches) + self.position
        x = self.blocks(x).mean(dim=1)
        return self.head(self.norm(x))


def make_model(args):
    if args.arch == "flat":
        return make_flat_mlp(args.hidden, args.dropout)
    return PatchMLP(args.patch, args.hidden, args.depth, args.dropout)


@torch.no_grad()
def predict(model, x):
    model.eval()
    outputs = [model(x[start:start + 512]).argmax(dim=1) for start in range(0, len(x), 512)]
    return torch.cat(outputs).cpu().numpy()


@torch.no_grad()
def loss_of(model, criterion, x, y):
    model.eval()
    total = 0.0
    for start in range(0, len(x), 512):
        chunk = x[start:start + 512]
        total += criterion(model(chunk), y[start:start + 512]).item() * len(chunk)
    return total / len(x)


def metrics_of(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=range(CLASSES), zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(CLASSES)).tolist(),
        "labels": LABELS,
    }


def train(model, criterion, optimizer, x_train, y_train, x_val, y_val, patience):
    """Train with early stopping on validation macro-F1 and return the best weights and history."""
    history = {"train_loss": [], "val_loss": [], "val_accuracy": [], "val_macro_f1": []}
    best_score, best_epoch, best_state = -1.0, -1, None

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(x_train), device=x_train.device)
        running = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            index = order[start:start + BATCH_SIZE]
            xb = augment(random_crop(x_train[index], IMAGE_SIZE))
            yb = y_train[index]

            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(xb)
        train_loss = running / len(x_train)

        val_pred = predict(model, x_val)
        val_accuracy = accuracy_score(y_val.cpu().numpy(), val_pred)
        val_f1 = f1_score(y_val.cpu().numpy(), val_pred, average="macro", zero_division=0)
        val_loss = loss_of(model, criterion, x_val, y_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        history["val_macro_f1"].append(val_f1)
        print(f"epoch {epoch:2d} train_loss {train_loss:.4f} val_loss {val_loss:.4f} "
              f"val_acc {val_accuracy:.4f} val_f1 {val_f1:.4f}")

        if val_f1 > best_score:
            best_score, best_epoch = val_f1, epoch
            best_state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            print(f"early stop at epoch {epoch} (best epoch {best_epoch})")
            break

    model.load_state_dict(best_state)
    return model, best_epoch, history


def save_loss_figure(path, history, best_epoch):
    fig, ax = plt.subplots(figsize=(6, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], label="train loss")
    ax.plot(epochs, history["val_loss"], label="validation loss")
    ax.axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch ({best_epoch})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("Level 1 MLP: train and validation loss")
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arch", choices=["patch", "flat"], default="patch",
                        help="patch = MLP-Mixer style on 8x8 patches; flat = MLP on all pixels.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128, help="Embedding size (patch) or first layer width (flat).")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--depth", type=int, default=2, help="Number of mixer blocks (patch arch).")
    parser.add_argument("--patch", type=int, default=8)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--run-name", default=None, help="Results file prefix; defaults to level1_mlp_seed<seed>.")
    parser.add_argument("--test", action="store_true", help="Also evaluate the test split once.")
    parser.add_argument("--figure", default=None, help="Optional PNG path for the loss figure.")
    args = parser.parse_args()

    set_seed(args.seed)
    device = pick_device()
    print(f"device: {device}")

    load_size = IMAGE_SIZE + CROP_PAD
    df = pd.read_csv(METADATA)
    pixels = load_images(df, load_size)
    label_of = {label: i for i, label in enumerate(LABELS)}
    y_all = df["style"].map(label_of).to_numpy()
    train_idx, val_idx, test_idx = artist_disjoint_split(df)
    print(f"split sizes: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    train_pixels = pixels[train_idx].reshape(-1, 3).astype(np.float32) / 255.0
    mean = torch.tensor(train_pixels.mean(axis=0), device=device).view(1, 3, 1, 1)
    std = torch.tensor(train_pixels.std(axis=0) + 1e-6, device=device).view(1, 3, 1, 1)

    x_train = to_tensor(pixels, train_idx, mean, std, device)
    y_train = torch.tensor(y_all[train_idx], device=device)
    x_val = center_crop(to_tensor(pixels, val_idx, mean, std, device), IMAGE_SIZE)
    y_val = torch.tensor(y_all[val_idx], device=device)

    model = make_model(args).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    model, best_epoch, history = train(model, criterion, optimizer, x_train, y_train,
                                       x_val, y_val, args.patience)

    if args.arch == "patch":
        model_text = (f"patch MLP: {args.patch}x{args.patch} patches, embed {args.hidden}, "
                      f"{args.depth} mixer blocks, dropout {args.dropout}")
    else:
        model_text = (f"flat MLP {IMAGE_SIZE * IMAGE_SIZE * 3}-{args.hidden}-{args.hidden // 2}-5, "
                      f"BatchNorm, ReLU, dropout {args.dropout}")

    config = {
        "data": "Artificio/WikiArt_Full, 1000 images per style, 5 styles",
        "split": "artist-disjoint, 70/15/15, seed=0",
        "model": model_text,
        "optimizer": f"AdamW lr={args.lr}, weight_decay={args.weight_decay}",
        "loss": f"cross-entropy, label smoothing {LABEL_SMOOTHING}",
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": args.patience,
        "selection": "best validation macro-F1",
        "augmentation": "random crop 72->64, horizontal flip, brightness/contrast jitter",
        "image_size": IMAGE_SIZE,
        "best_epoch": best_epoch,
        "epochs_run": len(history["train_loss"]),
        "seed": args.seed,
    }

    base = args.run_name or f"level1_mlp_seed{args.seed}"
    if base.endswith("_val"):
        base = base[:-4]

    val_pred = predict(model, x_val)
    val_metrics = metrics_of(y_val.cpu().numpy(), val_pred)
    val_metrics["history"] = history
    save_results(f"{base}_val", val_metrics, config)
    print(f"validation: accuracy {val_metrics['accuracy']:.4f} macro-F1 {val_metrics['macro_f1']:.4f}")

    if args.test:
        x_test = center_crop(to_tensor(pixels, test_idx, mean, std, device), IMAGE_SIZE)
        y_test = torch.tensor(y_all[test_idx], device=device)
        test_pred = predict(model, x_test)
        test_metrics = metrics_of(y_test.cpu().numpy(), test_pred)
        save_results(f"{base}_test", test_metrics, {**config, "evaluated_on": "test"})
        print(f"test: accuracy {test_metrics['accuracy']:.4f} macro-F1 {test_metrics['macro_f1']:.4f}")

    if args.figure:
        save_loss_figure(args.figure, history, best_epoch)
        print(f"wrote {args.figure}")


if __name__ == "__main__":
    main()
