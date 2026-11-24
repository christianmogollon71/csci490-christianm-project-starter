"""Level 0 baseline for WikiArt style classification.

Input: a painting image. Output: one of the five styles in data/wikiart_selected.

The model is deliberately simple and fixed, not tuned: each image becomes an 8x8x8
RGB color histogram (512 numbers) and a logistic regression classifies it. Color
histograms were chosen so Level 0 matches the handcrafted-feature baseline described
in the README. The split is artist-disjoint: all paintings by one artist are in one
split only. Use the validation split while developing; evaluate test once.

Run validation:
    python level0_wikiart.py

Run the final test evaluation once:
    python level0_wikiart.py --test
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from mustcite import save_results
from splits import artist_disjoint_split

ROOT = Path(__file__).resolve().parent
METADATA = ROOT / "data" / "wikiart_selected" / "metadata.csv"

IMAGE_SIZE = 128  # histograms are computed on a 128x128 copy of each painting
BINS = 8  # 8 bins per color channel -> 8*8*8 = 512 histogram bins
SEED = 0


def load_histograms(df):
    """8x8x8 RGB histogram per image, normalized to sum to one."""
    rows = []
    for path in df.image_path:
        image = Image.open(ROOT / path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        pixels = np.asarray(image, dtype=np.uint8)
        codes = ((pixels[..., 0] // 32) * 64
                 + (pixels[..., 1] // 32) * 8
                 + (pixels[..., 2] // 32))
        hist = np.bincount(codes.ravel(), minlength=BINS ** 3).astype(np.float32)
        rows.append(hist / hist.sum())
    return np.stack(rows)


def evaluate_styles(y_true, y_pred, labels):
    """Accuracy, macro-F1 and the confusion matrix (rows: true style, columns: predicted)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": list(labels),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true",
                        help="Evaluate the test split once the configuration is final.")
    args = parser.parse_args()

    df = pd.read_csv(METADATA)
    labels = sorted(df["style"].unique())
    X = load_histograms(df)
    y = df["style"].to_numpy()

    train_idx, val_idx, test_idx = artist_disjoint_split(df)
    print(f"split sizes: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    config = {
        "data": "Artificio/WikiArt_Full, 1000 images per style, 5 styles",
        "features": f"{BINS}x{BINS}x{BINS} RGB color histogram, L1-normalized, {IMAGE_SIZE}px",
        "model": "logistic regression, C=1.0, max_iter=2000",
        "split": "artist-disjoint, 70/15/15, seed=0",
        "image_size": IMAGE_SIZE,
        "seed": SEED,
    }

    scaler = StandardScaler().fit(X[train_idx])
    model = LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)
    model.fit(scaler.transform(X[train_idx]), y[train_idx])

    if args.test:
        split_name, idx = "test", test_idx
    else:
        split_name, idx = "val", val_idx

    pred = model.predict(scaler.transform(X[idx]))
    metrics = evaluate_styles(y[idx], pred, labels)
    save_results(f"level0_wikiart_{split_name}", metrics, config)


if __name__ == "__main__":
    main()
