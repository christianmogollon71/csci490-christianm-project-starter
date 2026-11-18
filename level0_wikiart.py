"""Level 0 baseline for WikiArt style classification.

Input: a painting image. Output: one of the five styles in data/wikiart_selected.

The model is deliberately simple and fixed, not tuned: images are shrunk to 32x32
RGB pixels and classified with logistic regression. Use the validation split while
developing; evaluate the test split once, after the configuration is final.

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

ROOT = Path(__file__).resolve().parent
METADATA = ROOT / "data" / "wikiart_selected" / "metadata.csv"

IMAGE_SIZE = 32
SEED = 0
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15


def load_images(df):
    """Load each image, resize to IMAGE_SIZE x IMAGE_SIZE, and flatten to one row of pixels."""
    rows = []
    for path in df.image_path:
        image = Image.open(ROOT / path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        rows.append(np.asarray(image, dtype=np.float32).ravel() / 255.0)
    return np.stack(rows)


def split_indices(labels):
    """Seeded per-style split so every style appears in train, validation and test alike."""
    rng = np.random.default_rng(SEED)
    train, val, test = [], [], []
    for style in sorted(labels.unique()):
        idx = np.flatnonzero(labels.to_numpy() == style)
        idx = rng.permutation(idx)
        n_train = int(round(TRAIN_FRAC * len(idx)))
        n_val = int(round(VAL_FRAC * len(idx)))
        train.extend(idx[:n_train])
        val.extend(idx[n_train:n_train + n_val])
        test.extend(idx[n_train + n_val:])
    return np.array(train), np.array(val), np.array(test)


def evaluate_styles(y_true, y_pred, labels):
    """Accuracy, macro-F1 and the confusion matrix (rows: true style, columns: predicted, label order)."""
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
    X = load_images(df)
    y = df["style"].to_numpy()

    train_idx, val_idx, test_idx = split_indices(df["style"])
    print(f"split sizes: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    config = {
        "data": "data/wikiart_selected, 20 images per style, 5 styles",
        "features": f"{IMAGE_SIZE}x{IMAGE_SIZE} RGB pixels scaled to [0,1], standardized",
        "model": "logistic regression, C=1.0, max_iter=2000",
        "split": "per-style 70/15/15, seed=0",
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
