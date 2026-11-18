"""Check the WikiArt data: counts per style and split, and three samples of each style.

Run:
    python3 data_check.py

Prints a markdown table for README section 3 and writes samples.md.
It reuses the split from level0_wikiart.py so the counts match the level 0 baseline.
"""

from pathlib import Path

import pandas as pd

from level0_wikiart import METADATA, split_indices
from mustcite import save_results

SPLITS = ("train", "val", "test")


def main():
    df = pd.read_csv(METADATA)
    styles = sorted(df["style"].unique())

    train_idx, val_idx, test_idx = split_indices(df["style"])
    data = {
        "train": df.iloc[train_idx],
        "val": df.iloc[val_idx],
        "test": df.iloc[test_idx],
    }

    per_class = {
        style: {split: int((part["style"] == style).sum()) for split, part in data.items()}
        for style in styles
    }
    per_split = {split: len(part) for split, part in data.items()}

    print("| Class | Train | Validation | Test |")
    print("|---|---:|---:|---:|")
    for style, counts in per_class.items():
        cells = " | ".join(str(counts[split]) for split in SPLITS)
        print(f"| {style} | {cells} |")
    cells = " | ".join(str(per_split[split]) for split in SPLITS)
    print(f"| **total** | {cells} |")

    save_results(
        "data_check_wikiart",
        {"per_class": per_class, "per_split": per_split},
        {"data": "data/wikiart_selected/metadata.csv",
         "split": "per-style 70/15/15, seed=0",
         "classes": styles},
    )

    lines = [
        "# WikiArt samples",
        "",
        "Three training examples per style from `data/wikiart_selected/metadata.csv`.",
        "",
    ]
    for style in styles:
        lines += [f"## {style}", ""]
        for row in data["train"][data["train"]["style"] == style].head(3).itertuples():
            lines += [f"![{style}]({row.image_path})", "", f"*{row.artist}*", ""]

    Path(__file__).with_name("samples.md").write_text("\n".join(lines))
    print(f"\nWrote samples.md ({3 * len(styles)} examples)")


if __name__ == "__main__":
    main()
