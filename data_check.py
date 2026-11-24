"""Check the WikiArt data: counts per style and split, and artists per style and split.

Run:
    python data_check.py

Prints markdown tables for README section 3 and writes results/data_check_wikiart.json.
It uses the same artist-disjoint split as level0_wikiart.py, so the counts match the
level 0 baseline and no artist appears in more than one split.
"""

from pathlib import Path

import pandas as pd

from mustcite import save_results
from splits import MIN_ARTISTS, SPLITS, artist_disjoint_split, split_report

METADATA = Path(__file__).resolve().parent / "data" / "wikiart_selected" / "metadata.csv"


def main():
    df = pd.read_csv(METADATA)
    styles = sorted(df["style"].unique())

    train_idx, val_idx, test_idx = artist_disjoint_split(df)
    report = split_report(df, train_idx, val_idx, test_idx)

    per_class = {
        row["style"]: {split: row[f"{split}_images"] for split in SPLITS}
        for row in report
    }
    artists_per_class = {
        row["style"]: {split: row[f"{split}_artists"] for split in SPLITS}
        for row in report
    }
    per_split = {
        "train": len(train_idx), "val": len(val_idx), "test": len(test_idx)
    }

    print("| Class | Train | Validation | Test |")
    print("|---|---:|---:|---:|")
    for style in styles:
        counts = per_class[style]
        print(f"| {style} | {counts['train']} | {counts['val']} | {counts['test']} |")
    print(f"| **total** | {per_split['train']} | {per_split['val']} | {per_split['test']} |")

    print("\n| Class | Train artists | Validation artists | Test artists |")
    print("|---|---:|---:|---:|")
    for style in styles:
        counts = artists_per_class[style]
        print(f"| {style} | {counts['train']} | {counts['val']} | {counts['test']} |")

    thin = [f"{style}/{split}"
            for style in styles for split in ("val", "test")
            if artists_per_class[style][split] < MIN_ARTISTS]
    if thin:
        print(f"\nWARNING: fewer than {MIN_ARTISTS} artists in: {', '.join(thin)}")
    else:
        print(f"\nOK: every style has at least {MIN_ARTISTS} artists in validation and test.")

    all_artists = {split: set(df.iloc[idx]["artist"]) for split, idx in
                   (("train", train_idx), ("val", val_idx), ("test", test_idx))}
    overlap = ((all_artists["train"] & all_artists["val"])
               | (all_artists["train"] & all_artists["test"])
               | (all_artists["val"] & all_artists["test"]))
    print(f"artists shared between splits: {len(overlap)}")

    save_results(
        "data_check_wikiart",
        {
            "per_class": per_class,
            "per_split": per_split,
            "artists_per_class": artists_per_class,
            "artists_per_split": {split: len(names) for split, names in all_artists.items()},
            "shared_artists": len(overlap),
        },
        {
            "data": "Artificio/WikiArt_Full, 1000 images per style, 5 styles",
            "split": "artist-disjoint, 70/15/15, seed=0",
            "classes": styles,
        },
    )


if __name__ == "__main__":
    main()
