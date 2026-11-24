"""Artist-disjoint train/validation/test split for the WikiArt subset.

Related samples must stay together: every painting by an artist goes to exactly one
split, so no artist appears in both training and test. Artists are assigned greedily
and then improved by local search so that each style keeps roughly the 70/15/15 image
ratio and every split has at least MIN_ARTISTS painters of that style.

Run directly to print the split report:
    python splits.py
"""

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")
FRACTIONS = np.array([0.70, 0.15, 0.15])
MIN_ARTISTS = 3
SEED = 0


def artist_disjoint_split(df, seed=SEED, iterations=40000):
    """Return (train_idx, val_idx, test_idx) with no artist in more than one split."""
    styles = sorted(df["style"].unique())
    artists = sorted(df["artist"].unique())
    style_index = {style: i for i, style in enumerate(styles)}
    artist_index = {artist: i for i, artist in enumerate(artists)}

    # counts[a, s] = images by artist a in style s
    counts = np.zeros((len(artists), len(styles)), dtype=np.int64)
    for row in df.itertuples():
        counts[artist_index[row.artist], style_index[row.style]] += 1

    target = (counts.sum(axis=0)[None, :] * FRACTIONS[:, None]).round().astype(np.int64)
    rng = np.random.default_rng(seed)

    def costs(per_split, artist_counts):
        # squared relative error of image counts, plus a penalty for tiny artist sets
        error = ((per_split - target) / np.maximum(target, 1)) ** 2
        sparse = np.maximum(0, MIN_ARTISTS - artist_counts[1:]) ** 2
        return error.sum() + 10.0 * sparse.sum()

    def state(assignment):
        per_split = np.zeros((3, len(styles)), dtype=np.int64)
        artist_counts = np.zeros((3, len(styles)), dtype=np.int64)
        for split in range(3):
            in_split = assignment == split
            per_split[split] = counts[in_split].sum(axis=0)
            artist_counts[split] = (counts[in_split] > 0).sum(axis=0)
        return per_split, artist_counts

    # Greedy start: place the biggest artists where they reduce the largest deficits.
    assignment = np.zeros(len(artists), dtype=np.int64)
    per_split = np.zeros((3, len(styles)), dtype=np.int64)
    for artist in np.argsort(-counts.sum(axis=1), kind="stable"):
        remaining = target - per_split
        score = counts[artist] @ (remaining / np.maximum(target, 1)).T
        score = score + rng.uniform(0, 1e-6, size=3)
        split = int(np.argmax(score))
        assignment[artist] = split
        per_split[split] += counts[artist]

    per_split, artist_counts = state(assignment)
    best = costs(per_split, artist_counts)

    # Local search: try moving one artist to another split, keep improvements.
    for _ in range(iterations):
        artist = int(rng.integers(len(artists)))
        old_split = int(assignment[artist])
        new_split = int(rng.choice([s for s in range(3) if s != old_split]))

        trial_per_split = per_split.copy()
        trial_per_split[old_split] -= counts[artist]
        trial_per_split[new_split] += counts[artist]

        trial_assign = assignment.copy()
        trial_assign[artist] = new_split
        trial_counts = artist_counts.copy()
        for style in range(len(styles)):
            if counts[artist, style] == 0:
                continue
            trial_counts[old_split, style] -= 1
            trial_counts[new_split, style] += 1

        trial = costs(trial_per_split, trial_counts)
        if trial < best:
            assignment, per_split, artist_counts, best = (
                trial_assign, trial_per_split, trial_counts, trial)

    split_of = dict(zip(artists, assignment.tolist()))
    masks = [df["artist"].map(split_of) == split for split in range(3)]
    return tuple(np.flatnonzero(mask.to_numpy()) for mask in masks)


def split_report(df, train_idx, val_idx, test_idx):
    """Image and artist counts per style and split, as a list of dicts."""
    idx = {"train": train_idx, "val": val_idx, "test": test_idx}
    report = []
    for style in sorted(df["style"].unique()):
        row = {"style": style}
        for name in SPLITS:
            part = df.iloc[idx[name]]
            part = part[part["style"] == style]
            row[f"{name}_images"] = int(len(part))
            row[f"{name}_artists"] = int(part["artist"].nunique())
        report.append(row)
    return report


def main():
    from pathlib import Path

    root = Path(__file__).resolve().parent
    df = pd.read_csv(root / "data" / "wikiart_selected" / "metadata.csv")
    indices = artist_disjoint_split(df)

    print("| Class | Train images | Train artists | Val images | Val artists | Test images | Test artists |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for row in split_report(df, *indices):
        print(f"| {row['style']} | {row['train_images']} | {row['train_artists']} | "
              f"{row['val_images']} | {row['val_artists']} | {row['test_images']} | {row['test_artists']} |")

    train, val, test = (set(df.iloc[i]["artist"]) for i in indices)
    print(f"\nartists: train={len(train)} val={len(val)} test={len(test)} "
          f"overlap={len(train & val) + len(train & test) + len(val & test)}")


if __name__ == "__main__":
    main()
