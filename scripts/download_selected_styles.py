"""Download the full WikiArt dataset and build the five-style subset.

Source: Artificio/WikiArt_Full on Hugging Face (103,250 paintings, 256px images,
with title, artist, date and style). Most WikiArt mirrors on the Hub are truncated
or sorted by style, which makes an artist-balanced 1000-per-style subset impossible,
so this script reads the parquet shards directly.

For each of the five styles it keeps `--per-style` images, taking them from artists
round-robin (one image per artist per pass). That spreads the subset over many
artists instead of letting one painter dominate a style.

Run:
    python scripts/download_selected_styles.py

Writes data/wikiart_selected/images/<style>/*.jpg and metadata.csv.
"""

import argparse
import shutil
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "wikiart_selected"
IMAGE_DIR = DATA_DIR / "images"

REPO = "Artificio/WikiArt_Full"

# The Hub mirror spells styles with spaces; the project uses the huggan label style.
STYLE_MAP = {
    "Abstract Expressionism": "Abstract_Expressionism",
    "Cubism": "Cubism",
    "Expressionism": "Expressionism",
    "Impressionism": "Impressionism",
    "Realism": "Realism",
}

IMAGE_SIZE = 256
JPEG_QUALITY = 90


def shard_paths(local_dir=None):
    local = snapshot_download(REPO, repo_type="dataset",
                              allow_patterns="data/*.parquet", local_dir=local_dir)
    return sorted(Path(local).glob("data/*.parquet"))


def read_metadata(paths):
    """One cheap pass over the metadata columns only (the image column is skipped)."""
    frames = []
    for file_index, path in enumerate(paths):
        table = pq.read_table(path, columns=["title", "artist", "date", "style", "filename"])
        frame = table.to_pandas()
        frame["file_index"] = file_index
        frame["row_index"] = np.arange(len(frame))
        frames.append(frame)
    meta = pd.concat(frames, ignore_index=True)
    meta = meta[meta["style"].isin(STYLE_MAP)].reset_index(drop=True)
    meta["style"] = meta["style"].map(STYLE_MAP)
    # Some rows have a date or a scraped title in the artist column (titles containing
    # a colon were split into artist/title). Those fake artists are almost always seen
    # once, or contain a lowercase stop word and very few works, so drop them.
    meta = meta[meta["artist"].notna()]
    artist = meta["artist"].astype(str).str.strip()
    times_seen = artist.map(artist.value_counts())
    stop_words = artist.str.contains(r"\b(of|the|and|with|in|for|on|at|from)\b", case=False)
    keep = (~artist.str.match(r"^\d")
            & (times_seen >= 2)
            & (artist.str.split().str.len() <= 7)
            & ~(stop_words & (times_seen < 10)))
    return meta[keep].reset_index(drop=True)


def pick_balanced(meta, per_style, seed):
    """Round-robin over artists within each style, so no artist dominates the subset."""
    rng = np.random.default_rng(seed)
    chosen = []
    for style in sorted(meta["style"].unique()):
        rows = meta[meta["style"] == style].sample(frac=1.0, random_state=seed)
        by_artist = {artist: frame.index.tolist() for artist, frame in rows.groupby("artist")}
        artists = list(rng.permutation(sorted(by_artist)))
        picked = []
        while len(picked) < per_style:
            progressed = False
            for artist in artists:
                if not by_artist[artist]:
                    continue
                picked.append(by_artist[artist].pop(0))
                progressed = True
                if len(picked) == per_style:
                    break
            if not progressed:
                break
        chosen.extend(picked)
        print(f"{style}: {len(picked)} images from {len({meta.loc[i, 'artist'] for i in picked})} artists")
    return meta.loc[chosen].reset_index(drop=True)


def clean_year(value):
    """Dates arrive as strings, but blanks become None/NaN and some years become floats."""
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in ("", "none", "nan", "nat"):
        return ""
    return text[:-2] if text.endswith(".0") else text


def save_images(meta, paths):
    """Second pass: read only the chosen images and write them as small JPEGs."""
    if IMAGE_DIR.exists():
        shutil.rmtree(IMAGE_DIR)

    wanted = {(row.file_index, row.row_index): position
              for position, row in enumerate(meta.itertuples())}
    records = {}
    counts = {}
    for file_index, path in enumerate(paths):
        start = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["image"]):
            images = batch.column("image")
            for offset in range(len(batch)):
                position = wanted.get((file_index, start + offset))
                if position is None:
                    continue
                raw = images[offset].as_py()["bytes"]
                image = Image.open(BytesIO(raw)).convert("RGB")
                image.thumbnail((IMAGE_SIZE, IMAGE_SIZE))
                style = meta.loc[position, "style"]
                style_dir = IMAGE_DIR / style
                style_dir.mkdir(parents=True, exist_ok=True)
                index = counts.get(style, 0)
                counts[style] = index + 1
                image_path = style_dir / f"painting_{index:05d}.jpg"
                image.save(image_path, format="JPEG", quality=JPEG_QUALITY)
                records[position] = image_path.relative_to(PROJECT_ROOT).as_posix()
            start += len(batch)

    kept = sorted(records)
    meta = meta.loc[kept].reset_index(drop=True)
    meta["image_path"] = [records[position] for position in kept]
    meta["year"] = meta["date"].map(clean_year)
    meta = meta[["image_path", "style", "artist", "title", "year"]]
    meta.to_csv(DATA_DIR / "metadata.csv", index=False)
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-style", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--local-dir", default=None,
                        help="Optional directory that already holds the downloaded parquet shards.")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths = shard_paths(args.local_dir)
    meta = read_metadata(paths)
    meta = pick_balanced(meta, args.per_style, args.seed)
    meta = save_images(meta, paths)

    print("\nSaved subset summary:")
    for style, frame in meta.groupby("style"):
        print(f"{style}: {len(frame)} images, {frame.artist.nunique()} artists")
    print(f"metadata saved to {(DATA_DIR / 'metadata.csv').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
