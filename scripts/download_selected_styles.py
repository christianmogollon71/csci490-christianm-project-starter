import csv
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "wikiart_selected"
IMAGE_DIR = DATA_DIR / "images"

SELECTED_STYLES = [
    "Realism",
    "Impressionism",
    "Cubism",
    "Abstract_Expressionism",
    "Expressionism",
]

IMAGES_PER_STYLE = 20

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

# Inspect the label definitions without downloading the full dataset.
preview = load_dataset(
    "huggan/wikiart",
    split="train",
    streaming=True,
)

style_feature = preview.features["style"]
artist_feature = preview.features["artist"]

missing = set(SELECTED_STYLES) - set(style_feature.names)

if missing:
    raise ValueError(f"These style labels were not found: {sorted(missing)}")

# Convert the names to the integer labels used by the dataset.
selected_style_ids = [
    style_feature.str2int(style)
    for style in SELECTED_STYLES
]

# Filter the Parquet data while streaming.
dataset = load_dataset(
    "huggan/wikiart",
    split="train",
    streaming=True,
    filters=[("style", "in", selected_style_ids)],
)

counts = Counter()
artists_by_style = defaultdict(set)
rows = []

for stream_index, example in enumerate(dataset):
    style = style_feature.int2str(example["style"])
    artist = artist_feature.int2str(example["artist"])

    # Defensive check: never save a style outside our selection.
    if style not in SELECTED_STYLES:
        continue

    if counts[style] >= IMAGES_PER_STYLE:
        continue

    # Unknown artist identities cannot support our artist-disjoint study.
    if artist == "Unknown Artist":
        continue

    style_dir = IMAGE_DIR / style
    style_dir.mkdir(parents=True, exist_ok=True)

    filename = f"painting_{stream_index:06d}.jpg"
    image_path = style_dir / filename

    image = example["image"].convert("RGB")
    image.save(image_path, format="JPEG", quality=95)

    rows.append({
        "image_path": image_path.relative_to(PROJECT_ROOT).as_posix(),
        "style": style,
        "artist": artist,
    })

    counts[style] += 1
    artists_by_style[style].add(artist)

    print(f"{style}: {counts[style]}/{IMAGES_PER_STYLE}")

    if all(
        counts[style] >= IMAGES_PER_STYLE
        for style in SELECTED_STYLES
    ):
        break

metadata_path = DATA_DIR / "metadata.csv"

with metadata_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["image_path", "style", "artist"],
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nSaved dataset summary:")

for style in SELECTED_STYLES:
    print(
        f"{style}: {counts[style]} images, "
        f"{len(artists_by_style[style])} distinct artists"
    )

    if counts[style] < IMAGES_PER_STYLE:
        print("  WARNING: Not enough eligible images were found.")

print(f"\nMetadata saved to: {metadata_path}")
