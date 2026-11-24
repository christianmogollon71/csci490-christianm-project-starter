"""Write samples.md with three training examples per style, and small image files.

The images live in figures/samples/ (not in data/, which is gitignored) so the
markdown renders on GitHub. Each image is resized to at most 320px.

Run:
    python scripts/make_samples.py
"""

import sys
from pathlib import Path

import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from splits import artist_disjoint_split  # noqa: E402

METADATA = PROJECT_ROOT / "data" / "wikiart_selected" / "metadata.csv"
OUTPUT_DIR = PROJECT_ROOT / "figures" / "samples"
EXAMPLES = 3
SIZE = 320
JPEG_QUALITY = 82


def main():
    df = pd.read_csv(METADATA)
    train_idx, _, _ = artist_disjoint_split(df)
    train = df.iloc[train_idx]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# WikiArt samples",
        "",
        "Three training examples per style, resized so the files can be committed.",
        "",
    ]

    for style in sorted(train["style"].unique()):
        part = train[train["style"] == style].sort_values(["artist", "title"])
        picked = part.drop_duplicates("artist").head(EXAMPLES)
        lines += [f"## {style}", ""]
        for number, row in enumerate(picked.itertuples(), start=1):
            rel = Path(row.image_path).relative_to("data/wikiart_selected/images")
            name = f"{row.style}_{number}.jpg"
            image = Image.open(PROJECT_ROOT / row.image_path).convert("RGB")
            image.thumbnail((SIZE, SIZE))
            image.save(OUTPUT_DIR / name, format="JPEG", quality=JPEG_QUALITY)
            title = row.title if isinstance(row.title, str) and row.title else "(untitled)"
            year = row.year if isinstance(row.year, str) and row.year else "year unknown"
            lines += [
                f"![{style}](figures/samples/{name})",
                "",
                f"**{title}** — {row.artist}, {year} — label: `{style}`",
                "",
            ]

    (PROJECT_ROOT / "samples.md").write_text("\n".join(lines))
    print(f"wrote samples.md and {EXAMPLES * len(sorted(train['style'].unique()))} images "
          f"to {OUTPUT_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
