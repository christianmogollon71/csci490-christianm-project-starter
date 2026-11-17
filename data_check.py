"""Check the Task A data: counts per venue and split, and three samples of each venue.

Run:
    python3 data_check.py

Prints a markdown table for README section 3 and writes samples.md.
"""

from pathlib import Path

from mustcite import VENUES, load_task_a, save_results

SPLITS = ("train", "val", "test")
NAMES = {"train": "Train", "val": "Validation", "test": "Test"}

train, val, test = load_task_a()
data = dict(zip(SPLITS, (train, val, test)))

per_class = {
    venue: {split: int((df.label == index).sum()) for split, df in data.items()}
    for index, venue in enumerate(VENUES)
}
per_split = {split: len(df) for split, df in data.items()}

print("| Class | Train | Validation | Test |")
print("|---|---:|---:|---:|")
for venue, counts in per_class.items():
    cells = " | ".join(str(counts[split]) for split in SPLITS)
    print(f"| {venue} | {cells} |")
cells = " | ".join(str(per_split[split]) for split in SPLITS)
print(f"| **total** | {cells} |")

save_results(
    "data_check_task_a",
    {"per_class": per_class, "per_split": per_split},
    {"task": "A", "source": "load_task_a()", "split": "fixed by year"},
)


def clean(text):
    return " ".join(str(text).split())


lines = [
    "# Task A samples",
    "",
    "Three training examples per venue, from `load_task_a()` "
    "(train = 2020-2023).",
    "",
]
for index, venue in enumerate(VENUES):
    lines += [f"## {venue}", ""]
    for row in train[train.label == index].head(3).itertuples():
        lines += [f"### {row.year}: {clean(row.title)}", "", clean(row.abstract), ""]

Path(__file__).with_name("samples.md").write_text("\n".join(lines))
print(f"\nWrote samples.md ({sum(1 for line in lines if line.startswith('### '))} examples)")
