"""Summarize the three Level 2 seeds into one results file.

Run after level2_vit.py has produced seed 0, 1 and 2 for both validation and test:
    python summarize_level2.py
"""

import json
import statistics
from pathlib import Path

from mustcite import save_results

ROOT = Path(__file__).resolve().parent
SEEDS = [0, 1, 2]


def read(split, seed):
    path = ROOT / "results" / f"level2_vit_seed{seed}_{split}.json"
    return json.loads(path.read_text())["metrics"]


def main():
    metrics = {"seeds": SEEDS}
    inputs = []
    for split in ("val", "test"):
        runs = [read(split, seed) for seed in SEEDS]
        inputs += [f"results/level2_vit_seed{seed}_{split}.json" for seed in SEEDS]
        for key in ("accuracy", "macro_f1"):
            values = [run[key] for run in runs]
            metrics[f"{split}_{key}_mean"] = statistics.mean(values)
            metrics[f"{split}_{key}_std"] = statistics.stdev(values)

    config = {
        "model": "vit_tiny_patch16_224, ImageNet-pretrained, 5,525,381 parameters, "
                 "12 transformer blocks, dropout 0.2, drop-path 0.1",
        "selection": "chosen on validation with seed 0, then rerun with seeds 0, 1, 2",
        "statistic": "mean and sample standard deviation (ddof=1) over the three seeds",
        "inputs": inputs,
    }
    save_results("level2_vit_summary", metrics, config)


if __name__ == "__main__":
    main()
