#!/usr/bin/env python3
from __future__ import annotations

from _bootstrap import add_source_tree

ROOT = add_source_tree()

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dehgat.metrics import compute_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate consecutive out-of-time prediction windows")
    parser.add_argument("--predictions", required=True, help="NPZ file with id, label, and probability arrays")
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--output", default="results/rolling_windows.csv")
    args = parser.parse_args()

    data = np.load(args.predictions)
    order = np.argsort(data["id"], kind="mergesort")
    identifiers = data["id"][order]
    labels = data["label"][order]
    probabilities = data["probability"][order]
    rows = []
    for window_id, positions in enumerate(np.array_split(np.arange(len(order)), args.windows), start=1):
        metrics = compute_metrics(labels[positions], probabilities[positions], args.threshold)
        row = {
            "window": window_id,
            "start_id": int(identifiers[positions[0]]),
            "end_id": int(identifiers[positions[-1]]),
            "samples": int(len(positions)),
            **metrics.to_dict(),
        }
        rows.append(row)
        print(json.dumps(row, indent=2))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    main()
