#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def report_mat(path: Path, relation_names: list[str]) -> dict:
    mat = loadmat(path)
    labels = np.asarray(mat["label"]).reshape(-1)
    features = mat["features"]
    report = {
        "file": str(path),
        "nodes": int(len(labels)),
        "positive": int((labels == 1).sum()),
        "negative": int((labels == 0).sum()),
        "feature_dim": int(features.shape[1]),
        "relations": {},
    }
    for name in relation_names:
        matrix = mat[name]
        report["relations"][name] = {
            "directed_nonzero_entries": int(matrix.nnz),
            "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Print graph dataset statistics")
    parser.add_argument("--dataset", choices=["yelpchi", "amazon"], required=True)
    parser.add_argument("--path", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    relations = {
        "yelpchi": ["net_rur", "net_rsr", "net_rtr"],
        "amazon": ["net_upu", "net_usu", "net_uvu"],
    }[args.dataset]
    report = report_mat(Path(args.path), relations)
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
