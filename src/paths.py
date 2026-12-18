"""Centralized, portable path configuration for the DEHGAT codebase.

All paths default to locations relative to the repository root and can be
overridden via environment variables without modifying any script:

- ``DEHGAT_DATA_DIR``: root directory containing raw/processed datasets
  (default: ``<repo_root>/data``)
- ``DEHGAT_OUTPUT_DIR``: directory for saved metrics, predictions, and figures
  (default: ``<repo_root>/outputs``)
- ``DEHGAT_CACHE_DIR``: directory for precomputed IEEE-CIS candidate caches
  (default: ``<DEHGAT_OUTPUT_DIR>/cache``)
- ``DEHGAT_CKPT_DIR``: directory for trained model checkpoints
  (default: ``<repo_root>/checkpoints``)

Every file that a script reads from these directories is written by another script
in this repository; see the "Paper tables" section of README.md.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
SRC_DIR: Path = REPO_ROOT / "src"
STATIC_DEHGAT_DIR: Path = SRC_DIR / "static_dehgat"
SCRIPTS_DIR: Path = REPO_ROOT / "scripts"
CONFIG_DIR: Path = REPO_ROOT / "configs"

DATA_DIR: Path = Path(os.environ.get("DEHGAT_DATA_DIR", str(REPO_ROOT / "data"))).expanduser().resolve()
IEEE_RAW_DIR: Path = DATA_DIR / "ieee_cis"
IEEE_PROCESSED_DIR: Path = DATA_DIR / "ieee_cis_processed"
IEEE_STATS_CACHE_DIR: Path = IEEE_PROCESSED_DIR / "stats"
AMAZON_MAT: Path = DATA_DIR / "amazon" / "Amazon.mat"
YELPCHI_MAT: Path = DATA_DIR / "yelpchi" / "YelpChi.mat"

OUTPUT_DIR: Path = Path(os.environ.get("DEHGAT_OUTPUT_DIR", str(REPO_ROOT / "outputs"))).expanduser().resolve()
CACHE_DIR: Path = Path(os.environ.get("DEHGAT_CACHE_DIR", str(OUTPUT_DIR / "cache"))).expanduser().resolve()
FIGURES_DIR: Path = OUTPUT_DIR / "figures"

CKPT_DIR: Path = Path(os.environ.get("DEHGAT_CKPT_DIR", str(REPO_ROOT / "checkpoints"))).expanduser().resolve()
# Main IEEE-CIS graph branch (b=12, +-10 sigma input clipping); written by train_v42.py --out checkpoints/ieee_cis
IEEE_CKPT_DIR: Path = CKPT_DIR / "ieee_cis"
# Input-clipping check (Section 4.7): same model trained without clipping, with b=12 and with b=50
IEEE_CKPT_B12_NOCLIP_DIR: Path = CKPT_DIR / "ieee_cis_b12_noclip"
IEEE_CKPT_B50_NOCLIP_DIR: Path = CKPT_DIR / "ieee_cis_b50_noclip"
AMAZON_CKPT_DIR: Path = CKPT_DIR / "amazon"
YELPCHI_CKPT_DIR: Path = CKPT_DIR / "yelpchi"

# Full-validation / full-test scores of the 100%-label IEEE-CIS graph branch,
# written by scripts/export_ieee_dehgat_scores.py and read by the fusion/evaluation scripts.
IEEE_SCORE_DIR: Path = OUTPUT_DIR / "ieee_dehgat_scores"
IEEE_SCORE_TAGS: dict[str, Path] = {
    "b12c10": IEEE_CKPT_DIR,
    "b12_noclip": IEEE_CKPT_B12_NOCLIP_DIR,
    "b50_noclip": IEEE_CKPT_B50_NOCLIP_DIR,
}


def ieee_score_file(tag: str, name: str) -> Path:
    """Path of an exported IEEE-CIS score array, e.g. ieee_score_file("b12c10", "test_scores")."""
    return IEEE_SCORE_DIR / tag / f"ieee_dehgat_{name}.npy"


def pick_device(requested: str | None = None):
    """CUDA if available, then Apple MPS, then CPU; an explicit request always wins."""
    import torch

    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def setup_sys_path() -> None:
    """Ensure local source and script packages are importable from any cwd."""
    for p in (SRC_DIR, STATIC_DEHGAT_DIR, SCRIPTS_DIR):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def ensure_output_dirs() -> None:
    """Create standard output directories if they do not exist."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
