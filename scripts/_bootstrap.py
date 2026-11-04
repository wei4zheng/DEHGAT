from __future__ import annotations

import sys
from pathlib import Path


def add_source_tree() -> Path:
    """Add the local source tree before importing the package."""
    root = Path(__file__).resolve().parents[1]
    source = root / "src"
    source_text = str(source)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
    return root
