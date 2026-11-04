#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from _bootstrap import add_source_tree

ROOT = add_source_tree()

from dehgat.config import load_config
from dehgat.data import prepare_ieee_cis


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare chronological IEEE-CIS features and proxy indexes")
    parser.add_argument("--config", default="configs/ieee_cis.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    metadata = prepare_ieee_cis(config, force=args.force)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
