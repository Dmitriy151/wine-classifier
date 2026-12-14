"""CLI for reproducible offline training."""

import argparse
import json
import os
from pathlib import Path

from .training import train


def main():
    parser = argparse.ArgumentParser(description="Train Wine Classifier offline")
    parser.add_argument("command", choices=["train"])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(os.environ.get("WINE_ARTIFACT_DIR", "artifacts")),
    )
    args = parser.parse_args()
    print(json.dumps(train(args.output), ensure_ascii=False, indent=2))
