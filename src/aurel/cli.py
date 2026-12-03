"""Command-line entry point."""

from __future__ import annotations

import argparse
import json

from aurel.config import get_settings


def _data_status() -> dict[str, object]:
    settings = get_settings()
    return {
        "mode": settings.data_mode,
        "max_threads": settings.max_threads,
        "data_dir": str(settings.data_dir),
        "kaggle_dir": str(settings.kaggle_dir),
        "kaggle_application_train_found": (
            settings.kaggle_dir / "application_train.csv"
        ).is_file(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="aurel", description="AUREL credit-risk platform")
    subparsers = parser.add_subparsers(dest="command", required=True)
    data_parser = subparsers.add_parser("data", help="Inspect or prepare data")
    data_parser.add_argument("action", choices=["status"])
    args = parser.parse_args()

    if args.command == "data" and args.action == "status":
        print(json.dumps(_data_status(), indent=2))


if __name__ == "__main__":
    main()
