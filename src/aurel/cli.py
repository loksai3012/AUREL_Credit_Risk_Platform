"""Command-line entry point."""

from __future__ import annotations

import argparse
import json

from aurel.config import get_settings
from aurel.data import data_status, generate_synthetic_data, prepare_kaggle_data
from aurel.model import train_model


def main() -> None:
    parser = argparse.ArgumentParser(prog="aurel", description="AUREL credit-risk platform")
    subparsers = parser.add_subparsers(dest="command", required=True)
    data_parser = subparsers.add_parser("data", help="Inspect or prepare data")
    data_parser.add_argument("action", choices=["status", "generate", "prepare"])
    data_parser.add_argument("--rows", type=int, default=2500)
    subparsers.add_parser("train", help="Train and evaluate the risk model")
    serve_parser = subparsers.add_parser("serve", help="Run the local API and dashboard")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.command == "data":
        settings = get_settings()
        if args.action == "status":
            result = data_status()
        elif args.action == "generate":
            result = generate_synthetic_data(
                settings.data_dir / "processed" / "demo_train.parquet",
                rows=args.rows,
                seed=settings.random_seed,
                threads=settings.max_threads,
            )
        else:
            result = prepare_kaggle_data()
        print(json.dumps(result, indent=2))
    elif args.command == "train":
        print(json.dumps(train_model(), indent=2))
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("aurel.api:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
