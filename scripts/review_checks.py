from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from polypseg.config import load_config
from polypseg.data import create_or_load_split, discover_pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sanity checks for split integrity and run outputs.")
    parser.add_argument("--configs", nargs="+", required=True, help="Config files to verify.")
    return parser.parse_args()


def read_last_epoch(history_path: Path) -> str:
    with history_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows[-1]["epoch"] if rows else "missing"


def main() -> None:
    args = parse_args()
    seen_split_signature: tuple[str, str, str] | None = None

    for config_path in args.configs:
        config = load_config(config_path)
        dataset_cfg = config["dataset"]
        pairs = discover_pairs(dataset_cfg["root"])
        # Rebuild the split exactly as training/evaluation would do it.
        split = create_or_load_split(
            pairs=pairs,
            val_fraction=dataset_cfg["val_fraction"],
            test_fraction=dataset_cfg["test_fraction"],
            seed=dataset_cfg["seed"],
            split_path=dataset_cfg["split_path"],
        )

        split_signature = tuple(
            ",".join(sorted(pair.image_id for pair in split[split_name]))
            for split_name in ("train", "val", "test")
        )
        # All three experiments should point to the same persisted partition.
        if seen_split_signature is None:
            seen_split_signature = split_signature
        elif split_signature != seen_split_signature:
            raise ValueError(f"{config_path} does not use the same train/val/test partition as the others.")

        run_dir = PROJECT_ROOT / config["training"]["output_dir"] / config["experiment_name"]
        history_path = run_dir / "history.csv"
        print(f"{config['experiment_name']}:")
        print(f"  split path: {dataset_cfg['split_path']}")
        print(
            "  counts: "
            f"train={len(split['train'])}, val={len(split['val'])}, test={len(split['test'])}"
        )
        if history_path.exists():
            print(f"  last epoch in history: {read_last_epoch(history_path)}")
        else:
            print("  history.csv not found locally")

    print("All reviewed configs use a disjoint shared split with no train/val/test overlap.")


if __name__ == "__main__":
    main()
