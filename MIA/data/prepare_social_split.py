
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data.bundle import DatasetBundle, load_bundle
from data.io import read_social_edges_csv
from data.splits import split_social_edges
from utils.artifacts import get_data_dir, get_split_dir
from utils.config import load_config


def main() -> None:

    parser = argparse.ArgumentParser(description="Prepare the shared social-edge split.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--artifact_dir", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    data_dir = Path(get_data_dir(config, args.artifact_dir))
    bundle = load_bundle(
        str(data_dir / "prepared" / "dataset_bundle.json"),
        DatasetBundle,
    )
    split_bundle = split_social_edges(
        edges=read_social_edges_csv(bundle.social_edges_path),
        num_users=bundle.num_users,
        output_dir=get_split_dir(config, args.artifact_dir),
        rho=float(config["splits"]["rho"]),
        val_ratio=float(config["splits"]["val_ratio"]),
        seed=int(config["seed"]),
    )
    print(f"Prepared shared social split: {split_bundle.manifest_path}")


if __name__ == "__main__":
    main()
