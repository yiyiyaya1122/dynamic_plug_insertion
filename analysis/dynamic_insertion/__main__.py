"""Recompute insertion metrics from a saved run directory."""

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.dynamic_insertion.metrics import compute_metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args(argv)
    config = json.loads((args.run / "config.json").read_text())
    metadata = json.loads((args.run / "metadata.json").read_text())
    arrays = np.load(args.run / "streams.npz")
    metrics = compute_metrics(arrays, config, metadata["outcome"], metadata["reason"])
    print(json.dumps(metrics, indent=2))
    arrays.close()


if __name__ == "__main__":
    main()
