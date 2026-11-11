"""Download SQuAD v1.1 and QuALITY v1.0.1 into data/raw/.

    python scripts/download_data.py            # train + dev of both datasets
    python scripts/download_data.py --data-dir /blue/<group>/<user>/hapc/data
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hapc.data import download_all  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    args = ap.parse_args()
    for name, path in download_all(args.data_dir).items():
        print(f"{name:14s} {path}  ({path.stat().st_size / 1e6:.1f} MB)")
