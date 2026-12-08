"""CLI validator for the Generation-3 production freeze."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: F401 - must precede numpy/pandas imports on this host

from src.rl.four_cell_v2_freeze import DEFAULT_FREEZE, validate_freeze


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", default=str(DEFAULT_FREEZE))
    args = parser.parse_args()
    result = validate_freeze(args.freeze, build_runtime_panel=True)
    public = {k: v for k, v in result.items() if k not in ("config", "panel")}
    print(json.dumps(public, indent=2, default=str))
    print("PRODUCTION FREEZE VALID")


if __name__ == "__main__":
    main()
