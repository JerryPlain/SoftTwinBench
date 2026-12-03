"""Identify one finger twin from a (major-only, minor-only drive) recording pair.

Writes ``<out>/<gripper>/f<finger>_<supervision>.json`` if the twin PASSes the stiffness-ratio
gate; the structure factor F(n) comes from the identification config.

    python scripts/fit_twin.py --data-root data --major hetero_mt2_major --minor hetero_mt2_minor \
        --finger 0 --gripper hetero --supervision vision_classic --obs observations --out out/twins
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from softtwinbench.identify.pipeline import (
    SUPERVISIONS,
    identify_finger,
    load_config,
    load_observed,
    save_twin,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/identification.yaml"))
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--major", required=True, help="major-only drive recording")
    ap.add_argument("--minor", required=True, help="minor-only drive recording")
    ap.add_argument("--finger", type=int, required=True)
    ap.add_argument("--gripper", required=True, help="gripper name used in the twin name")
    ap.add_argument("--supervision", default="oracle", choices=SUPERVISIONS)
    ap.add_argument("--obs", type=Path, default=None, help="vision observation cache")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)

    major, minor = (load_observed(args.data_root, r, args.supervision, args.obs) for r in (args.major, args.minor))
    oracle = None
    if args.supervision != "oracle":
        oracle = tuple(load_observed(args.data_root, r, "oracle") for r in (args.major, args.minor))
    twin, record = identify_finger(major, minor, args.finger, gripper=args.gripper,
                                   supervision=args.supervision, cfg=cfg, oracle=oracle)
    print(json.dumps(record, indent=2))
    if record["trust"] is not None and not record["trust"]["trusted"]:
        print(f"warning: an axis is below the vision trust SNR {record['trust']['snr_min']}")
    if record["validation"]["gate"] == "PASS":
        print("wrote", save_twin(args.out / args.gripper / f"f{args.finger}_{args.supervision}.json", twin,
                                 args.overwrite))
    else:
        print("gate FAIL: no twin written")


if __name__ == "__main__":
    main()
