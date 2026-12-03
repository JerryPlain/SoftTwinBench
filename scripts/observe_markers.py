"""Classic vision observation: colour-marker detection and triangulation (CPU).

Writes ``<obs>/classic/<recording>/keypoints.npy`` (world backbone, oracle layout) and
``qa.json`` (coverage, masked markers) for each recording.

    python scripts/observe_markers.py --data-root data --obs observations \
        --recordings homo_f0_mt2_major homo_f0_mt2_minor
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from softtwinbench.identify.pipeline import load_config, observe


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/identification.yaml"))
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--obs", type=Path, required=True, help="observation cache directory")
    ap.add_argument("--recordings", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=0, help="detection processes (0: min(16, cpus))")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for rec in args.recordings:
        t0 = time.time()
        qa = observe(args.data_root, args.obs, rec, "vision_classic", cfg, args.workers)
        print(f"{rec}: T={qa['T']} cameras={','.join(qa['cameras'])} coverage={qa['backbone_coverage']:.1%} "
              f"rest-anchored {qa['markers_rest_anchored']}/{qa['n_markers']} "
              f"masked {len(qa['markers_masked_body_hue'])} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
