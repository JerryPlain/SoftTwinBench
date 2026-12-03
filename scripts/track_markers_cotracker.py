"""Foundation-model vision observation: CoTracker3 marker tracking and triangulation.

Per recording: frame-0 colour-marker seeds per camera (CPU) -> whole-clip CoTracker3
tracking (GPU) -> triangulation and backbone recovery (CPU). Tracks are cached in
``<obs>/fm/<recording>/tracks/``, the backbone in ``<obs>/fm/<recording>/keypoints.npy``.

Needs PyTorch and the co-tracker package (``pip install git+https://github.com/facebookresearch/co-tracker``)
plus its ``scaled_offline.pth`` checkpoint (``--checkpoint``; otherwise fetched with torch.hub).
Close-up 1280 x 960 clips need ``--fmaps-chunk 64 --amp fp16`` to fit a 48 GB GPU. With
``--skip-tracking`` only the CPU triangulation runs, on tracks already in the cache.

    python scripts/track_markers_cotracker.py --data-root data --obs observations \
        --recordings hetero_mt1_closeup_major --fmaps-chunk 64 --amp fp16
"""
from __future__ import annotations

import argparse
from pathlib import Path

from softtwinbench.identify.cotracker import load_tracker, seed_markers, track_markers
from softtwinbench.identify.pipeline import load_config, observation_dir, observe


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/identification.yaml"))
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--obs", type=Path, required=True, help="observation cache directory")
    ap.add_argument("--recordings", nargs="+", required=True)
    ap.add_argument("--checkpoint", default=None, help="CoTracker3 scaled_offline.pth")
    ap.add_argument("--fmaps-chunk", type=int, default=0, help="feature-extractor batch (0: CoTracker default)")
    ap.add_argument("--amp", default="off", choices=["off", "fp16", "bf16"])
    ap.add_argument("--skip-tracking", action="store_true", help="triangulate cached tracks only")
    args = ap.parse_args()
    cfg = load_config(args.config)

    model = None if args.skip_tracking else load_tracker(args.checkpoint, args.fmaps_chunk)
    for rec in args.recordings:
        tracks = observation_dir(args.obs, "vision_fm", rec) / "tracks"
        if model is not None:
            seed_markers(args.data_root / rec, cfg["vision"]["cameras"], tracks, cfg["vision"]["exclude_cameras"])
            track_markers(args.data_root / rec, tracks, model, args.amp)
        qa = observe(args.data_root, args.obs, rec, "vision_fm", cfg)
        print(f"{rec}: T={qa['T']} cameras={','.join(qa['cameras'])} coverage={qa['backbone_coverage']:.1%} "
              f"rest-anchored {qa['markers_rest_anchored']}/{qa['n_markers']}", flush=True)


if __name__ == "__main__":
    main()
