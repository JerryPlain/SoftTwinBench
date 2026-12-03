"""Trust check of vision observations: per finger and axis SNR against the oracle keypoints.

Writes ``<obs>/<classic|fm>/<recording>/trust.json`` and prints the table; axes below the
configured ``snr_min`` are flagged. Only the driven axis of a single-axis drive carries signal.

    python scripts/check_observations.py --data-root data --obs observations \
        --recordings hetero_mt2_major hetero_mt2_minor --supervision vision_classic vision_fm
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from softtwinbench.identify.pipeline import load_config, load_observed, observation_dir
from softtwinbench.identify.trust import trust_report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/identification.yaml"))
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--obs", type=Path, required=True)
    ap.add_argument("--recordings", nargs="+", required=True)
    ap.add_argument("--supervision", nargs="+", default=["vision_classic", "vision_fm"],
                    choices=["vision_classic", "vision_fm"])
    args = ap.parse_args()
    snr_min = float(load_config(args.config)["snr_min"])

    print(f"{'recording':26s} {'channel':15s} finger {'axis':5s} {'noise mm':>9s} {'signal mm':>9s} {'SNR':>6s}")
    for rec in args.recordings:
        oracle = load_observed(args.data_root, rec, "oracle")
        for sup in args.supervision:
            report = trust_report(oracle, load_observed(args.data_root, rec, sup, args.obs), snr_min)
            (observation_dir(args.obs, sup, rec) / "trust.json").write_text(json.dumps(report, indent=2) + "\n")
            for f in report["fingers"]:
                for ax in ("major", "minor"):
                    r = f[ax]
                    flag = "" if r["trusted"] else "  below trust SNR"
                    print(f"{rec:26s} {sup:15s} {f['finger']:6d} {ax:5s} {r['noise'] * 1e3:9.2f} "
                          f"{r['signal'] * 1e3:9.2f} {r['snr']:6.2f}{flag}")


if __name__ == "__main__":
    main()
