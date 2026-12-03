"""Identify every twin listed in the identification config and assemble the gripper twins.

For each gripper, supervision channel and finger the axis-dedicated fit runs on the
configured recording pair. Twins that PASS the stiffness-ratio gate are written to
``<out>/<gripper>/f<k>_<supervision>.json``; a gripper twin ``<out>/<gripper>/gripper_<supervision>.json``
is assembled when all its fingers pass. ``<out>/summary.json`` records every fit, failed
ones included, with the vision trust check.

Missing vision observations are built first: colour markers on the CPU, CoTracker
observations from cached tracks (``<obs>/fm/<recording>/tracks``, written on a GPU by
``scripts/track_markers_cotracker.py``).

    python scripts/fit_twins.py --data-root data --obs observations --out out/twins --reference twins
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from softtwinbench.identify.pipeline import (
    gripper_twin,
    identify_finger,
    load_config,
    load_observed,
    observation_dir,
    observe,
    save_twin,
)
from softtwinbench.twin import load_finger

COMPARED = ("alpha_major", "alpha_minor", "b_major", "b_minor", "gamma")


def _fit(job: tuple) -> tuple:
    gripper, sup, k, pair, args = job
    cfg = load_config(args.config)
    major, minor = (load_observed(args.data_root, pair[a], sup, args.obs) for a in ("major", "minor"))
    oracle = None
    if sup != "oracle":
        oracle = tuple(load_observed(args.data_root, pair[a], "oracle") for a in ("major", "minor"))
    twin, record = identify_finger(major, minor, k, gripper=gripper, supervision=sup, cfg=cfg, oracle=oracle)
    return gripper, sup, k, twin, record


def _relative_differences(twin, reference: Path) -> dict:
    ref = load_finger(reference)
    out = {p: abs(getattr(twin, p) / getattr(ref, p) - 1.0) for p in COMPARED}
    out["error_pct"] = twin.meta["validation"]["error_pct"] - ref.meta["validation"]["error_pct"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("configs/identification.yaml"))
    ap.add_argument("--data-root", type=Path, required=True, help="directory of the recordings")
    ap.add_argument("--obs", type=Path, required=True, help="vision observation cache")
    ap.add_argument("--out", type=Path, required=True, help="output directory for the twin files")
    ap.add_argument("--supervision", nargs="+", default=None, help="default: all in the config")
    ap.add_argument("--grippers", nargs="+", default=None, help="default: all in the config")
    ap.add_argument("--reference", type=Path, default=None,
                    help="twin directory to compare against (e.g. twins/)")
    ap.add_argument("--overwrite", action="store_true", help="replace existing twin files in --out")
    ap.add_argument("--jobs", type=int, default=6, help="parallel fits")
    ap.add_argument("--workers", type=int, default=0, help="processes per marker observation")
    args = ap.parse_args()
    cfg = load_config(args.config)
    sups = args.supervision or cfg["supervision"]
    grippers = args.grippers or list(cfg["grippers"])

    jobs = [(g, s, int(k), pair, args) for g in grippers for s in sups
            for k, pair in cfg["grippers"][g].items()]
    for rec, sup in sorted({(pair[a], s) for g, s, _, pair, _ in jobs if s != "oracle" for a in ("major", "minor")}):
        if not (observation_dir(args.obs, sup, rec) / "keypoints.npy").exists():
            print(f"observing {rec} ({sup}) ...", flush=True)
            observe(args.data_root, args.obs, rec, sup, cfg, args.workers)

    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(_fit, jobs))

    summary, passed = [], {}
    print(f"{'twin':28s} {'ratio':>7s} {'design':>7s} {'err %':>6s} gate  {'SNR maj/min':>12s}")
    for gripper, sup, k, twin, record in results:
        v, trust = record["validation"], record["trust"]
        snr = f"{trust['snr_major']:5.1f}/{trust['snr_minor']:<5.1f}" if trust else ""
        flag = "" if trust is None or trust["trusted"] else "  low SNR"
        print(f"{record['name']:28s} {v['stiffness_ratio']:7.3f} {v['stiffness_ratio_true']:7.3f} "
              f"{v['error_pct']:6.2f} {v['gate']}  {snr:>12s}{flag}")
        if v["gate"] == "PASS":
            save_twin(args.out / gripper / f"f{k}_{sup}.json", twin, args.overwrite)
            passed.setdefault((gripper, sup), []).append(twin)
        if args.reference is not None:
            ref = args.reference / gripper / f"f{k}_{sup}.json"
            if ref.exists():
                record["relative_difference_to_reference"] = _relative_differences(twin, ref)
        summary.append(record)

    for (gripper, sup), fingers in passed.items():
        if len(fingers) == len(cfg["grippers"][gripper]):
            save_twin(args.out / gripper / f"gripper_{sup}.json", gripper_twin(fingers, gripper, sup),
                      args.overwrite)
        else:
            print(f"{gripper} {sup}: not all fingers passed, no gripper twin")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    if args.reference is not None:
        print(f"\nrelative difference to {args.reference} (error_pct: absolute, percentage points)")
        print(f"{'twin':28s} " + " ".join(f"{p:>11s}" for p in (*COMPARED, "error_pct")))
        for rec in summary:
            d = rec.get("relative_difference_to_reference")
            if d:
                print(f"{rec['name']:28s} " + " ".join(f"{d[p]:11.2e}" for p in (*COMPARED, "error_pct")))


if __name__ == "__main__":
    main()
