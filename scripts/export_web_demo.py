"""Export what the interactive web demo (docs/index.html) needs to run the controllers live.

The demo is ``scripts/benchmark.py --plant twin`` in the browser: the oracle twin is the plant,
and PID, MPC, offset-free MPC and MPPI drive it with their weights tuned for that plant
(``tuned.twin`` in ``configs/benchmark.yaml``), each model-based controller with the predictor
twin of the visitor's choice. Every finger axis is an independent chain with a diagonal cost and
noise model, so the tracking problem and the Kalman observer of
:mod:`softtwinbench.control.tracking` split into one small problem per axis; this script builds
them with that module and writes the matrices, so the browser only runs the online part (the
box-constrained QP, the MPPI samples, the observer and the plant).

    python scripts/export_web_demo.py            # -> docs/demo/data/twins.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from softtwinbench.control.base import U_MAX  # noqa: E402
from softtwinbench.control.tracking import TipObserver, TrackingProblem  # noqa: E402
from softtwinbench.twin import load_gripper  # noqa: E402

GRIPPERS = ("homo", "hetero")
TWINS = ("oracle", "vision_classic", "vision_fm")


def load_config(path: Path) -> dict:
    # control.build.load_config, without importing the MPC solver (CasADi)
    return yaml.safe_load(Path(path).read_text())


def load_twin(twin_dir: Path, gripper: str, name: str):
    return load_gripper(Path(twin_dir) / gripper / f"gripper_{name}.json")


def r(a, nd: int = 7) -> list:
    """Round to ``nd`` significant digits for a compact JSON."""
    a = np.asarray(a, float)
    out = np.vectorize(lambda v: float(f"{v:.{nd}g}"))(a) if a.size else a
    return out.ravel().tolist()


def axis_model(finger, axis: str, dt: float):
    """Discrete ``(A, B, C)`` of one bending axis, state ``[y; y']``, output the tip."""
    chain = finger.major if axis == "major" else finger.minor
    A, B = chain.discretize(dt)
    C = np.zeros((1, 2 * finger.n))
    C[0, finger.n - 1] = 1.0
    return A, B[:, None], C


def export_axis(finger, axis: str, cfg: dict, tuned: dict, dt: float) -> dict:
    A, B, C = axis_model(finger, axis, dt)
    k = 0 if axis == "major" else 1
    mpc = {**cfg["mpc"], **tuned.get("mpc", {})}
    e_max = 1e-3 * float(mpc["e_max_mm"][k])
    prob = TrackingProblem(A, B, C, mpc["horizon"], e_max, mpc["lam"], mpc["rate"])
    nominal = TipObserver(A, B, C, False, mpc["q_x"], mpc["q_d"], mpc["r_z"])
    offset_free = TipObserver(A, B, C, True, mpc["q_x"], mpc["q_d"], mpc["r_z"])
    lip = 2.0 * float(np.linalg.eigvalsh(prob.H).max())
    return {
        "A": r(A), "B": r(B), "H": r(prob.H), "Fx": r(prob.Fx), "Fr": r(prob.Fr), "Fu": r(prob.Fu),
        "lip": lip,
        "Lx": {"nominal": r(nominal.Lx), "offset_free": r(offset_free.Lx)},
        "Ld": {"nominal": 0.0, "offset_free": float(offset_free.Ld.ravel()[0])},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "benchmark.yaml")
    ap.add_argument("--twins", type=Path, default=ROOT / "twins")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "demo" / "data" / "twins.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dt = float(cfg["dt"])
    out = {"dt": dt, "u_max": U_MAX, "horizon": int(cfg["mpc"]["horizon"]),
           "plant_twin": cfg["plant_twin"], "grippers": {}}
    for g in GRIPPERS:
        tuned = cfg["tuned"]["twin"][g]
        mppi = {**cfg["mppi"], **tuned.get("mppi", {})}
        plant = load_twin(args.twins, g, cfg["plant_twin"])
        entry = {
            "fingers": [
                {"n": f.n, "position": r(f.geometry.position), "yaw_deg": float(f.geometry.yaw_deg),
                 "z": r(f.nominal_z),
                 "plant": {ax: {"A": r(m[0]), "B": r(m[1])} for ax, m in
                           (("major", axis_model(f, "major", dt)), ("minor", axis_model(f, "minor", dt)))}}
                for f in plant.fingers
            ],
            "pid": {"kp": r(tuned["pid"]["kp"]), "ki": r(tuned["pid"]["ki"]), "kd": r(tuned["pid"]["kd"]),
                    "d_filter": float(cfg["pid"]["d_filter"])},
            "mppi": {"samples": int(mppi["samples"]), "sigma": r(mppi["sigma"]),
                     "temperature": float(mppi["temperature"]), "beta": float(mppi["beta"])},
            "twins": {},
        }
        for name in TWINS:
            twin = load_twin(args.twins, g, name)
            entry["twins"][name] = [
                {ax: export_axis(f, ax, cfg, tuned, dt) for ax in ("major", "minor")} for f in twin.fingers
            ]
            print(f"{g}/{name}: {len(twin.fingers)} fingers, n = {[f.n for f in twin.fingers]}")
        out["grippers"][g] = entry
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, separators=(",", ":")))
    print(f"-> {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
