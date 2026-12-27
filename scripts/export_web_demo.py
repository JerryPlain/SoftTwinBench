"""Export what the interactive web demo (docs/index.html) needs.

The page replays the benchmark as recorded on the SoMo plant, and runs every controller live on a
path the visitor draws.

``twins.json``: the live part, ``scripts/benchmark.py --plant twin`` in the browser. The oracle twin
is the plant, and the controllers drive it with their weights tuned for that plant (``tuned.twin``
in ``configs/benchmark.yaml``), each model-based controller with the predictor twin of the
visitor's choice. Every finger axis is an independent chain with a diagonal cost and noise model,
so the tracking problem and the Kalman observer of :mod:`softtwinbench.control.tracking` split
into one small problem per axis; this script builds them with that module and writes the
matrices, so the browser only runs the online part (the box-constrained QP, the MPPI samples, the
observer and the plant). Each finger also carries its static deflection shape, which draws the
whole finger from a recorded tip.

``bench.json`` + ``bench_<gripper>.bin.gz`` (with ``--benchmark``): the reference and every
controller's tips from ``scripts/benchmark.py --plant somo`` (int16, 4 um), and its scores.

``policies.json`` + ``policies/<gripper>_<algo>_s<seed>.bin.gz`` (with ``--policies``): the actors
of the trained PPO / SAC policies, one per finger as the benchmark assigns them, in half precision,
with their observation normalisers (needs ``stable-baselines3``).

    python scripts/export_web_demo.py                                   # twins.json only
    python scripts/export_web_demo.py --benchmark results/benchmark --policies runs/rl
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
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
TASKS = ("step", "ellipse_slow", "ellipse_fast", "lissajous")
TIP_UNIT = 4e-6                      # m per int16 count in the benchmark replays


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


def static_shape(finger, axis: str, dt: float) -> list:
    """Node deflections under a constant torque, per unit tip deflection (the finger's static shape)."""
    A, B, _ = axis_model(finger, axis, dt)
    x = np.linalg.solve(np.eye(len(A)) - A, B).ravel()[:finger.n]
    return r(x / x[-1], 5)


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


class Pack:
    """Arrays appended to one buffer, 4-byte aligned; ``put`` returns the byte offset."""

    def __init__(self) -> None:
        self.chunks, self.at = [], 0

    def put(self, a, dtype) -> int:
        b = np.ascontiguousarray(a, dtype).tobytes()
        self.chunks.append(b + bytes(-len(b) % 4))
        start, self.at = self.at, self.at + len(self.chunks[-1])
        return start

    def write(self, path: Path) -> None:
        path.write_bytes(gzip.compress(b"".join(self.chunks), 9, mtime=0))


def export_benchmark(bench_dir: Path, out_dir: Path) -> None:
    """The SoMo benchmark: reference and tips of every controller, and the scores."""
    index = {"dt": None, "tip_unit": TIP_UNIT, "tasks": list(TASKS), "grippers": {}}
    for g in GRIPPERS:
        metrics = json.loads((bench_dir / f"somo_{g}_metrics.json").read_text())
        index["dt"] = metrics["dt"]
        chunks, at, entry = [], 0, {"file": f"bench_{g}.bin.gz", "tasks": {}, "scores": {}}
        for t in TASKS:
            z = np.load(bench_dir / f"somo_{g}_{t}.npz")
            ref = z["ref"]
            if not np.allclose(ref, ref[:, :1]):
                raise ValueError(f"{g}/{t}: the fingers track different references")
            names = sorted(k[:-4] for k in z.files if k.endswith("/tip"))
            task = {"steps": len(ref), "ref": at, "tips": {}}
            q = np.round(ref[:, 0] / TIP_UNIT).astype("<i2")
            chunks.append(q.tobytes())
            at += q.nbytes
            for n in names:
                tip = z[f"{n}/tip"]
                if np.abs(tip).max() / TIP_UNIT > 32767:
                    raise ValueError(f"{g}/{t}/{n}: tip beyond the int16 range")
                q = np.round(tip / TIP_UNIT).astype("<i2")
                task["tips"][n] = at
                chunks.append(q.tobytes())
                at += q.nbytes
            entry["tasks"][t] = task
        for n in names:
            entry["scores"][n] = {t: {k: round(metrics["metrics"][t][n][k], 4) for k in ("rmse_mm", "sse_mm", "compute_ms")}
                                  for t in TASKS}
        (out_dir / entry["file"]).write_bytes(gzip.compress(b"".join(chunks), 9, mtime=0))
        index["grippers"][g] = entry
        print(f"bench {g}: {len(names)} controllers x {len(TASKS)} tasks, {at / 1e6:.2f} MB raw")
    (out_dir / "bench.json").write_text(json.dumps(index, separators=(",", ":")))


def export_policies(policy_root: Path, twin_dir: Path, cfg: dict, out_dir: Path) -> None:
    """Actors of the trained policies, as the benchmark assigns them to the fingers."""
    from stable_baselines3 import PPO, SAC

    from softtwinbench.control.rl import policy_dirs_for

    (out_dir / "policies").mkdir(parents=True, exist_ok=True)
    rl, index, worst = cfg["rl"], {}, 0.0
    for g in GRIPPERS:
        twin_name = rl["twins"][0]
        twin = load_twin(twin_dir, g, twin_name)
        for algo in ("PPO", "SAC"):
            for seed in rl["seeds"]:
                dirs = policy_dirs_for(twin, policy_root, g, twin_name, algo, seed)
                if not all((d / "model.zip").exists() for d in dirs):
                    print(f"policies {g}/{algo}/s{seed}: not trained, skipped")
                    continue
                pack, fingers = Pack(), []
                put = pack.put
                for d in dirs:
                    meta = json.loads((d / "policy.json").read_text())
                    model = (PPO if algo == "PPO" else SAC).load(d / "model.zip", device="cpu")
                    sd = {k: v.detach().cpu().numpy() for k, v in model.policy.state_dict().items()}
                    names = (["mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net"] if algo == "PPO"
                             else ["actor.latent_pi.0", "actor.latent_pi.2", "actor.mu"])
                    with open(d / "normalize.pkl", "rb") as fh:
                        vn = pickle.load(fh)
                    layers = [(sd[f"{n}.weight"], sd[f"{n}.bias"]) for n in names]
                    # the half-precision actor against the model, on observations around its statistics
                    rng = np.random.default_rng(seed)
                    mean, var = vn.obs_rms.mean, vn.obs_rms.var
                    obs = mean + np.sqrt(var) * rng.standard_normal((256, len(mean)))
                    norm = np.clip((obs - mean) / np.sqrt(var + vn.epsilon), -vn.clip_obs, vn.clip_obs).astype(np.float32)
                    ref, _ = model.predict(norm, deterministic=True)
                    h = norm.astype(np.float64)
                    for i, (W, b) in enumerate(layers):
                        h = h @ W.astype(np.float16).astype(np.float64).T + b
                        if i < 2:
                            h = np.tanh(h) if algo == "PPO" else np.maximum(h, 0.0)
                    a = np.clip(h, -1, 1) if algo == "PPO" else np.tanh(h)
                    worst = max(worst, float(np.abs(a - np.clip(ref, -1, 1)).max()))
                    fingers.append({
                        "dir": d.name, "twin": meta["twin"], "u_scale": meta["u_scale"], "e_max": meta["e_max"],
                        "dt": meta["dt"], "integral_tau_s": meta["integral_tau_s"], "horizon": meta["horizon"],
                        "activation": "tanh" if algo == "PPO" else "relu", "output": "clip" if algo == "PPO" else "tanh",
                        "obs_mean": put(mean, "<f4"), "obs_var": put(var, "<f4"), "obs_size": len(mean),
                        "epsilon": float(vn.epsilon), "clip_obs": float(vn.clip_obs),
                        "layers": [{"shape": list(W.shape), "w": put(W, "<f2"), "b": put(b, "<f4")} for W, b in layers],
                    })
                key = f"{g}/{algo}/s{seed}"
                file = f"policies/{g}_{algo}_s{seed}.bin.gz"
                pack.write(out_dir / file)
                index[key] = {"file": file, "fingers": fingers}
                print(f"policies {key}: {[f['dir'] for f in fingers]}")
    (out_dir / "policies.json").write_text(json.dumps(index, separators=(",", ":")))
    print(f"policies: largest action difference of the half-precision actors {worst:.1e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "benchmark.yaml")
    ap.add_argument("--twins", type=Path, default=ROOT / "twins")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "demo" / "data" / "twins.json")
    ap.add_argument("--benchmark", type=Path, help="scripts/benchmark.py --plant somo output (npz + metrics)")
    ap.add_argument("--policies", type=Path, help="root of the trained policies (rl.root in the config)")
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
                 "shape": {ax: static_shape(f, ax, dt) for ax in ("major", "minor")},
                 "plant": {ax: {"A": r(m[0]), "B": r(m[1])} for ax, m in
                           (("major", axis_model(f, "major", dt)), ("minor", axis_model(f, "minor", dt)))}}
                for f in plant.fingers
            ],
            "pid": {"kp": r(tuned["pid"]["kp"]), "ki": r(tuned["pid"]["ki"]), "kd": r(tuned["pid"]["kd"]),
                    "d_filter": float(cfg["pid"]["d_filter"])},
            "pid_schedule": {"knots": r(1e-3 * np.asarray(tuned["pid_schedule"]["knots_mm"], float)),
                             "kp": r(tuned["pid_schedule"]["kp"]), "ki": r(tuned["pid_schedule"]["ki"]),
                             "kd": r(tuned["pid_schedule"]["kd"])},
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
    if args.benchmark:
        export_benchmark(args.benchmark, args.out.parent)
    if args.policies:
        export_policies(args.policies, args.twins, cfg, args.out.parent)


if __name__ == "__main__":
    main()
