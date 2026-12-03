"""Benchmark configuration: plants, twins and controllers by name (``configs/benchmark.yaml``).

Controllers are listed under ``controllers`` by label with a ``kind`` (``pid``, ``mpc``,
``mppi``, ``rl``). Twin-based kinds are instantiated once per predictor in ``twins`` and labelled
``<label>/<twin>``; ``rl`` policies once per training twin and seed in the ``rl`` block, labelled
``<label>/<twin>/s<seed>`` (skipped with a note when the policy has not been trained). Plant-specific hyperparameters live under ``tuned.<plant>.<gripper>`` (written
by the tuning scripts) and override the shared blocks ``pid``, ``mpc`` and ``mppi``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from softtwinbench.twin import GripperTwin, load_gripper

from .base import Controller, Plant, TwinPlant
from .mpc import MPC
from .mppi import MPPI
from .pid import PID, ScheduledPID

TWIN_BASED = ("mpc", "mppi")


def merge(base: dict, extra: dict) -> dict:
    """Recursive dictionary merge; ``extra`` wins."""
    out = dict(base)
    for k, v in extra.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(*paths) -> dict:
    cfg: dict = {}
    for p in paths:
        cfg = merge(cfg, yaml.safe_load(Path(p).read_text()) or {})
    return cfg


def load_twin(twin_dir, gripper: str, name: str) -> GripperTwin:
    return load_gripper(Path(twin_dir) / gripper / f"gripper_{name}.json")


def make_plant(kind: str, gripper: str, cfg: dict, twin_dir) -> Plant:
    """``twin``: the ``plant_twin`` twin as its own plant; ``somo``: the simulated gripper."""
    if kind == "twin":
        return TwinPlant(load_twin(twin_dir, gripper, cfg["plant_twin"]), cfg["dt"])
    if kind == "somo":
        from softtwinbench.sim.plant import GripperPlant
        return GripperPlant(gripper, dt=cfg["dt"], **cfg.get("plant", {}))
    raise ValueError(f"unknown plant {kind!r} (twin or somo)")


def make_controller(label: str, cfg: dict, plant: str, gripper: str, twin: GripperTwin | None = None
                    ) -> Controller:
    spec = dict(cfg["controllers"][label])
    kind = spec.pop("kind")
    tuned = cfg.get("tuned", {}).get(plant, {}).get(gripper, {})
    if kind == "pid":
        key = "pid_schedule" if "schedule" in spec else "pid"
        if key not in tuned:
            raise KeyError(f"no tuned '{key}' for plant '{plant}', gripper '{gripper}': run "
                           "scripts/tune_pid.py and pass its output with --config")
        g, d_filter = tuned[key], cfg["pid"]["d_filter"]
        if key == "pid":
            return PID(g["kp"], g["ki"], g["kd"], d_filter)
        return ScheduledPID(1e-3 * np.asarray(g["knots_mm"], float), g["kp"], g["ki"], g["kd"],
                            spec["schedule"], d_filter)
    if kind not in TWIN_BASED:
        raise ValueError(f"unknown controller kind {kind!r}")
    if twin is None:
        raise ValueError(f"{label}: a twin-based controller needs a twin")
    per_twin = tuned.get("twins", {}).get(twin.meta.get("supervision"), {})   # tune_mpc.py --twin
    opts = merge(merge(cfg["mpc"], tuned.get("mpc", {})), per_twin.get("mpc", {}))
    opts = {"e_max": 1e-3 * np.asarray(opts.pop("e_max_mm"), float), **opts, **spec}
    if kind == "mpc":
        return MPC(twin, **opts)
    return MPPI(twin, **opts, **merge(merge(cfg["mppi"], tuned.get("mppi", {})), per_twin.get("mppi", {})))


def make_controllers(cfg: dict, plant: str, gripper: str, twin_dir, labels=None,
                     policy_root=None) -> dict[str, Controller]:
    """Every configured controller (or ``labels``), twin-based ones once per predictor twin."""
    out = {}
    for label in labels or cfg["controllers"]:
        if cfg["controllers"][label]["kind"] == "rl":
            out.update(_rl_controllers(label, cfg, gripper, twin_dir, policy_root))
        elif cfg["controllers"][label]["kind"] in TWIN_BASED:
            for name in cfg["twins"]:
                out[f"{label}/{name}"] = make_controller(label, cfg, plant, gripper,
                                                         load_twin(twin_dir, gripper, name))
        else:
            out[label] = make_controller(label, cfg, plant, gripper)
    return out


def _rl_controllers(label: str, cfg: dict, gripper: str, twin_dir, policy_root) -> dict[str, Controller]:
    from .rl import PolicyController, policy_dirs_for

    rl, algo, out = cfg["rl"], cfg["controllers"][label]["algo"], {}
    root = Path(policy_root if policy_root is not None else rl["root"])
    for twin in rl["twins"]:
        for seed in rl["seeds"]:
            dirs = policy_dirs_for(load_twin(twin_dir, gripper, twin), root, gripper, twin, algo, seed)
            if all((d / "model.zip").exists() for d in dirs):
                out[f"{label}/{twin}/s{seed}"] = PolicyController(dirs)
            else:
                print(f"note: {label}/{twin}/s{seed} skipped, no trained policy under {dirs[0].parent}")
    return out
