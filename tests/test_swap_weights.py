"""Every twin with every other twin's weights: the weights given are the weights used, and nothing else changes."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("casadi")


@pytest.fixture(scope="module")
def swap():
    spec = importlib.util.spec_from_file_location("swap_weights", ROOT / "scripts" / "swap_weights.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def job(twin="vision_fm", **weights):
    return {"plant": "twin", "gripper": "homo", "twin": twin, "tasks": ["step"], "what": "sweep", "weights": weights}


def test_the_given_weights_are_used(swap):
    slow, fast, again = (swap.one(job(lam=1.0, q_d=q))[0] for q in (1e-4, 1.0, 1.0))
    assert fast["rmse_mm"] == again["rmse_mm"]
    assert fast["rmse_mm"] < slow["rmse_mm"]                 # a fast observer corrects the wrong gain of this twin sooner
    assert fast["weights"] == {"lam": 1.0, "q_d": 1.0} and fast["task"] == "step" and "tasks" not in fast


def test_only_the_twin_changes_between_two_twins(swap):
    a, b = (swap.one(job(twin, lam=1.0, q_d=1.0))[0] for twin in ("oracle", "vision_fm"))
    assert a["rmse_mm"] != b["rmse_mm"]
    assert {k: v for k, v in a.items() if k in ("weights", "plant", "gripper", "task")} == \
           {k: v for k, v in b.items() if k in ("weights", "plant", "gripper", "task")}
