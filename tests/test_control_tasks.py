import numpy as np
import pytest

from softtwinbench.control.evaluate import Rollout
from softtwinbench.control.metrics import METRIC_NAMES, score
from softtwinbench.control.tasks import AMPLITUDE, TASK_NAMES, make_task, periodic_task, step_task


@pytest.mark.parametrize("name, duration", [("step", 8.0), ("ellipse_slow", 20.0), ("ellipse_fast", 10.0),
                                            ("lissajous", 20.0)])
def test_task_shapes_and_start(name, duration):
    task = make_task(name, dt=0.02, n_fingers=3)
    assert task.steps == round(duration / 0.02) and task.ref.shape == (task.steps + 1, 3, 2)
    assert np.allclose(task.ref[:, 0], task.ref[:, 2])                  # every finger, same target
    if name != "step":
        assert np.allclose(task.ref[0], 0.0)                            # starts at the rest tip
    assert np.all(np.abs(task.ref) <= 2 * AMPLITUDE + 1e-12)


def test_task_shapes_match_their_definition():
    t = make_task("ellipse_slow").t
    ell = make_task("ellipse_slow").ref[:, 0]
    assert np.allclose(ell[:, 0], 0.012 * np.sin(2 * np.pi * 0.1 * t))
    assert np.allclose(ell[:, 1], 0.004 * (np.cos(2 * np.pi * 0.1 * t) - 1.0))
    lis = make_task("lissajous").ref[:, 0]
    t = make_task("lissajous").t
    assert np.allclose(lis[:, 0], 0.012 * (np.cos(2 * np.pi * 0.15 * t) - 1.0))
    assert np.allclose(lis[:, 1], 0.004 * np.sin(2 * np.pi * 0.3 * t))
    assert np.allclose(make_task("step").ref, [0.012, 0.0])
    assert set(TASK_NAMES) == {"step", "ellipse_slow", "ellipse_fast", "lissajous"}


def test_window_holds_the_last_sample():
    task = periodic_task("p", (1.0, 1.0), (0.0, 0.0), 0.1, 0.02, 2)
    w = task.window(3, 4)
    assert w.shape == (5, 2, 2)
    assert np.allclose(w[:3], task.ref[3:6]) and np.allclose(w[3:], task.ref[-1])


def test_metrics_on_a_known_rollout():
    T, dt = 100, 0.02
    ref = np.zeros((T + 1, 2, 2))
    tip = np.zeros_like(ref)
    tip[1:, :, 0], tip[1:, :, 1] = 0.003, 0.004                         # |e| = 5 mm everywhere
    u = np.ones((T, 2, 2))
    u[1::2] = -1.0                                                      # rate 2 Nm per step
    r = Rollout(dt, ref, tip, u, np.full(T, 1e-3))
    s = score(r)
    assert set(s) == set(METRIC_NAMES)
    assert s["rmse_mm"] == pytest.approx(5.0) and s["sse_mm"] == pytest.approx(5.0)
    assert s["rmse_major_mm"] == pytest.approx(3.0) and s["rmse_minor_mm"] == pytest.approx(4.0)
    assert s["effort_nm"] == pytest.approx(1.0) and s["smoothness_nm_s"] == pytest.approx(2.0 / dt)
    assert s["compute_ms"] == pytest.approx(1.0) and s["compute_p95_ms"] == pytest.approx(1.0)


def test_error_is_scored_from_the_first_controlled_state():
    task = step_task((0.01, 0.0), duration=0.2, n_fingers=2)
    tip = np.zeros_like(task.ref)
    tip[0] = 1.0                                                        # x_0 cannot be influenced
    r = Rollout(task.dt, task.ref, tip, np.zeros((task.steps, 2, 2)), np.zeros(task.steps))
    assert r.error.shape == (task.steps, 2, 2)
    assert np.allclose(r.error, [-0.01, 0.0])
