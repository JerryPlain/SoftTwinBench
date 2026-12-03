import numpy as np
import pytest
import yaml

from softtwinbench.control.base import TwinPlant, tips
from softtwinbench.control.build import load_config, make_controllers
from softtwinbench.control.evaluate import run
from softtwinbench.control.metrics import score
from softtwinbench.control.mpc import MPC
from softtwinbench.control.mppi import MPPI
from softtwinbench.control.pid import PID, ScheduledPID
from softtwinbench.control.tasks import step_task
from softtwinbench.control.tracking import TrackingProblem
from softtwinbench.control.tuning import coordinate_descent, dc_gain
from softtwinbench.twin import FingerTwin, GripperTwin, save

TARGET = (0.010, 0.003)
GAINS = dict(kp=[[-9.5, 74.8], [-0.69, 27.5]], ki=[[-19.5, 73.4], [-13.0, 48.9]],
             kd=[[-0.0027, 0.01], [-0.014, 0.0067]])


def gripper(b_scale: float = 1.0) -> GripperTwin:
    """Two small fingers of different length (4 and 6 nodes)."""
    return GripperTwin([FingerTwin(m=0.003, gamma=0.005, alpha_major=1700.0, b_major=-8.0 * b_scale,
                                   alpha_minor=12000.0, b_minor=15.0 * b_scale, n=n) for n in (4, 6)])


def final_error(controller, plant=None, duration=6.0) -> float:
    plant = plant or TwinPlant(gripper())
    r = run(plant, controller, step_task(TARGET, duration, plant.dt, len(plant.fingers)))
    return float(np.abs(r.error[-1]).max())


def test_twin_plant_tips_follow_the_twin():
    G = gripper()
    plant = TwinPlant(G)
    x = plant.reset()
    for _ in range(400):
        x = plant.step(np.ones((2, 2)))
    assert np.allclose(tips(x, plant.fingers), [f.dc_gain() for f in G.fingers], rtol=1e-3)
    assert np.allclose(dc_gain(plant, 0), [f.dc_gain()[0] for f in G.fingers], rtol=1e-3)


def test_pid_tracks_a_step():
    assert final_error(PID(**GAINS), duration=15.0) < 2e-4


def test_pid_respects_the_torque_bound_and_freezes_the_integral():
    pid = PID(kp=-1e4, ki=-1e4, kd=0.0)
    plant = TwinPlant(gripper())
    pid.reset(plant, None)
    u = pid.act(plant.reset(), np.full((1, 2, 2), 1.0))
    assert np.all(np.abs(u) == 6.0) and not pid._integral.any()


def test_scheduled_pid_interpolates_between_knots():
    knots = [[0.004, 0.002], [0.012, 0.004]]
    kp = [[1.0, 10.0], [3.0, 30.0]]
    plant = TwinPlant(gripper())
    for schedule, mid in (("linear", [2.25, 25.0]), ("constant", [3.0, 30.0])):
        pid = ScheduledPID(knots, kp, kp, kp, schedule=schedule)
        pid.reset(plant, None)
        r = np.array([[0.009, -0.0035], [0.0, 1.0]])                    # finger 1: below / above the knots
        g = pid.gains(r)[0]
        assert np.allclose(g[0], mid) and np.allclose(g[1], [1.0, 30.0])


def test_scheduled_pid_with_equal_knot_gains_is_the_pid():
    knots = [[0.004, 0.002], [0.012, 0.004], [0.024, 0.008]]
    per_knot = {k: [v] * 3 for k, v in GAINS.items()}
    for schedule in ("linear", "constant"):
        assert final_error(ScheduledPID(knots, **per_knot, schedule=schedule)) == pytest.approx(
            final_error(PID(**GAINS)), abs=1e-15)


def test_condensed_cost_matches_a_rollout():
    G = gripper()
    A, B = G.discretize(0.02)
    C = G.C_tip
    N, rng = 5, np.random.default_rng(0)
    pb = TrackingProblem(A, B, C, N, e_max=0.01, lam=0.5, rate=0.2)
    x0, u_prev = 1e-3 * rng.standard_normal(len(A)), rng.standard_normal(4)
    r = 1e-2 * rng.standard_normal((N + 1, 4))

    def rollout_cost(U):
        J, x, last = 0.0, x0, u_prev
        for j in range(N):
            J += np.sum(pb.q * (C @ x - r[j]) ** 2) if j else 0.0
            J += pb.r * np.sum((U[j] - pb.Ku @ r[j]) ** 2) + pb.s * np.sum((U[j] - last) ** 2)
            x, last = A @ x + B @ U[j], U[j]
        return J + (x - pb.Kx @ r[N]) @ pb.P @ (x - pb.Kx @ r[N])

    U = rng.standard_normal((N, 4))
    quadratic = U.ravel() @ pb.H @ U.ravel() + pb.linear_term(x0, r, u_prev) @ U.ravel()
    assert quadratic == pytest.approx(rollout_cost(U) - rollout_cost(np.zeros((N, 4))), rel=1e-9)


@pytest.mark.parametrize("observer", ["nominal", "offset_free"])
def test_mpc_tracks_a_step_on_its_own_twin(observer):
    assert final_error(MPC(gripper(), horizon=10, e_max=(0.01, 0.003), observer=observer)) < 1e-7


def test_offset_free_mpc_removes_the_model_mismatch_offset():
    plant = TwinPlant(gripper(b_scale=0.7))                            # plant 30 % weaker than the twin
    nominal = final_error(MPC(gripper(), horizon=10, e_max=(0.01, 0.003), observer="nominal"), plant)
    offset_free = final_error(MPC(gripper(), horizon=10, e_max=(0.01, 0.003), observer="offset_free"), plant)
    assert nominal > 1e-3 and offset_free < 1e-6


def test_mppi_approaches_a_step():
    err = final_error(MPPI(gripper(), horizon=10, e_max=(0.01, 0.003), samples=128, sigma=(0.1, 0.1),
                           temperature=0.05))
    assert err < 0.2 * TARGET[0]


def test_coordinate_descent_minimises_a_batch():
    centre = np.array([[1.0, -2.0], [3.0, 0.5]])
    x, J = coordinate_descent(lambda x: np.sum((x - centre) ** 2, axis=1), np.zeros((2, 2)),
                              np.ones((2, 2)), 1e-6, max_iter=200)
    assert np.allclose(x, centre, atol=1e-3) and np.all(J < 1e-5)


def test_benchmark_config_builds_every_controller(tmp_path):
    for name, scale in (("oracle", 1.0), ("fm", 0.8)):
        g = gripper(scale)
        g.meta = {"supervision": name}
        save(tmp_path / "g" / f"gripper_{name}.json", g)
    config = {
        "dt": 0.02, "twins": ["oracle", "fm"], "plant_twin": "oracle",
        "controllers": {"PID": {"kind": "pid"}, "PID-fuzzy": {"kind": "pid", "schedule": "linear"},
                        "MPC-OF": {"kind": "mpc", "observer": "offset_free"},
                        "MPPI": {"kind": "mppi", "observer": "offset_free"}},
        "pid": {"d_filter": 0.35},
        "mpc": {"horizon": 5, "e_max_mm": [10.0, 3.0], "lam": 1.0, "rate": 0.0, "q_x": 1.0, "q_d": 1.0,
                "r_z": 1.0},
        "mppi": {"samples": 16, "sigma": [0.1, 0.1], "temperature": 0.1, "beta": 0.5, "seed": 0},
        "tuned": {"twin": {"g": {"pid": GAINS, "pid_schedule": {"knots_mm": [[4, 2], [12, 4]],
                                                               **{k: [v, v] for k, v in GAINS.items()}}}}},
    }
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (tmp_path / "tuned.yaml").write_text(yaml.safe_dump({"tuned": {"twin": {"g": {"mpc": {"lam": 0.5}}}}}))
    (tmp_path / "fm.yaml").write_text(yaml.safe_dump(
        {"tuned": {"twin": {"g": {"twins": {"fm": {"mpc": {"lam": 0.25}, "mppi": {"temperature": 0.3}}}}}}}))
    cfg = load_config(tmp_path / "base.yaml", tmp_path / "tuned.yaml", tmp_path / "fm.yaml")
    assert cfg["tuned"]["twin"]["g"]["mpc"]["lam"] == 0.5 and "pid" in cfg["tuned"]["twin"]["g"]
    ctrls = make_controllers(cfg, "twin", "g", tmp_path)
    assert list(ctrls) == ["PID", "PID-fuzzy", "MPC-OF/oracle", "MPC-OF/fm", "MPPI/oracle", "MPPI/fm"]
    assert ctrls["MPC-OF/oracle"].lam == 0.5 and ctrls["MPC-OF/fm"].lam == 0.25     # per-twin wins
    plant = TwinPlant(gripper())
    task = step_task(TARGET, 0.2, plant.dt, 2)
    for c in ctrls.values():
        assert np.isfinite(score(run(plant, c, task))["rmse_mm"])
