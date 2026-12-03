import numpy as np
import pytest

from softtwinbench.twin import (
    Chain,
    FingerGeometry,
    FingerTwin,
    GripperTwin,
    curvature_operator,
    load_finger,
    load_gripper,
    save,
)


def _finger(n=10, yaw=0.0):
    return FingerTwin(m=0.003, gamma=0.005, alpha_major=1700.0, b_major=-8.0, alpha_minor=12000.0, b_minor=15.0,
                      n=n, geometry=FingerGeometry((0.7, 0.0, 0.0), yaw))


def test_curvature_operator_stencil():
    J = curvature_operator(5)
    assert np.allclose(J[0], [1, 0, 0, 0, 0]) and np.allclose(J[1], [-2, 1, 0, 0, 0])
    assert np.allclose(J[4], [0, 0, 1, -2, 1])


def test_chain_matrices_are_symmetric_and_stiff():
    c = Chain(m=0.003, alpha=1500.0, gamma=0.01, b=-5.0, n=8)
    assert np.allclose(c.K, c.K.T) and np.all(np.linalg.eigvalsh(c.K) > 0)
    assert np.allclose(c.D, 0.01 * c.K) and c.B[0] == -5.0 and not c.B[1:].any()


def test_zoh_matches_fine_integration():
    c = Chain(m=0.003, alpha=1500.0, gamma=0.01, b=-5.0, n=6)
    dt, u = 0.02, np.sin(np.linspace(0, 3, 40))
    coarse = c.simulate(u, dt)
    A, B = c.continuous()
    x, sub = np.zeros(12), 2000
    h = dt / sub
    for uk in u:
        for _ in range(sub):                       # classical RK4 on the same ZOH input
            k1 = A @ x + B * uk
            k2 = A @ (x + h / 2 * k1) + B * uk
            k3 = A @ (x + h / 2 * k2) + B * uk
            k4 = A @ (x + h * k3) + B * uk
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    assert np.allclose(coarse[-1], x[:6], rtol=1e-6, atol=1e-12)


def test_dc_gain_is_the_steady_state():
    c = Chain(m=0.003, alpha=1500.0, gamma=0.05, b=-5.0, n=6)
    y = c.simulate(np.ones(3000), 0.02)
    assert np.allclose(y[-1], c.dc_gain(), rtol=1e-6)


def test_finger_layout_and_tip():
    f = _finger(n=10)
    A, B = f.discretize(0.02)
    assert A.shape == (40, 40) and B.shape == (40, 2)
    assert not A[:20, 20:].any() and not B[:20, 1].any() and not B[20:, 0].any()   # uncoupled axes
    x = f.rollout(np.tile([1.0, 0.0], (500, 1)), 0.02)[-1]
    assert np.allclose(f.tip(x), f.C_tip @ x) and abs(f.tip(x)[1]) < 1e-12
    assert np.isclose(f.tip(x)[0], f.dc_gain()[0], rtol=1e-3)


def test_backbone_world_rotates_local_frame():
    f = _finger(n=4, yaw=90.0)
    x = np.zeros(16)
    x[3] = 0.01                                     # tip displaced along local y (major)
    tip = f.backbone_world(x)[-1]
    assert np.allclose(tip[:2], [0.7 - 0.01, 0.0])  # local y -> world -x after a 90 deg yaw


def test_gripper_stacks_fingers_with_different_n():
    g = GripperTwin([_finger(6), _finger(12), _finger(8)])
    A, B = g.discretize(0.02)
    assert A.shape == (4 * 26, 4 * 26) and B.shape == (104, 6) and g.C_tip.shape == (6, 104)
    assert [s.size for s in g.split(np.zeros(104))] == [24, 48, 32]


@pytest.mark.parametrize("obj", ["finger", "gripper"])
def test_json_round_trip(tmp_path, obj):
    f = _finger()
    f.meta.update(name="t", gripper="homo", finger=0, supervision="oracle")
    item = f if obj == "finger" else GripperTwin([f, f], meta={"name": "g"})
    p = save(tmp_path / "t.json", item)
    back = load_finger(p) if obj == "finger" else load_gripper(p)
    A0, B0 = item.discretize(0.02)
    A1, B1 = back.discretize(0.02)
    assert np.array_equal(A0, A1) and np.array_equal(B0, B1)


def test_shipped_twins_load():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "twins"
    files = sorted(root.rglob("*.json"))
    assert len(files) == 24
    for p in files:
        t = load_gripper(p) if p.name.startswith("gripper") else load_finger(p)
        assert np.all(np.isfinite(t.discretize(0.02)[0]))
