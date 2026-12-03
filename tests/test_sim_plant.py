import numpy as np
import pytest

from softtwinbench.sim.plant import GripperPlant


@pytest.fixture(scope="module")
def hetero():
    with GripperPlant("hetero") as plant:
        yield plant


def test_state_layout_and_rest(hetero):
    assert [f.n for f in hetero.fingers] == [6, 12, 8]
    assert hetero.nx == 4 * (6 + 12 + 8) and hetero.nu == 6 and hetero.n_sub == 20
    x0 = hetero.reset()
    assert x0.shape == (hetero.nx,)
    i = 0
    for f in hetero.fingers:                          # at rest: zero displacement, settled velocity
        xf = x0[i:i + 4 * f.n]
        assert np.all(xf[:f.n] == 0.0) and np.all(xf[2 * f.n:3 * f.n] == 0.0)
        assert np.abs(xf).max() < 2e-3
        i += 4 * f.n


def test_short_rollout_bends_each_axis_its_way(hetero):
    hetero.reset()
    u = np.zeros((3, 2))
    u[:, 0] = 2.0                                     # positive major torque: tip to local -y
    for _ in range(25):
        x = hetero.step(u)
    i = 0
    for f in hetero.fingers:
        xf = x[i:i + 4 * f.n]
        tip_major, tip_minor = xf[f.n - 1], xf[3 * f.n - 1]
        assert tip_major < -0.05 and abs(tip_minor) < 0.2 * abs(tip_major)
        assert np.all(np.diff(np.abs(xf[:f.n])) > -1e-3)     # deflection grows towards the tip
        i += 4 * f.n


def test_torque_bound_and_reset_required():
    states = []
    for u in (50.0, 1.0):
        with GripperPlant("homo", u_max=1.0) as plant:
            with pytest.raises(RuntimeError):
                plant.step(np.zeros((3, 2)))
            plant.reset()
            states.append(plant.step(np.full((3, 2), u)))
    np.testing.assert_array_equal(states[0], states[1])       # 50 is clipped to the bound 1
    assert np.abs(states[1]).max() > 0


def test_render(hetero):
    img = hetero.render(96, 64, camera="cam_top")
    assert img.shape == (64, 96, 3) and img.dtype == np.uint8 and img.std() > 0
