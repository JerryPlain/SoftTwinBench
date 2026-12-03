import numpy as np
import pytest

from softtwinbench.control.base import tips
from softtwinbench.sim.plant import GripperPlant
from softtwinbench.sim.scene import ScenePlant


def _drive(steps: int, dt: float) -> np.ndarray:
    t = np.arange(steps) * dt
    u = np.zeros((steps, 3, 2))
    for f in range(3):
        u[:, f, 0] = 4.0 * np.sin(2 * np.pi * 0.8 * t + f)
        u[:, f, 1] = 4.0 * np.sin(2 * np.pi * 1.3 * t + 2 * f)
    return u


def _tips(plant, u) -> np.ndarray:
    out = [tips(plant.reset(), plant.fingers)]
    for uk in u:
        out.append(tips(plant.step(uk), plant.fingers))
    return np.array(out)


def test_scene_follows_the_benchmark_plant():
    """Without objects, the assembly moves like the per-finger plant: within 2 % of the tip range."""
    dt = 0.02
    u = _drive(75, dt)
    with GripperPlant("homo", dt=dt, sim_dt=2e-4) as plant:
        a = _tips(plant, u)
    with ScenePlant("homo", dt=dt, sim_dt=2e-4) as scene:
        b = _tips(scene, u)
        assert scene.nx == plant.nx and scene.nu == plant.nu
    assert np.all(b[0] == 0.0)
    for axis in (0, 1):
        span = np.ptp(a[..., axis])
        assert span > 0.05
        assert np.sqrt(np.mean((a[..., axis] - b[..., axis]) ** 2)) < 0.02 * span


def test_objects_are_logged_and_replayed():
    with ScenePlant("homo", dt=0.02, sim_dt=2e-4) as scene:
        top = {}

        def place(pl):
            c = pl.tip_centres()
            assert c.shape == (3, 3) and pl.tip_radius() == pytest.approx(0.3)
            rho = np.linalg.norm(c[:, :2], axis=1).mean()
            z = c[:, 2].mean() + np.sqrt((0.75 + pl.tip_radius()) ** 2 - rho ** 2) + 0.02
            top["z"] = z
            pl.add_sphere("ball", 0.75, 0.04, [0.0, 0.0, z])
        scene.on_reset = place
        scene.reset(settle_s=1.0)
        for _ in range(25):
            scene.step(np.zeros((3, 2)))
        assert len(scene.log) == 26 and set(scene.log[-1][1]) == {"ball"} and len(scene.log[-1][2]) == 3
        z_end = scene.log[-1][1]["ball"][0][2]
        assert top["z"] - 0.1 < z_end < top["z"]                # resting on the three fingertips
        scene.show(0)
        assert scene.log[0][1]["ball"][0][2] == pytest.approx(top["z"])
