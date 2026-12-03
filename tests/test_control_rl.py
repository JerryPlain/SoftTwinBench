import numpy as np
import pytest

from softtwinbench.control.base import U_MAX
from softtwinbench.control.rl import TipFeatures, action_scale, make_env, policy_dirs_for, sample_reference
from softtwinbench.control.tasks import AMPLITUDE
from softtwinbench.twin import FingerTwin, GripperTwin

pytest.importorskip("gymnasium")


def _finger(alpha=1700.0):
    return FingerTwin(m=0.003, gamma=0.005, alpha_major=alpha, b_major=-8.0, alpha_minor=12000.0, b_minor=15.0)


def test_references_start_at_rest():
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = sample_reference(rng, 500, 0.02)
        assert r.shape == (501, 2) and np.allclose(r[0], 0.0)


def test_action_scale_reaches_the_amplitude():
    f = _finger()
    s = action_scale(f)
    assert np.all(s <= U_MAX)
    reach = np.abs(f.dc_gain()) * s / np.asarray(AMPLITUDE)
    assert np.all((reach >= 1.0) | np.isclose(s, U_MAX))


def test_env_shapes_and_reward():
    env = make_env(_finger(), horizon=5, episode_s=1.0)
    obs, _ = env.reset(seed=1)
    assert obs.shape == env.observation_space.shape == (TipFeatures.size(5),)
    done, steps = False, 0
    while not done:
        obs, r, term, trunc, _ = env.step(np.zeros(2))
        assert r <= 0.0 and np.all(np.isfinite(obs))
        done, steps = term or trunc, steps + 1
    assert steps == 50


def test_features_see_the_tip_only():
    feat = TipFeatures(AMPLITUDE, 0.02)
    feat.reset(np.zeros(2))
    window = np.tile([0.012, 0.0], (4, 1))
    obs = feat(np.zeros(2), window)
    assert obs.shape == (TipFeatures.size(3),)
    assert np.allclose(obs[:8].reshape(4, 2), [[1.0, 0.0]] * 4)


def test_identical_fingers_share_a_policy(tmp_path):
    same = GripperTwin([_finger(), _finger(), _finger(2000.0)])
    dirs = policy_dirs_for(same, tmp_path, "homo", "oracle", "PPO", 0)
    assert [d.name for d in dirs] == ["f0", "f0", "f2"]
