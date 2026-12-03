"""Reinforcement learning on a twin: a tracking environment and the trained-policy controller.

A policy controls one finger. It is trained on that finger's twin (exact zero-order-hold
dynamics, no simulator) and then deployed on the plant. Like every other controller it sees only
the measured tip, never the internal state:

* observation, in units of the task amplitude ``e_max``: the reference preview errors
  ``r_{k+j} - z_k`` for ``j = 0 .. H`` (the preview the MPC gets), the tip ``z_k``, its last two
  increments, a leaky integral of the tracking error and the previous action; normalised online
  (``VecNormalize``);
* action ``a`` in ``[-1, 1]^2``, applied as the torque ``u = u_scale * a`` per axis, with
  ``u_scale = min(U_MAX, ACTION_HEADROOM * e_max / |g|)`` and ``g`` the twin's static tip gain;
* reward ``-(|e / e_max|^2 + lam |a|^2 + rate |a - a_prev|^2)``, the MPC stage cost.

References are randomised every episode (steps, per-axis sinusoids and figure-eights with random
amplitude, frequency and phase, starting at rest), so the policy is not fitted to the benchmark
tasks, which it only meets at evaluation. Every episode also scales the twin's two input gains by
independent factors in ``[1 - s, 1 + s]`` (``gain_spread``), so the policy learns to use its
integral feature against a static gain error, the counterpart of the offset-free observer of the
MPC; ``gain_spread = 0`` trains on the twin exactly as identified.

Requires ``gymnasium`` and ``stable-baselines3``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from softtwinbench.twin import FingerTwin, GripperTwin

from .base import U_MAX, Controller, Plant, tips
from .tasks import AMPLITUDE, Task

ALGORITHMS = ("PPO", "SAC")
ACTION_HEADROOM = 4.0          # torque range = this many times the static torque of a full-amplitude tip
INTEGRAL_TAU_S = 2.0           # time constant of the leaky error integral
INTEGRAL_CLIP = 10.0


def sample_reference(rng: np.random.Generator, steps: int, dt: float, e_max=AMPLITUDE) -> np.ndarray:
    """A random tip reference ``(steps + 1, 2)`` (m) that starts at rest."""
    t = np.arange(steps + 1)[:, None] * dt
    kind = rng.choice(["step", "sine", "figure8"], p=[0.3, 0.4, 0.3])
    amp = np.asarray(e_max) * rng.uniform(0.25, 1.5, 2) * rng.choice([-1.0, 1.0], 2)
    if kind == "step":
        t0 = rng.uniform(0.0, 0.3) * steps * dt
        return amp * (t >= t0)
    f = rng.uniform(0.05, 0.5)
    freq = np.array([f, f]) if kind == "sine" else np.array([f, 2.0 * f])
    phi = rng.uniform(0.0, 2.0 * np.pi, 2)
    return amp * (np.sin(2.0 * np.pi * freq * t + phi) - np.sin(phi))


def action_scale(finger: FingerTwin, e_max=AMPLITUDE) -> np.ndarray:
    """Torque per unit action ``[major, minor]``, from the twin's static tip gain."""
    g = np.abs(finger.dc_gain())
    with np.errstate(divide="ignore"):
        return np.minimum(U_MAX, ACTION_HEADROOM * np.asarray(e_max, float) / g)


class TipFeatures:
    """The observation, built from measured tips only; shared by training and deployment."""

    def __init__(self, e_max, dt: float, tau_s: float = INTEGRAL_TAU_S):
        self.e_max = np.asarray(e_max, float)
        self.dt, self.leak = float(dt), float(np.exp(-dt / tau_s))

    @staticmethod
    def size(horizon: int) -> int:
        return 2 * (horizon + 1) + 10

    def reset(self, z: np.ndarray) -> None:
        self.z1 = self.z2 = np.asarray(z, float) / self.e_max
        self.integral, self.a_prev = np.zeros(2), np.zeros(2)

    def __call__(self, z: np.ndarray, window: np.ndarray) -> np.ndarray:
        """Observation for tip ``z`` (2,) and reference window ``(H + 1, 2)`` starting now."""
        zn, wn = np.asarray(z, float) / self.e_max, np.asarray(window, float) / self.e_max
        self.integral = np.clip(self.leak * self.integral + self.dt * (wn[0] - zn),
                                -INTEGRAL_CLIP, INTEGRAL_CLIP)
        obs = np.concatenate([(wn - zn).ravel(), zn, zn - self.z1, self.z1 - self.z2,
                              self.integral, self.a_prev])
        self.z2, self.z1 = self.z1, zn
        return obs.astype(np.float32)


def make_env(finger: FingerTwin, dt: float = 0.02, horizon: int = 20, episode_s: float = 10.0,
             lam: float = 0.01, rate: float = 0.01, gain_spread: float = 0.25, e_max=AMPLITUDE,
             seed: int = 0):
    """A ``gymnasium.Env`` that tracks random references with one finger twin."""
    import gymnasium as gym

    A, B = finger.discretize(dt)
    C = finger.C_tip
    e_max = np.asarray(e_max, float)
    B_unit = B * action_scale(finger, e_max)[None, :]          # state change per unit action
    steps = int(round(episode_s / dt))

    class FingerTrackingEnv(gym.Env):
        def __init__(self):
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (TipFeatures.size(horizon),), np.float32)
            self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
            self.features = TipFeatures(e_max, dt)
            self.rng = np.random.default_rng(seed)

        def _window(self):
            return self.ref[np.minimum(np.arange(self.k, self.k + horizon + 1), steps)]

        def reset(self, *, seed=None, options=None):
            if seed is not None:
                self.rng = np.random.default_rng(seed)
            self.ref = sample_reference(self.rng, steps, dt, e_max)
            self.B = B_unit * (1.0 + gain_spread * self.rng.uniform(-1.0, 1.0, 2))[None, :]
            self.x, self.k = np.zeros(A.shape[0]), 0
            self.features.reset(C @ self.x)
            return self.features(C @ self.x, self._window()), {}

        def step(self, action):
            a = np.clip(np.asarray(action, float), -1.0, 1.0)
            self.x = A @ self.x + self.B @ a
            self.k += 1
            z = C @ self.x
            e = (z - self.ref[self.k]) / e_max
            da = a - self.features.a_prev
            reward = -(e @ e + lam * a @ a + rate * da @ da)
            self.features.a_prev = a
            return self.features(z, self._window()), float(reward), False, self.k >= steps, {}

    return FingerTrackingEnv()


def train(finger: FingerTwin, algo: str, out_dir, total_steps: int, seed: int = 0, n_envs: int = 8,
          dt: float = 0.02, horizon: int = 20, lam: float = 0.01, rate: float = 0.01,
          gain_spread: float = 0.25, e_max=AMPLITUDE) -> Path:
    """Train one policy on ``finger``; writes ``model.zip``, ``normalize.pkl`` and ``policy.json``."""
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    if algo not in ALGORITHMS:
        raise ValueError(f"algo must be one of {ALGORITHMS}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(dt=dt, horizon=horizon, lam=lam, rate=rate, gain_spread=gain_spread)
    vec = make_vec_env(lambda: make_env(finger, e_max=e_max, seed=seed, **kw), n_envs=n_envs, seed=seed)
    vec = VecNormalize(vec, norm_obs=True, norm_reward=True, gamma=0.99)
    net = dict(net_arch=[256, 256])
    if algo == "PPO":
        model = PPO("MlpPolicy", vec, n_steps=1024, batch_size=256, gae_lambda=0.95, gamma=0.99,
                    ent_coef=0.0, learning_rate=3e-4, policy_kwargs={**net, "log_std_init": -1.0},
                    seed=seed, device="cpu", verbose=0)
    else:
        model = SAC("MlpPolicy", vec, buffer_size=1_000_000, batch_size=256, learning_starts=10_000,
                    gradient_steps=-1, gamma=0.99, learning_rate=3e-4, policy_kwargs=net,
                    seed=seed, device="auto", verbose=0)
    model.learn(total_timesteps=total_steps)
    model.save(out / "model.zip")
    vec.save(str(out / "normalize.pkl"))
    meta = {"algo": algo, "seed": seed, "total_steps": total_steps, "twin": finger.meta.get("name"),
            "e_max": np.asarray(e_max, float).tolist(), "u_scale": action_scale(finger, e_max).tolist(),
            "integral_tau_s": INTEGRAL_TAU_S, **kw}
    (out / "policy.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out


class PolicyController(Controller):
    """Runs trained per-finger policies; ``policy_dirs[f]`` is the policy of finger ``f``."""

    def __init__(self, policy_dirs: list):
        from stable_baselines3 import PPO, SAC

        self.policies, self.normalizers, self.meta = [], [], []
        for d in map(Path, policy_dirs):
            meta = json.loads((d / "policy.json").read_text())
            self.policies.append({"PPO": PPO, "SAC": SAC}[meta["algo"]].load(d / "model.zip", device="cpu"))
            self.normalizers.append(_load_stats(d))
            self.meta.append(meta)
        self.horizon = int(self.meta[0]["horizon"])

    def reset(self, plant: Plant, task: Task) -> None:
        if len(plant.fingers) != len(self.policies):
            raise ValueError(f"{len(self.policies)} policies for {len(plant.fingers)} fingers")
        for m in self.meta:
            if not np.isclose(m["dt"], plant.dt):
                raise ValueError(f"policy trained at dt = {m['dt']}, plant runs at {plant.dt}")
        self.fingers = plant.fingers
        self.features = [TipFeatures(m["e_max"], m["dt"], m["integral_tau_s"]) for m in self.meta]
        self.u_scale = np.array([m["u_scale"] for m in self.meta])
        self._fresh = True

    def act(self, x: np.ndarray, ref: np.ndarray) -> np.ndarray:
        z = tips(x, self.fingers)
        if self._fresh:
            for feat, zf in zip(self.features, z):
                feat.reset(zf)
            self._fresh = False
        a = np.empty((len(self.fingers), 2))
        for f, (feat, policy, norm) in enumerate(zip(self.features, self.policies, self.normalizers)):
            act, _ = policy.predict(norm(feat(z[f], ref[:, f])), deterministic=True)
            a[f] = feat.a_prev = np.clip(act, -1.0, 1.0)
        return self.u_scale * a


def _load_stats(policy_dir: Path):
    """Observation normaliser from a saved ``VecNormalize`` (no environment needed)."""
    import pickle

    with open(policy_dir / "normalize.pkl", "rb") as fh:
        vn = pickle.load(fh)
    mean, var, eps, clip = vn.obs_rms.mean, vn.obs_rms.var, vn.epsilon, vn.clip_obs
    return lambda obs: np.clip((obs - mean) / np.sqrt(var + eps), -clip, clip).astype(np.float32)


def policy_dirs_for(gripper_twin: GripperTwin, root, gripper: str, twin: str, algo: str, seed: int) -> list:
    """Per-finger policy directories ``<root>/<gripper>/<twin>/<algo>/seed<seed>/f<k>``.

    Fingers with identical twins share the policy trained on the first of them.
    """
    base = Path(root) / gripper / twin / algo / f"seed{seed}"
    dirs, seen = [], {}
    for k, f in enumerate(gripper_twin.fingers):
        key = (f.n, f.m, f.gamma, f.alpha_major, f.b_major, f.alpha_minor, f.b_minor)
        dirs.append(base / f"f{seen.setdefault(key, k)}")
    return dirs
