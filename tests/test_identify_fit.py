import json
from pathlib import Path

import numpy as np
import pytest

from softtwinbench.identify.dataset import finger_design, load_recording
from softtwinbench.identify.evaluate import chain_frf, sine_amplitude, tip_vaf
from softtwinbench.identify.fit import (
    BLOWUP_PENALTY,
    fit_major,
    fit_minor,
    ratio_gate,
    residual,
    rollout,
    structure_factor,
)
from softtwinbench.identify.pipeline import gripper_twin, identify_finger, load_config, save_twin
from softtwinbench.twin import Chain, load_gripper

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "identification.yaml"
DT, T, M = 0.01, 600, 0.00294


def chirp(f0=1.0, f1=45.0, amp=2.0):
    t = np.arange(T) * DT
    dur = t[-1]
    return amp * np.sin(2 * np.pi * (f0 * t + (f1 - f0) * t ** 2 / (2 * dur)))


def test_major_fit_recovers_alpha_gamma_b():
    u = chirp()
    y = rollout(1700.0, 0.005, -8.0, u, DT, 8, M)
    fit = fit_major(y, u, DT, M)
    assert fit.alpha == pytest.approx(1700.0, rel=1e-4)
    assert fit.gamma == pytest.approx(0.005, rel=1e-4)
    assert fit.b == pytest.approx(-8.0, rel=1e-4)
    assert fit.rel_rmse < 1e-4


def test_minor_fit_with_pinned_gamma_and_missing_nodes():
    u = chirp(amp=-2.0)
    y = rollout(12000.0, 0.005, 16.0, u, DT, 8, M)
    y[:, 3] = np.nan                                   # an unobserved node carries no information
    y[::7, 5] = np.nan
    fit = fit_minor(y, u, DT, M, gamma=0.005)
    assert fit.gamma == 0.005
    assert fit.alpha == pytest.approx(12000.0, rel=1e-4)
    assert fit.b == pytest.approx(16.0, rel=1e-4)


def test_residual_ignores_missing_observations_and_penalises_divergence():
    obs = np.array([[1.0, np.nan], [2.0, 3.0]])
    pred = np.array([[1.5, 9.0], [np.inf, 3.0]])
    assert np.array_equal(residual(pred, obs), [0.5, 0.0, BLOWUP_PENALTY, 0.0])


def test_gate_arithmetic_uses_the_configured_structure_factor():
    cfg = load_config(CONFIG)
    assert {n: structure_factor(n, cfg["structure_factor"]) for n in (6, 8, 10, 12)} == \
        {6: 1.745, 8: 1.6203, 10: 1.393, 12: 1.4261}
    with pytest.raises(KeyError):
        structure_factor(50, cfg["structure_factor"])
    v = ratio_gate(1000.0, 7000.0, 1.4, 5.25, 15.0)
    assert v["alpha_ratio"] == pytest.approx(7.0) and v["stiffness_ratio"] == pytest.approx(5.0)
    assert v["error_pct"] == pytest.approx(100 * 0.25 / 5.25) and v["gate"] == "PASS"
    assert ratio_gate(1000.0, 7000.0, 1.4, 4.0, 15.0)["gate"] == "FAIL"          # 25 % off
    assert ratio_gate(1000.0, -7000.0, -1.4, 5.0, 15.0)["gate"] == "FAIL"        # unphysical


def _write_recording(path: Path, y_local: np.ndarray, u: np.ndarray, yaw: float, k_major: float, k_minor: float):
    """One-finger recording: local displacements ``(T, n, 2)`` [x, y] -> world keypoints."""
    n = y_local.shape[1]
    z = np.linspace(0.5, 2.3, n)
    a = np.deg2rad(yaw)
    lx, ly = y_local[..., 0], y_local[..., 1]
    base = np.array([0.7, 0.0, 0.0])
    world = np.stack([lx * np.cos(a) - ly * np.sin(a), lx * np.sin(a) + ly * np.cos(a),
                      np.broadcast_to(z, lx.shape)], -1) + base
    path.mkdir(parents=True)
    np.save(path / "keypoints.npy", world[:, None].astype(np.float32))
    frames = [{"t": k * DT, "u": [list(map(float, u[k]))]} for k in range(len(u))]
    (path / "trajectory.json").write_text(json.dumps({"frames": frames}))
    finger = {"position": base.tolist(), "yaw_deg": yaw, "n_segments": n, "yaml_file": "probes/X_test.yaml",
              "actuator_length": 2.0, "M_mass_per_segment": [M] * n,
              "axes": [{"K_spring_stiffness": [k_major] * n}, {"K_spring_stiffness": [k_minor] * n}]}
    (path / "groundtruth.json").write_text(json.dumps({"fingers": [finger], "n_segments_per_finger": n}))


def test_design_names_of_old_recordings_are_mapped():
    gt = {"yaml_file": "finger_2axis.yaml"}
    assert finger_design(gt, {}) == "B_base" and finger_design(gt, {"yaml_file": "probes/n6.yaml"}) == "probes/n6"


def test_identify_finger_end_to_end(tmp_path):
    n, (a_maj, a_min), F = 6, (900.0, 4500.0), 1.25                 # design ratio = 4500 / 900 / 1.25 = 4
    u = chirp()
    zero = np.zeros((T, n))
    major = np.stack([zero, rollout(a_maj, 0.004, -5.0, u, DT, n, M)], -1)
    minor = np.stack([rollout(a_min, 0.004, 9.0, u, DT, n, M), zero], -1)
    _write_recording(tmp_path / "maj", major, np.c_[u, 0 * u], 90.0, 10.0, 40.0)
    _write_recording(tmp_path / "min", minor, np.c_[0 * u, u], 90.0, 10.0, 40.0)
    rM, rX = load_recording(tmp_path / "maj"), load_recording(tmp_path / "min")
    assert np.allclose(rM.fingers[0].y_major, major[..., 1], atol=1e-6)        # local frame undone
    assert rM.fingers[0].k_ratio_true == 4.0 and rM.fingers[0].design == "probes/X_test"

    cfg = {"structure_factor": {n: F}, "gate_pct": 15.0, "snr_min": 3.0}
    twin, record = identify_finger(rM, rX, 0, gripper="test", supervision="oracle", cfg=cfg)
    assert twin.alpha_major == pytest.approx(a_maj, rel=1e-3) and twin.alpha_minor == pytest.approx(a_min, rel=1e-3)
    assert record["validation"]["gate"] == "PASS" and record["validation"]["error_pct"] < 0.1
    assert twin.meta["name"] == "test_f0_oracle" and twin.L == pytest.approx(2.0 / n)

    path = save_twin(tmp_path / "out" / "gripper.json", gripper_twin([twin], "test", "oracle"))
    assert load_gripper(path).fingers[0].alpha_minor == twin.alpha_minor
    with pytest.raises(FileExistsError):
        save_twin(path, gripper_twin([twin], "test", "oracle"))


def test_evaluation_metrics():
    c = Chain(M, 1500.0, 0.005, -6.0, n=6)
    assert np.real(chain_frf(c, np.array([1e-4]))[0]) == pytest.approx(c.dc_gain()[-1], rel=1e-6)
    y = np.random.default_rng(0).normal(size=(200, 3))
    assert tip_vaf(y, y) == 100.0
    t = np.arange(1000) * DT
    assert sine_amplitude(0.3 * np.sin(2 * np.pi * 4.0 * t + 0.7) + 0.1, t, 4.0) == pytest.approx(0.3)
