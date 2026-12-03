import math

import numpy as np
import pytest

from softtwinbench.sim.excitation import MULTISINE_FREQS, Excitation

N = 2000
DT = 1e-3


def test_chirp_matches_closed_form_and_reverses_on_minor_axis():
    u = Excitation("chirp", "independent", 2.0, (1.0, 0.5), 1.0, 45.0).torques(N, 3)
    assert u.shape == (N, 3, 2)
    t = np.arange(N) * DT
    T = N * DT
    for i in range(3):
        phi = 2 * math.pi * i / 3
        major = 2.0 * np.sin(2 * np.pi * (1.0 * t + (45.0 - 1.0) * t**2 / (2 * T)) - phi)
        minor = 1.0 * np.sin(2 * np.pi * (45.0 * t + (1.0 - 45.0) * t**2 / (2 * T)) - phi)
        np.testing.assert_allclose(u[:, i, 0], major, atol=1e-12)
        np.testing.assert_allclose(u[:, i, 1], minor, atol=1e-12)


def test_synced_fingers_are_identical_and_independent_are_staggered():
    for signal in ("chirp", "sinusoidal", "step", "random"):
        synced = Excitation(signal, "synced").torques(N, 3)
        assert np.array_equal(synced[:, 0], synced[:, 1]) and np.array_equal(synced[:, 0], synced[:, 2])
        indep = Excitation(signal, "independent").torques(N, 3)
        assert not np.array_equal(indep[:, 0], indep[:, 1])
        np.testing.assert_array_equal(indep[:, 0], synced[:, 0])     # finger 0 is never shifted


def test_axis_gains_scale_each_axis():
    full = Excitation("chirp", axis_gains=(1.0, 1.0)).torques(N, 3)
    major_only = Excitation("chirp", axis_gains=(1.0, 0.0)).torques(N, 3)
    np.testing.assert_array_equal(major_only[..., 0], full[..., 0])
    assert np.all(major_only[..., 1] == 0.0)


def test_sinusoid_minor_axis_in_quadrature():
    u = Excitation("sinusoidal", "synced", 1.5, freq=20.0).torques(N, 1)
    t = np.arange(N) * DT
    np.testing.assert_allclose(u[:, 0, 0], 1.5 * np.sin(20.0 * t), atol=1e-12)
    np.testing.assert_allclose(u[:, 0, 1], 1.5 * np.cos(20.0 * t), atol=1e-12)


def test_step_onsets():
    u = Excitation("step", "independent", 3.0).torques(1000, 3)
    for i, onset in enumerate((200, 300, 400)):
        assert np.all(u[:onset, i, 0] == 0.0) and np.all(u[onset:, i, 0] == 3.0)
        assert np.all(u[:onset + 100, i, 1] == 0.0) and np.all(u[onset + 100:, i, 1] == 3.0)


def test_random_is_seeded_peak_normalised_multisine():
    a = Excitation("random", "independent", 2.0, seed=7).torques(N, 3)
    b = Excitation("random", "independent", 2.0, seed=7).torques(N, 3)
    c = Excitation("random", "independent", 2.0, seed=8).torques(N, 3)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    np.testing.assert_allclose(np.abs(a).max(axis=0), 2.0)
    t = np.arange(N) * DT                       # exactly spanned by sines / cosines at MULTISINE_FREQS
    basis = np.column_stack([f(w * t) for w in MULTISINE_FREQS for f in (np.sin, np.cos)])
    for sig in a.reshape(N, -1).T:
        coef = np.linalg.lstsq(basis, sig, rcond=None)[0]
        np.testing.assert_allclose(basis @ coef, sig, atol=1e-9)


def test_to_dict_records_band_steps_and_dt():
    d = Excitation("chirp", max_torque=1, axis_gains=(0, 1), chirp_f1=25).to_dict(12000)
    assert d["axis_gains"] == [0.0, 1.0] and d["max_torque"] == 1.0
    assert (d["chirp_f0_hz"], d["chirp_f1_hz"], d["n_steps"], d["sim_dt_s"]) == (1.0, 25.0, 12000, DT)
    assert Excitation("sinusoidal", freq=3).to_dict(10)["chirp_f0_hz"] is None


@pytest.mark.parametrize("kwargs", [{"signal": "noise"}, {"mode": "free"}, {"axis_gains": (1.0,)}])
def test_invalid_excitation(kwargs):
    with pytest.raises(ValueError):
        Excitation(**kwargs)
