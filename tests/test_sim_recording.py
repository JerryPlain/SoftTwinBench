import json

import numpy as np
import pybullet as p
import pytest

from softtwinbench.sim.cameras import Camera
from softtwinbench.sim.excitation import Excitation
from softtwinbench.sim.generator import generate
from softtwinbench.sim.markers import depth_at, quat_matrix, visibility

CAM = {"name": "c", "cameraTargetPosition": [0.3, -0.2, 1.0], "distance": 4, "yaw": 30, "pitch": -20,
       "roll": 0, "upAxisIndex": 2, "width": 320, "height": 240, "fov": 40}


def test_camera_projects_target_to_image_centre():
    cam = Camera.from_config(CAM)
    (u, v), = cam.project([CAM["cameraTargetPosition"]])
    assert (u, v) == pytest.approx((160.0, 120.0), abs=1e-4)       # float32 matrices
    (u_hi, v_hi), = cam.project([[0.3, -0.2, 1.5]])           # higher point -> higher in the image
    assert v_hi < v


def test_quaternion_matrix():
    np.testing.assert_allclose(quat_matrix([0, 0, 0, 1]), np.eye(3))
    yaw90 = p.getQuaternionFromEuler([0, 0, np.pi / 2])
    np.testing.assert_allclose(quat_matrix(yaw90) @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_marker_visibility_and_depth():
    seg = np.full((10, 10), -1, dtype=np.int32)
    seg[4:7, 4:7] = 5
    vis = visibility([[5.2, 5.0], [0.0, 0.0], [50.0, 5.0]], [5, 5, 5], seg)
    assert vis.tolist() == [1, 0, 0]
    depth = np.arange(100, dtype=np.float32).reshape(10, 10)
    d = depth_at([[2.0, 3.0], [-1.0, 0.0]], depth)
    assert d[0] == 32.0 and np.isnan(d[1])


@pytest.mark.parametrize("gripper, n", [("homo", [10, 10, 10]), ("hetero", [6, 12, 8])])
def test_generate_writes_dataset(tmp_path, gripper, n):
    out = generate(gripper, Excitation("chirp", "independent", 2.0, (1.0, 0.0)), 25, tmp_path / gripper,
                   record_every=10)
    kp, kp2d = np.load(out / "keypoints.npy"), np.load(out / "keypoints_2d.npy")
    assert kp.shape == (3, 3, max(n), 3) and kp2d.shape == (3, 4, 3, max(n), 2)
    for f, nf in enumerate(n):                                # NaN padding past each finger's n
        assert not np.isnan(kp[:, f, :nf]).any() and np.isnan(kp[:, f, nf:]).all()
    traj = json.loads((out / "trajectory.json").read_text())
    assert [fr["step"] for fr in traj["frames"]] == [0, 10, 20]
    assert np.array(traj["frames"][1]["u"]).shape == (3, 2)
    assert all(fr["u"][i][1] == 0.0 for fr in traj["frames"] for i in range(3))
    gt = json.loads((out / "groundtruth.json").read_text())
    assert [f["n_segments"] for f in gt["fingers"]] == n and gt["heterogeneous"] == (gripper == "hetero")
    assert gt["fingers"][0]["tip_mass"] == 0.015 and gt["excitation"]["chirp_f1_hz"] == 45.0
    assert gt["excitation"]["n_steps"] == 25 and gt["sim_timestep_s"] == 1e-3
    markers = np.load(out / "surface_markers.npz")
    assert markers["markers_3d"].shape == (3, 2 * sum(k - 1 for k in n), 3)
    log = np.load(out / "actuator_log.npz")
    assert log["commanded_torque"].shape == (3, sum(n))
    rgb = sorted((out / "frames" / "cam0" / "rgb").glob("*.png"))
    assert len(rgb) == 3
