import colorsys
import json

import numpy as np
import pytest
from PIL import Image

from softtwinbench.identify.cameras import Camera, triangulate, triangulate_rays
from softtwinbench.identify.cotracker import observe_tracked_markers, seed_markers, track_markers
from softtwinbench.identify.markers import (
    backbone_from_markers,
    body_hue_mask,
    detect_markers,
    marker_hues,
    observe_markers,
)
from softtwinbench.identify.trust import axis_snr

CAM0 = {"cameraTargetPosition": [0, 0, 1.0], "distance": 8, "yaw": 90, "pitch": -30, "roll": 0, "upAxisIndex": 2}
CAM1 = {**CAM0, "yaw": -30}
CLOSE = {**CAM0, "yaw": 72, "distance": 3.5, "width": 1280, "height": 960, "fov": 22}


def test_triangulation_of_exact_rays_recovers_the_point():
    rng = np.random.default_rng(1)
    x = np.array([0.3, -0.2, 1.4])
    origins = rng.normal(scale=5.0, size=(4, 3))
    d = x - origins
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    assert np.allclose(triangulate_rays(origins, d), x, atol=1e-12)


def test_triangulation_weights_favour_the_precise_rays():
    # pair 1 meets at the origin, pair 2 at (1, 1, 1)
    o = np.array([[-5.0, 0, 0], [0, -5.0, 0], [1, 1, -5.0], [1, -5.0, 1]])
    d = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0]], float)
    assert np.allclose(triangulate_rays(o, d, [1e6, 1e6, 1.0, 1.0]), 0.0, atol=1e-5)
    assert np.allclose(triangulate_rays(o, d, [1.0, 1.0, 1e6, 1e6]), 1.0, atol=1e-5)
    with pytest.raises(np.linalg.LinAlgError):
        triangulate_rays(o[:1], d[:1])                                    # one ray: no point


def test_camera_projection_and_multiview_triangulation():
    cams = {"a": Camera.from_config("a", CAM0), "b": Camera.from_config("b", CAM1),
            "c": Camera.from_config("c", CLOSE)}
    assert cams["c"].focal_px == pytest.approx(960 / (2 * np.tan(np.radians(11))))
    pts = np.array([[[0.7, 0.0, 1.2], [0.6, 0.1, 1.8]], [[0.65, -0.05, 1.5], [0.7, 0.02, 2.2]]])   # (T, K, 3)
    uv = {c: cam.project(pts) for c, cam in cams.items()}
    o, d = cams["a"].rays(uv["a"][0, 0])
    assert np.linalg.norm(np.cross(pts[0, 0] - o, d)) < 1e-6                # the ray hits the point
    uv["b"][1, 1] = np.nan
    uv["c"][1, 1] = np.nan                                                  # seen by one camera only
    out = triangulate(uv, cams)
    assert np.allclose(out[0], pts[0], atol=1e-4) and np.allclose(out[1, 0], pts[1, 0], atol=1e-4)
    assert np.isnan(out[1, 1]).all()


def _marker_colors(n):
    return [colorsys.hsv_to_rgb(i / n, 0.95, 1.0) + (1.0,) for i in range(n)]


def test_marker_detection_on_a_synthetic_image():
    colors = _marker_colors(8)
    hues = marker_hues(colors)
    img = np.full((60, 80, 3), 40, np.uint8)
    centres = {1: (20, 10), 4: (50, 40), 6: (70, 25)}
    for k, (x, y) in centres.items():
        img[y - 1:y + 2, x - 1:x + 2] = (np.array(colors[k][:3]) * 255).round()
    det = detect_markers(img, hues)
    for k, (x, y) in centres.items():
        assert np.allclose(det[k], (x + 0.5, y + 0.5))                     # pixel-centre convention
    assert np.isnan(np.delete(det, list(centres), axis=0)).all()


def test_body_hue_mask():
    hues = marker_hues(_marker_colors(12))
    palm, grey, pale = (0.1, 0.8, 0.1), (0.8, 0.8, 0.8), (0.537255, 0.407843, 0.690196)
    killed = body_hue_mask(hues, [palm, grey, pale])
    assert killed.sum() == 1 and hues[killed][0] == pytest.approx(1 / 3)     # only the green marker
    assert not body_hue_mask(hues, [grey, pale]).any()                       # unsaturated: harmless


def test_backbone_from_rest_anchored_markers():
    n, T = 3, 20
    rest = np.zeros((1, n, 3))
    rest[0, :, 2] = [0.5, 1.0, 1.5]
    order = [{"finger": 0, "segment": s, "face": f} for s in (1, 2) for f in ("-y", "+y")]
    gt = {"fingers": [{"n_segments": n}], "surface_markers": {"marker_order": order}}
    motion = np.zeros((T, n, 3))
    motion[6:, 1:, 1] = np.linspace(0, 0.1, T - 6)[:, None]               # at rest for the anchor window
    face = {"-y": np.array([0, -0.05, 0.01]), "+y": np.array([0, 0.05, 0.02])}
    m3d = np.stack([rest[0, m["segment"]] + motion[:, m["segment"]] + face[m["face"]] for m in order], 1)
    m3d[3:9, 1] = np.nan                                                    # a briefly hidden marker
    bb = backbone_from_markers(m3d, gt, rest)
    assert np.allclose(bb[:, 0], rest[0] + motion, atol=1e-12)


def test_snr_of_a_noisy_observation():
    rng = np.random.default_rng(2)
    t = np.linspace(0, 6, 600)[:, None]
    oracle = 0.02 * np.sin(2 * np.pi * 3 * t) * np.linspace(0, 1, 5)
    vision = oracle + rng.normal(scale=1e-3, size=oracle.shape)
    vision[::10, 2] = np.nan
    r = axis_snr(oracle, vision)
    assert r["noise"] == pytest.approx(1e-3, rel=0.05)
    assert r["snr"] == pytest.approx(np.std(oracle) / 1e-3, rel=0.05)
    assert r["missing_fraction"] == pytest.approx(60 / 3000)


def _synthetic_marked_recording(path, cameras: dict, T: int = 6):
    """A static one-finger recording with four coloured markers, rendered as 3 x 3 dots."""
    rest = np.zeros((1, 3, 3))
    rest[0, :, 2] = [0.2, 0.6, 1.0]
    order = [{"finger": 0, "segment": s, "face": f} for s in (1, 2) for f in ("-y", "+y")]
    colors = _marker_colors(4)
    xyz = np.array([rest[0, m["segment"]] + [0.0, 0.05 if m["face"] == "+y" else -0.05, 0.0] for m in order])
    for name, cfg in cameras.items():
        cam = Camera.from_config(name, cfg)
        img = np.full((cam.height, cam.width, 3), 40, np.uint8)
        for (u, v), c in zip(cam.project(xyz), colors):
            img[int(v) - 1:int(v) + 2, int(u) - 1:int(u) + 2] = (np.array(c[:3]) * 255).round()
        (path / "frames" / name / "rgb").mkdir(parents=True)
        for t in range(T):
            Image.fromarray(img).save(path / "frames" / name / "rgb" / f"frame_{t:04d}.png")
    np.save(path / "keypoints.npy", np.repeat(rest[None], T, 0).astype(np.float32))
    gt = {"fingers": [{"n_segments": 3, "yaml_file": "X_test.yaml"}],
          "surface_markers": {"marker_order": order, "colors_rgba": colors}}
    (path / "groundtruth.json").write_text(json.dumps(gt))
    rig = [{"name": name, **cfg} for name, cfg in cameras.items()]          # the recording's own rig
    (path / "trajectory.json").write_text(json.dumps({"cameras": rig, "frames": []}))
    return rest


RIG = {"cam0": {**CAM0, "cameraTargetPosition": [0, 0, 0.6], "distance": 3, "pitch": -10,
                "width": 160, "height": 120, "fov": 40},
       "cam1": {**CAM0, "cameraTargetPosition": [0, 0, 0.6], "distance": 3, "pitch": -10, "yaw": 20,
                "width": 160, "height": 120, "fov": 40}}
BODY = {"palm": [0.5, 0.5, 0.5], "designs": {"X_test": [[0.8, 0.8, 0.8]]}}


def test_marker_observation_end_to_end(tmp_path):
    rest = _synthetic_marked_recording(tmp_path, RIG)
    bb, qa = observe_markers(tmp_path, {}, BODY, workers=1)
    assert qa["markers_rest_anchored"] == 4 and qa["backbone_coverage"] == 1.0
    assert np.allclose(bb, rest[None], atol=1e-9)              # static biases cancel at rest


def test_cotracker_front_end_with_a_stub_tracker(tmp_path):
    torch = pytest.importorskip("torch")

    class StubTracker(torch.nn.Module):                        # holds every query point still
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, video, queries):
            T, N = video.shape[1], queries.shape[1]
            return queries[:, None, :, 1:].expand(1, T, N, 2), torch.ones(1, T, N)

    rest = _synthetic_marked_recording(tmp_path, RIG)
    tracks = tmp_path / "tracks"
    seed_markers(tmp_path, {}, tracks)
    track_markers(tmp_path, tracks, StubTracker())
    assert np.load(tracks / "tracks_cam0.npy").shape == (6, 4, 2)
    bb, qa = observe_tracked_markers(tmp_path, tracks, {}, BODY)
    assert qa["cameras"] == ["cam0", "cam1"] and np.allclose(bb, rest[None], atol=1e-6)
