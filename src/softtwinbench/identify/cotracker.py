"""Foundation-model vision front-end: CoTracker3 point tracking of the surface markers.

The classic front-end detects every marker independently in every frame. This one starts
from the same information -- the frame-0 colour detections, per camera -- and lets the
CoTracker3 point tracker (offline model, whole clip in one pass) carry each marker through
the video. The 2D tracks then go through the classic front-end's triangulation, body-hue
mask and rest-anchored backbone recovery, so the two channels differ only in how pixels
are found.

Seeding and triangulation run on the CPU. Tracking needs a GPU, PyTorch and the
``cotracker`` package (https://github.com/facebookresearch/co-tracker, not vendored); both
are imported lazily. Tracks are cached per camera as ``seeds_<cam>.npy`` ``(N, 3)``
``(t, x, y)``, ``seeds_ids_<cam>.npy`` ``(N,)`` marker indices, ``tracks_<cam>.npy``
``(T, N, 2)`` pixels and ``vis_<cam>.npy`` ``(T, N)`` visibility.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .cameras import rig_cameras, triangulate
from .markers import (
    backbone_from_markers,
    body_colors_of,
    body_hue_mask,
    camera_calibration,
    detect_markers,
    marker_hues,
    observation_qa,
    recording_cameras,
)

VISIBILITY_MIN = 0.5


def _frames(path: Path, cam: str) -> list[Path]:
    return sorted((path / "frames" / cam / "rgb").glob("frame_*.png"))


def seed_markers(path, catalogue: dict, out: Path, exclude=("cam_top",)) -> None:
    """Frame-0 marker detections per camera -> CoTracker queries (CPU)."""
    path, out = Path(path), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    gt = json.loads((path / "groundtruth.json").read_text())
    hues = marker_hues(gt["surface_markers"]["colors_rgba"])
    for cam in recording_cameras(path, catalogue, exclude):
        det = detect_markers(np.asarray(Image.open(_frames(path, cam)[0]).convert("RGB")), hues)
        ids = np.nonzero(np.isfinite(det[:, 0]))[0]
        q = np.zeros((len(ids), 3), np.float32)
        q[:, 1:] = det[ids]
        np.save(out / f"seeds_{cam}.npy", q)
        np.save(out / f"seeds_ids_{cam}.npy", ids.astype(np.int64))


def load_tracker(checkpoint: str | None = None, fmaps_chunk: int = 0):
    """CoTracker3 offline predictor (GPU if available).

    ``checkpoint`` is a local ``scaled_offline.pth``; without it the model comes from
    ``torch.hub``. ``fmaps_chunk`` batches only the feature extractor (tracks unchanged) to
    cap GPU memory on long or high-resolution clips.
    """
    import functools

    import torch

    if checkpoint:
        from cotracker.predictor import CoTrackerPredictor
        model = CoTrackerPredictor(checkpoint=checkpoint, offline=True)
    else:
        model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline")
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    if fmaps_chunk:
        model.model.forward = functools.partial(model.model.forward, fmaps_chunk_size=fmaps_chunk)
    return model


def track_markers(path, tracks_dir: Path, model, amp: str = "off") -> None:
    """Track the seeded markers of every seeded camera through the whole clip (GPU).

    ``amp`` = ``fp16`` / ``bf16`` halves the memory of video and feature maps; close-up
    1280 x 960 clips need it (with ``fmaps_chunk``) to fit a 48 GB card.
    """
    import torch

    dtype = {"off": None, "fp16": torch.float16, "bf16": torch.bfloat16}[amp]
    device = next(model.parameters()).device
    path, tracks_dir = Path(path), Path(tracks_dir)
    for seeds_file in sorted(tracks_dir.glob("seeds_*.npy")):
        cam = seeds_file.stem[len("seeds_"):]
        if cam.startswith("ids_"):
            continue
        frames = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in _frames(path, cam)])
        video = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].to(device, dtype or torch.float32)
        queries = torch.from_numpy(np.load(seeds_file))[None].to(device)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
            tracks, vis = model(video, queries=queries)
        np.save(tracks_dir / f"tracks_{cam}.npy", tracks[0].float().cpu().numpy())
        np.save(tracks_dir / f"vis_{cam}.npy", vis[0].float().cpu().numpy().reshape(len(frames), -1))


def tracked_pixels(tracks_dir: Path, n_markers: int, visibility_min: float = VISIBILITY_MIN) -> dict:
    """Cached tracks -> ``{cam: (T, n_markers, 2)}`` pixels, NaN where unseeded or occluded."""
    uv = {}
    for f in sorted(Path(tracks_dir).glob("tracks_*.npy")):
        cam = f.stem[len("tracks_"):]
        tr = np.load(f)
        vis = np.load(f.with_name(f"vis_{cam}.npy"))
        ids = np.load(f.with_name(f"seeds_ids_{cam}.npy"))
        px = np.full((tr.shape[0], n_markers, 2), np.nan)
        px[:, ids] = np.where((vis >= visibility_min)[..., None], tr, np.nan)
        uv[cam] = px
    if not uv:
        raise FileNotFoundError(f"no CoTracker tracks in {tracks_dir}: track on a GPU first "
                                "(scripts/track_markers_cotracker.py)")
    T = min(p.shape[0] for p in uv.values())
    return {c: p[:T] for c, p in uv.items()}


def observe_tracked_markers(path, tracks_dir: Path, catalogue: dict, body_colors: dict,
                            visibility_min: float = VISIBILITY_MIN) -> tuple[np.ndarray, dict]:
    """Cached CoTracker marker tracks -> backbone ``(T, F, N_max, 3)`` and QA (CPU)."""
    path = Path(path)
    gt = json.loads((path / "groundtruth.json").read_text())
    sm = gt["surface_markers"]
    uv = tracked_pixels(tracks_dir, len(sm["marker_order"]), visibility_min)
    cams = rig_cameras(camera_calibration(path, catalogue), uv)
    m3d = triangulate(uv, cams)
    killed = body_hue_mask(marker_hues(sm["colors_rgba"]), body_colors_of(gt, body_colors))
    m3d[:, killed] = np.nan
    bb = backbone_from_markers(m3d, gt, np.load(path / "keypoints.npy")[0])
    qa = dict(recording=path.name, source="CoTracker3 marker tracks", visibility_min=visibility_min,
              cameras=sorted(cams), **observation_qa(bb, m3d, killed, sm["marker_order"]))
    return bb, qa
