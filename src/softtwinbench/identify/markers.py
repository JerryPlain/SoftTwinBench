"""Classic vision front-end: coloured surface markers -> 3D backbone keypoints.

Recordings rendered with surface markers carry small spheres of distinct hue on the
finger side faces. A plain per-frame colour detector then recovers every marker's pixel
position with no tracking state and therefore no drift:

1. detect      saturated pixels are assigned to the nearest marker hue; a marker's pixel
               position is the mean of its pixels within ``SPREAD_MAX`` px of their median,
               which ignores stray pixels of the same hue elsewhere in the image;
2. body mask   markers whose hue collides with a saturated body colour (finger shells,
               palm) are dropped: the body floods their hue bin and the median locks onto
               it. A dropped marker degrades gracefully, the segment keeps its partner face;
3. triangulate every marker seen by at least two side cameras (weighted rays);
4. backbone    node = marker minus its rest offset, averaged over the markers of the
               segment. The offset is measured over the first ``REST_WINDOW`` frames (the
               chirp starts at rest) against the design rest pose, which cancels every
               static bias (sphere surface vs centre, face offset) at once.

The same triangulation and backbone recovery serve the CoTracker front-end, which only
replaces the per-frame detection by point tracking (:mod:`softtwinbench.identify.cotracker`).
"""
from __future__ import annotations

import colorsys
import json
import os
import warnings
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from .cameras import Camera, rig_cameras, triangulate
from .dataset import finger_design, finger_segments

S_MIN, V_MIN = 0.55, 0.35      # saturation / value gates of a marker pixel
SPREAD_MAX = 2.5               # px: radius of a marker's core pixels
REST_WINDOW = 5                # frames that anchor the per-marker rest offset


def rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised RGB in [0, 1] -> hue, saturation, value planes (hue in [0, 1))."""
    mx, mn = rgb.max(-1), rgb.min(-1)
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    d = np.maximum(mx - mn, 1e-9)
    h = np.zeros_like(mx)
    m = mx == r
    h[m] = ((g - b)[m] / d[m]) % 6
    m = mx == g
    h[m] = (b - r)[m] / d[m] + 2
    m = mx == b
    h[m] = (r - g)[m] / d[m] + 4
    return h / 6.0, s, mx


def marker_hues(colors_rgba) -> np.ndarray:
    return np.array([colorsys.rgb_to_hsv(*c[:3])[0] for c in colors_rgba])


def _hue_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dh = np.abs(a[:, None] - b[None, :])
    return np.minimum(dh, 1 - dh)


def _nearest_hue(h: np.ndarray, hues: np.ndarray, chunk: int = 1 << 16) -> tuple[np.ndarray, np.ndarray]:
    """Index of and distance to the nearest marker hue, in chunks of pixels to bound memory."""
    idx, dist = np.empty(len(h), np.intp), np.empty(len(h))
    for i in range(0, len(h), chunk):
        dh = _hue_distance(h[i:i + chunk], hues)
        idx[i:i + chunk] = dh.argmin(1)
        dist[i:i + chunk] = dh[np.arange(len(dh)), idx[i:i + chunk]]
    return idx, dist


def detect_markers(rgb: np.ndarray, hues: np.ndarray) -> np.ndarray:
    """``(H, W, 3)`` uint8 image -> ``(n_markers, 2)`` pixel centres (NaN = not seen)."""
    rgb = np.asarray(rgb)
    out = np.full((len(hues), 2), np.nan)
    h, s, v = rgb_to_hsv(rgb / 255.0)
    ys, xs = np.nonzero((s > S_MIN) & (v > V_MIN))
    idx, dist = _nearest_hue(h[ys, xs], hues)
    ok = dist < 0.5 / len(hues)                                   # half the hue spacing
    ys, xs, idx = ys[ok], xs[ok], idx[ok]
    for k in range(len(hues)):
        sel = idx == k
        if sel.sum() < 2:
            continue
        px = np.stack([xs[sel], ys[sel]], 1).astype(float)
        core = np.linalg.norm(px - np.median(px, 0), axis=1) <= SPREAD_MAX
        if core.sum() < 2 or px[core].std(0).max() > SPREAD_MAX:
            continue
        out[k] = px[core].mean(0) + 0.5                          # pixel-centre convention
    return out


def body_hue_mask(hues: np.ndarray, body_colors) -> np.ndarray:
    """Markers whose hue lies within the detector's hue gate of a saturated body colour.

    The gate is widened by 20 % over the detector's own half spacing to cover 8-bit hue
    quantisation spill from body pixels into the neighbouring bin.
    """
    body = [colorsys.rgb_to_hsv(*c[:3]) for c in {tuple(c[:3]) for c in body_colors}]
    body_hues = np.array([h for h, s, v in body if s > S_MIN and v > V_MIN])
    if body_hues.size == 0:
        return np.zeros(len(hues), bool)
    return _hue_distance(np.asarray(hues), body_hues).min(1) < 0.6 / len(hues)


def backbone_from_markers(m3d: np.ndarray, gt: dict, rest: np.ndarray) -> np.ndarray:
    """Marker positions ``(T, n_markers, 3)`` -> backbone ``(T, F, N_max, 3)`` (NaN-padded).

    ``rest`` is the design rest pose ``(F, N_max, 3)``; node 0 (the clamped base) is static.
    """
    order = gt["surface_markers"]["marker_order"]
    n_seg = [finger_segments(gt, f) for f in gt["fingers"]]
    off = np.full((len(order), 3), np.nan)
    for k, mk in enumerate(order):
        r = m3d[:REST_WINDOW, k]
        good = np.isfinite(r[:, 0])
        if good.any():
            off[k] = np.median(r[good], 0) - rest[mk["finger"], mk["segment"]]
    bb = np.full((m3d.shape[0], len(n_seg), max(n_seg), 3), np.nan)
    for f, n in enumerate(n_seg):
        bb[:, f, 0] = rest[f, 0]
        for s in range(1, n):
            ids = [k for k, mk in enumerate(order) if mk["finger"] == f and mk["segment"] == s
                   and np.isfinite(off[k, 0])]
            if ids:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN frames
                    bb[:, f, s] = np.nanmean(np.stack([m3d[:, k] - off[k] for k in ids]), 0)
    return bb


def observation_qa(bb: np.ndarray, m3d: np.ndarray, killed, order) -> dict:
    """Coverage numbers of a marker observation."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        anchored = int(np.isfinite(np.nanmean(m3d[:REST_WINDOW], axis=0)[:, 0]).sum())
    return dict(T=int(bb.shape[0]), n_markers=int(m3d.shape[1]), markers_rest_anchored=anchored,
                markers_triangulated=int(np.isfinite(m3d[..., 0]).sum()),
                backbone_coverage=float(np.isfinite(bb[:, :, 1:, 0]).mean()),
                markers_masked_body_hue=[dict(order[k]) for k in np.nonzero(killed)[0]])


def camera_calibration(path: Path, catalogue: dict) -> dict:
    """``{camera: config}`` of a recording's rig.

    Recordings store their rig in ``trajectory.json``; older ones store only the camera count,
    and ``catalogue`` (from the identification config) supplies the calibration.
    """
    rig = json.loads((Path(path) / "trajectory.json").read_text()).get("cameras")
    return {c["name"]: c for c in rig} if isinstance(rig, list) else catalogue


def recording_cameras(path: Path, catalogue: dict, exclude=()) -> dict[str, Camera]:
    """The calibrated cameras a recording was rendered with (``frames/<cam>``), minus ``exclude``."""
    names = [d.name for d in (Path(path) / "frames").iterdir() if d.is_dir() and d.name not in exclude]
    return rig_cameras(camera_calibration(path, catalogue), names)


def body_colors_of(gt: dict, colors: dict) -> list:
    """Body material colours of a recording: the palm plus each finger design."""
    designs = {finger_design(gt, f) for f in gt["fingers"]}
    unknown = designs - set(colors["designs"])
    if unknown:
        raise KeyError(f"no body colours for finger design(s) {sorted(unknown)}")
    return [colors["palm"], *[c for d in sorted(designs) for c in colors["designs"][d]]]


def _detect_frame(t: int, frame_dirs: dict, hues: np.ndarray) -> tuple[int, dict]:
    return t, {c: detect_markers(np.asarray(Image.open(Path(d) / f"frame_{t:04d}.png").convert("RGB")), hues)
               for c, d in frame_dirs.items()}


def observe_markers(path, catalogue: dict, body_colors: dict, exclude=("cam_top",),
                    workers: int = 0) -> tuple[np.ndarray, dict]:
    """Colour-marker observation of one recording -> backbone ``(T, F, N_max, 3)`` and QA."""
    path = Path(path)
    gt = json.loads((path / "groundtruth.json").read_text())
    sm = gt.get("surface_markers")
    if not sm:
        raise ValueError(f"{path.name}: rendered without surface markers")
    hues = marker_hues(sm["colors_rgba"])
    cams = recording_cameras(path, catalogue, exclude)
    frame_dirs = {c: str(path / "frames" / c / "rgb") for c in cams}
    T = min(len(list(Path(d).glob("frame_*.png"))) for d in frame_dirs.values())

    uv = {c: np.full((T, len(hues), 2), np.nan) for c in cams}
    work = partial(_detect_frame, frame_dirs=frame_dirs, hues=hues)
    workers = workers or min(16, os.cpu_count() or 1)
    if workers > 1:
        with Pool(workers) as pool:
            results = list(pool.imap_unordered(work, range(T), chunksize=8))
    else:
        results = [work(t) for t in range(T)]
    for t, det in results:
        for c in cams:
            uv[c][t] = det[c]

    m3d = triangulate(uv, cams)
    killed = body_hue_mask(hues, body_colors_of(gt, body_colors))
    m3d[:, killed] = np.nan
    bb = backbone_from_markers(m3d, gt, np.load(path / "keypoints.npy")[0])
    qa = dict(recording=path.name, source="colour detection", cameras=sorted(cams),
              **observation_qa(bb, m3d, killed, sm["marker_order"]))
    return bb, qa
