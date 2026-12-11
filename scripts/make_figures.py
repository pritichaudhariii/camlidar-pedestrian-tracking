"""Render the README figures from the repo's own code.

    python scripts/make_figures.py            # writes docs/img/*

Outputs (all produced by running the pipeline; nothing is drawn by hand):
  tracking.gif      bird's-eye view of one SIMULATED scene: lidar returns, ground truth, tracks
  fusion_overlay.png  SIMULATED camera frame: projected lidar points, detection boxes, fused range
  yolo_bus.jpg      the real YOLOv8n ONNX detector on a real photo (needs models/ and assets/)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from camlidar._tracker import BevTracker
from camlidar.detector import SimulatedDetector
from camlidar.fusion import fuse
from camlidar.pipeline import TrackerConfig
from camlidar.sim import generate_scene

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"
SEED = 3
PALETTE = [
    (60, 76, 231),
    (113, 204, 46),
    (219, 152, 52),
    (15, 196, 241),
    (182, 89, 155),
    (156, 188, 26),
    (34, 126, 230),
    (199, 195, 189),
]


def _colour(track_id: int) -> tuple[int, int, int]:
    return PALETTE[track_id % len(PALETTE)]


def _run(seed: int):  # type: ignore[no-untyped-def]
    """Step the pipeline manually so each frame keeps its boxes and fused positions."""
    scene = generate_scene(seed)
    detector = SimulatedDetector(seed)
    tc = TrackerConfig()
    tracker = BevTracker(
        scene.config.dt,
        tc.gate,
        tc.max_age,
        tc.min_hits,
        tc.accel_std,
        tc.meas_std,
        tc.init_vel_std,
    )
    steps = []
    for frame in scene.frames:
        dets = detector.detect(frame, scene.camera)
        boxes = np.array([d.box for d in dets], dtype=np.float64).reshape(-1, 4)
        fused = fuse(frame.points, scene.camera, boxes, scene.config.ground_z)
        meas = np.array([f.position[:2] for f in fused if f is not None], dtype=np.float64)
        tracks = tracker.update(meas.reshape(-1, 2))
        steps.append((frame, dets, fused, meas, tracks))
    return scene, steps


# ---- bird's-eye view -------------------------------------------------------------------------
PX = 18  # pixels per metre
W, H = 860, 520
X0 = 24


def _to_px(x: float, y: float) -> tuple[int, int]:
    return int(X0 + x * PX), int(H / 2 - y * PX)


def _bev(scene, steps, k: int, trails) -> np.ndarray:  # type: ignore[no-untyped-def]
    frame, _dets, _fused, meas, tracks = steps[k]
    img = np.full((H, W, 3), 24, dtype=np.uint8)
    for x in range(0, 46, 5):  # grid
        cv2.line(img, _to_px(x, -14.5), _to_px(x, 14.5), (44, 44, 44), 1)
        cv2.putText(img, f"{x} m", (_to_px(x, -14.5)[0] - 12, H - 6), 0, 0.38, (120, 120, 120), 1)
    half = np.degrees(np.arctan2(scene.camera.width / 2, scene.camera.fx))
    for sign in (-1, 1):  # camera field of view
        end = (45.0, 45.0 * np.tan(np.radians(half)) * sign)
        cv2.line(img, _to_px(0, 0), _to_px(*end), (90, 70, 40), 1)
    pts = frame.points[frame.points[:, 2] > scene.config.ground_z + 0.25]
    for x, y, _z in pts:
        if 0 < x < 45 and abs(y) < 14.5:
            cv2.circle(img, _to_px(x, y), 1, (150, 150, 150), -1)
    cv2.drawMarker(img, _to_px(0, 0), (255, 255, 255), cv2.MARKER_DIAMOND, 12, 2)
    for i in np.flatnonzero(frame.gt_visible):  # ground truth
        cv2.circle(img, _to_px(*frame.gt_xy[i]), int(0.45 * PX), (90, 200, 90), 1)
    for tid, pts_trail in trails.items():  # track trails
        for a, b in zip(pts_trail[:-1], pts_trail[1:], strict=False):
            cv2.line(img, _to_px(*a), _to_px(*b), _colour(tid), 1)
    for tid, x, y, _vx, _vy in tracks:
        c = _to_px(x, y)
        cv2.circle(img, c, 5, _colour(int(tid)), -1)
        cv2.putText(img, f"#{int(tid)}", (c[0] + 7, c[1] - 7), 0, 0.45, _colour(int(tid)), 1)
    for x, y in meas:  # fused measurements fed to the tracker
        cv2.drawMarker(img, _to_px(x, y), (255, 255, 255), cv2.MARKER_CROSS, 8, 1)
    cv2.putText(
        img,
        f"SIMULATED scene (seed {SEED}), bird's-eye view, frame {k:3d}",
        (12, 20),
        0,
        0.5,
        (230, 230, 230),
        1,
    )
    legend = [
        ("lidar returns (ground removed)", (150, 150, 150)),
        ("ground truth", (90, 200, 90)),
        ("track (id)", (60, 76, 231)),
        ("fused measurement", (255, 255, 255)),
    ]
    for j, (text, col) in enumerate(legend):
        cv2.putText(img, text, (12, 42 + 16 * j), 0, 0.4, col, 1)
    return img


def make_gif(scene, steps) -> None:  # type: ignore[no-untyped-def]
    frames = []
    trails: dict[int, list[tuple[float, float]]] = {}
    for k, (_f, _d, _fu, _m, tracks) in enumerate(steps):
        for tid, x, y, _vx, _vy in tracks:
            trails.setdefault(int(tid), []).append((float(x), float(y)))
            trails[int(tid)] = trails[int(tid)][-25:]
        img = _bev(scene, steps, k, trails)
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        frames.append(pil.convert("P", palette=Image.Palette.ADAPTIVE, colors=64))
    frames[0].save(
        OUT / "tracking.gif",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
        optimize=True,
    )


# ---- camera overlay --------------------------------------------------------------------------
def make_overlay(scene, steps, k: int = 40) -> None:  # type: ignore[no-untyped-def]
    frame, dets, fused, _meas, _tracks = steps[k]
    cam = scene.camera
    s = 0.6
    img = np.full((int(cam.height * s), int(cam.width * s), 3), 30, dtype=np.uint8)
    cv2.line(img, (0, int(cam.cy * s)), (img.shape[1], int(cam.cy * s)), (50, 50, 50), 1)
    pts = frame.points[frame.points[:, 2] > scene.config.ground_z + 0.25]
    uv, depth = cam.project(pts)
    ok = (
        (depth > 1.0)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < cam.width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < cam.height)
    )
    d = np.clip((depth[ok] - 5.0) / 40.0, 0, 1)
    cols = cv2.applyColorMap((d * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO)
    for (u, v), c in zip(uv[ok], cols.reshape(-1, 3), strict=True):
        cv2.circle(img, (int(u * s), int(v * s)), 2, tuple(int(x) for x in c), -1)
    for i in np.flatnonzero(frame.gt_visible):  # ground-truth boxes
        x1, y1, x2, y2 = (frame.gt_boxes[i] * s).astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), (90, 200, 90), 1)
    for det, fu in zip(dets, fused, strict=True):
        x1, y1, x2, y2 = (int(v * s) for v in det.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 200, 0), 2)
        label = f"{det.score:.2f}" + (f"  {fu.position[0]:.1f} m" if fu else "  no fusion")
        cv2.putText(img, label, (x1, max(12, y1 - 5)), 0, 0.45, (255, 200, 0), 1)
    cv2.putText(
        img,
        f"SIMULATED camera frame {k}: lidar returns coloured by depth (near=blue, far=red)",
        (10, 18),
        0,
        0.5,
        (230, 230, 230),
        1,
    )
    cv2.putText(
        img,
        "green = ground-truth box   cyan = detection (score, fused forward range)",
        (10, 38),
        0,
        0.5,
        (230, 230, 230),
        1,
    )
    cv2.imwrite(str(OUT / "fusion_overlay.png"), img)


# ---- real detector on a real photo -----------------------------------------------------------
def make_yolo() -> None:
    model, image = ROOT / "models" / "yolov8n.onnx", ROOT / "assets" / "bus.jpg"
    if not (model.exists() and image.exists()):
        print("skip yolo_bus.jpg: run `make export` and `make assets` first")
        return
    from camlidar.onnx_detector import OnnxPersonDetector

    bgr = cv2.imread(str(image))
    dets, times = OnnxPersonDetector(str(model)).detect_image(bgr)
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (255, 200, 0), 3)
        cv2.putText(bgr, f"person {d.score:.2f}", (x1, max(20, y1 - 8)), 0, 0.8, (255, 200, 0), 2)
    cv2.imwrite(str(OUT / "yolo_bus.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"yolo_bus.jpg: {len(dets)} persons, {times.total * 1e3:.1f} ms (CPU, one run)")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scene, steps = _run(SEED)
    make_gif(scene, steps)
    make_overlay(scene, steps)
    make_yolo()
    print("wrote", ", ".join(sorted(p.name for p in OUT.iterdir())))


if __name__ == "__main__":
    main()
