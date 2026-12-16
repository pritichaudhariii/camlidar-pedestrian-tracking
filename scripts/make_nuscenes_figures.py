"""Draw the ROS2 pipeline's recorded tracks on the nuScenes front camera: a GIF and a still.

python scripts/make_nuscenes_figures.py --nuscenes DATA --scene scene-0103 --tracks t.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from camlidar.nuscenes import NuScenes, SensorData

CREDIT = "nuScenes (c) Motional, CC BY-NC-SA 4.0"
COLOURS = [(86, 180, 233), (230, 159, 0), (0, 158, 115), (240, 228, 66), (204, 121, 167),
           (213, 94, 0), (0, 114, 178), (150, 220, 80)]  # fmt: skip


def draw(camera: SensorData, rows: list[list[float]]) -> np.ndarray:
    image = cv2.imread(str(camera.path))
    assert camera.intrinsic is not None
    rot, pos = camera.sensor_to_map[:3, :3], camera.sensor_to_map[:3, 3]
    for row in rows:
        track, x, y = int(row[0]), row[1], row[2]
        corners = np.array(
            [[x + dx, y + dy, z] for dx in (-0.3, 0.3) for dy in (-0.3, 0.3) for z in (0, 1.75)]
        )
        cam = (corners - pos) @ rot
        if np.any(cam[:, 2] < 1.0):
            continue
        uv = cam @ camera.intrinsic.T
        uv = uv[:, :2] / uv[:, 2:]
        x1, y1 = uv.min(axis=0).astype(int)
        x2, y2 = uv.max(axis=0).astype(int)
        if x2 < 0 or x1 > camera.width:
            continue
        colour = COLOURS[track % len(COLOURS)][::-1]
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 3)
        distance = np.hypot(x - camera.ego_to_map[0, 3], y - camera.ego_to_map[1, 3])
        label = f"#{track} {distance:.0f}m"
        cv2.putText(image, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 0), 5, cv2.LINE_AA)  # fmt: skip
        cv2.putText(image, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    colour, 2, cv2.LINE_AA)  # fmt: skip
    cv2.putText(image, CREDIT, (12, camera.height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)  # fmt: skip
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nuscenes", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("docs/img"))
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--every", type=int, default=3)
    parser.add_argument("--frames", type=int, default=50)
    args = parser.parse_args()

    tracks = {}
    for line in args.tracks.read_text().splitlines():
        record = json.loads(line)
        if record["topic"] == "tracks":
            tracks[record["t"]] = record["rows"]
    cameras = NuScenes(args.nuscenes).data(args.scene, "CAM_FRONT")[:: args.every]
    rows = [tracks.get(c.timestamp_us * 1000, []) for c in cameras]
    # the busiest stretch of the scene
    counts = np.array([len(r) for r in rows])
    n = min(args.frames, len(cameras))
    start = int(np.argmax(np.convolve(counts, np.ones(n), mode="valid")))

    frames = []
    for camera, found in zip(cameras[start : start + n], rows[start : start + n], strict=True):
        image = draw(camera, found)
        height = round(image.shape[0] * args.width / image.shape[1])
        small = cv2.resize(image, (args.width, height), interpolation=cv2.INTER_AREA)
        frames.append(Image.fromarray(small[:, :, ::-1]).quantize(colors=128))
    args.out.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.out / "nuscenes_tracks.gif",
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 * args.every / 12),
        loop=0,
        optimize=True,
    )
    best = int(np.argmax(counts))
    still = cv2.resize(draw(cameras[best], rows[best]), (1200, 675), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(args.out / "nuscenes_still.jpg"), still, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"wrote {n} GIF frames and a still to {args.out}")


if __name__ == "__main__":
    main()
