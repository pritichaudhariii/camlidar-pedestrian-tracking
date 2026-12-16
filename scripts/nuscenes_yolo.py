"""Fine-tune YOLOv8n on nuScenes pedestrians and export it to ONNX.

2D labels come from projecting the 3D annotations of keyframes into all six cameras. Training
uses the eight mini_train scenes; the two mini_val scenes are only used to report numbers.

    python scripts/nuscenes_yolo.py dataset --nuscenes DATA --work WORK
    python scripts/nuscenes_yolo.py train   --work WORK --epochs 20
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from camlidar.nuscenes import CAMERAS, MINI_TRAIN, MINI_VAL, NuScenes, project_box


def build_dataset(nuscenes_root: Path, work: Path) -> None:
    nusc = NuScenes(nuscenes_root)
    out = work / "dataset"
    if out.exists():
        shutil.rmtree(out)
    for split, scenes in (("train", MINI_TRAIN), ("val", MINI_VAL)):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        n_images = n_boxes = 0
        for scene in scenes:
            for data in nusc.data(scene):
                if data.channel not in CAMERAS or not data.is_key_frame:
                    continue
                lines = []
                for ped in nusc.pedestrians(data.sample_token):
                    if ped.visibility < 2:
                        continue
                    box = project_box(ped.corners(), data)
                    if box is None:
                        continue
                    x1, y1, x2, y2 = box
                    lines.append(
                        f"0 {(x1 + x2) / 2 / data.width:.6f} {(y1 + y2) / 2 / data.height:.6f} "
                        f"{(x2 - x1) / data.width:.6f} {(y2 - y1) / data.height:.6f}"
                    )
                (out / "images" / split / data.path.name).symlink_to(data.path.resolve())
                (out / "labels" / split / data.path.with_suffix(".txt").name).write_text(
                    "\n".join(lines)
                )
                n_images += 1
                n_boxes += len(lines)
        print(f"{split}: {n_images} images, {n_boxes} pedestrian boxes")
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: pedestrian\n"
    )


def train(work: Path, epochs: int, imgsz: int, batch: int, weights: str) -> None:
    from ultralytics import YOLO

    data = str(work / "dataset" / "data.yaml")
    common = {"data": data, "imgsz": imgsz, "batch": batch, "device": "mps", "workers": 2}
    runs = str((work / "runs").resolve())

    before = YOLO(weights).val(classes=[0], project=runs, name="val_coco", exist_ok=True, **common)
    model = YOLO(weights)
    model.train(epochs=epochs, project=runs, name="finetune", exist_ok=True, seed=0, **common)
    best = work / "runs" / "finetune" / "weights" / "best.pt"
    after = YOLO(str(best)).val(project=runs, name="val_finetuned", exist_ok=True, **common)
    onnx = YOLO(str(best)).export(
        format="onnx", imgsz=imgsz, opset=17, simplify=False, dynamic=False
    )

    report = {
        "epochs": epochs,
        "imgsz": imgsz,
        "val_scenes": list(MINI_VAL),
        "coco_pretrained": {"map50": float(before.box.map50), "map50_95": float(before.box.map)},
        "finetuned": {"map50": float(after.box.map50), "map50_95": float(after.box.map)},
        "onnx": str(onnx),
    }
    (work / "detector_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["dataset", "train"])
    parser.add_argument("--nuscenes", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--weights", default="models/yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.command == "dataset":
        build_dataset(args.nuscenes, args.work)
    else:
        train(args.work, args.epochs, args.imgsz, args.batch, args.weights)


if __name__ == "__main__":
    main()
