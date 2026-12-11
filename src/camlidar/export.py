"""Export a YOLOv8 checkpoint to ONNX (needs the `export` extra: ultralytics + onnx)."""

from __future__ import annotations

from pathlib import Path


def export_onnx(
    weights: str = "yolov8n.pt", out_dir: Path = Path("models"), imgsz: int = 640
) -> Path:
    """Download (if needed) and export `weights`. Static 1x3xHxW input, opset 17, FP32."""
    from ultralytics import YOLO  # type: ignore[attr-defined,unused-ignore]

    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(out_dir / weights))
    exported = model.export(format="onnx", imgsz=imgsz, opset=17, simplify=False, dynamic=False)
    return Path(str(exported))
