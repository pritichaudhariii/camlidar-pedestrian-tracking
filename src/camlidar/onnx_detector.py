"""YOLOv8 person detector running on ONNX Runtime (CPU).

Pre- and post-processing are written out here instead of delegated to a library so that the
latency of each stage is measurable and the decode is unit-tested without a model file.
The export step is ``camlidar export`` (see export.py); this file only needs onnxruntime and cv2.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import numpy.typing as npt

from camlidar.detector import Detection

F64 = npt.NDArray[np.float64]
PERSON_CLASS_ROW = 4  # rows 0-3 are the box; row 4 is the score of COCO class 0, "person"


def letterbox(
    img: npt.NDArray[np.uint8], size: int
) -> tuple[npt.NDArray[np.uint8], float, int, int]:
    """Resize keeping aspect ratio and pad to a square. Returns (image, scale, left, top)."""
    import cv2

    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = round(h * scale), round(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top : top + nh, left : left + nw] = resized
    return canvas, scale, left, top


def iou_one_to_many(box: F64, boxes: F64) -> F64:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return np.asarray(inter / np.maximum(area + areas - inter, 1e-9), dtype=np.float64)


def nms(boxes: F64, scores: F64, iou_threshold: float) -> list[int]:
    """Greedy non-maximum suppression; returns kept indices, best score first."""
    order = list(np.argsort(-scores))
    keep: list[int] = []
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if not order:
            break
        overlap = iou_one_to_many(boxes[i], boxes[order])
        order = [j for j, o in zip(order, overlap, strict=True) if o <= iou_threshold]
    return keep


def decode(
    pred: npt.NDArray[np.float32],
    scale: float,
    left: int,
    top: int,
    orig_w: int,
    orig_h: int,
    conf: float = 0.3,
    iou: float = 0.5,
) -> list[Detection]:
    """Turn a YOLOv8 output of shape (1, 84, N) into person detections in original pixels."""
    p = pred[0] if pred.ndim == 3 else pred
    scores = p[PERSON_CLASS_ROW].astype(np.float64)
    keep = scores >= conf
    if not keep.any():
        return []
    cx, cy, w, h = (p[i][keep].astype(np.float64) for i in range(4))
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / scale, 0, orig_w)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / scale, 0, orig_h)
    kept_scores = scores[keep]
    return [
        Detection(tuple(float(v) for v in boxes[i]), float(kept_scores[i]))  # type: ignore[arg-type]
        for i in nms(boxes, kept_scores, iou)
    ]


@dataclass
class StageTimes:
    preprocess: float
    inference: float
    postprocess: float

    @property
    def total(self) -> float:
        return self.preprocess + self.inference + self.postprocess


class OnnxPersonDetector:
    def __init__(
        self,
        model_path: str,
        imgsz: int = 640,
        conf: float = 0.3,
        iou: float = 0.5,
        threads: int | None = None,
    ) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session: Any = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.imgsz, self.conf, self.iou = imgsz, conf, iou

    def detect_image(self, bgr: npt.NDArray[np.uint8]) -> tuple[list[Detection], StageTimes]:
        t0 = perf_counter()
        canvas, scale, left, top = letterbox(bgr, self.imgsz)
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        x = np.ascontiguousarray(x)
        t1 = perf_counter()
        (pred,) = self.session.run(None, {self.input_name: x})
        t2 = perf_counter()
        h, w = bgr.shape[:2]
        dets = decode(pred, scale, left, top, w, h, self.conf, self.iou)
        t3 = perf_counter()
        return dets, StageTimes(t1 - t0, t2 - t1, t3 - t2)


def benchmark(
    detector: OnnxPersonDetector, bgr: npt.NDArray[np.uint8], runs: int = 50
) -> dict[str, float]:
    for _ in range(5):  # warm-up
        detector.detect_image(bgr)
    times = [detector.detect_image(bgr)[1] for _ in range(runs)]

    def stat(values: list[float]) -> tuple[float, float]:
        return float(np.median(values)) * 1e3, float(np.percentile(values, 95)) * 1e3

    total = stat([t.total for t in times])
    return {
        "runs": float(runs),
        "total_median_ms": total[0],
        "total_p95_ms": total[1],
        "preprocess_median_ms": stat([t.preprocess for t in times])[0],
        "inference_median_ms": stat([t.inference for t in times])[0],
        "postprocess_median_ms": stat([t.postprocess for t in times])[0],
    }
