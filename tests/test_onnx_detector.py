from pathlib import Path

import numpy as np
import pytest

from camlidar.onnx_detector import decode, iou_one_to_many, letterbox, nms

ROOT = Path(__file__).resolve().parent.parent


def _pred(rows: list[tuple[float, float, float, float, float]]) -> np.ndarray:
    """A YOLOv8-shaped output (1, 84, N): cx, cy, w, h, person score, then 79 other classes."""
    out = np.zeros((1, 84, len(rows)), dtype=np.float32)
    for i, (cx, cy, w, h, s) in enumerate(rows):
        out[0, :5, i] = (cx, cy, w, h, s)
    return out


def test_iou_and_nms() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float)
    assert iou_one_to_many(boxes[0], boxes[:1])[0] == pytest.approx(1.0)
    assert 0.6 < iou_one_to_many(boxes[0], boxes[1:2])[0] < 0.7
    assert nms(boxes, np.array([0.6, 0.9, 0.8]), 0.5) == [1, 2]  # the weaker overlap is dropped


def test_decode_undoes_the_letterbox_and_applies_threshold_and_nms() -> None:
    # Original 200 x 100 image letterboxed to 640: scale 3.2, top pad 160, no left pad.
    pred = _pred(
        [
            (320.0, 320.0, 64.0, 128.0, 0.9),  # person
            (322.0, 322.0, 64.0, 128.0, 0.8),  # near-duplicate: suppressed
            (100.0, 300.0, 30.0, 60.0, 0.1),  # below confidence
        ]
    )
    dets = decode(pred, scale=3.2, left=0, top=160, orig_w=200, orig_h=100, conf=0.3, iou=0.5)
    assert len(dets) == 1
    x1, y1, x2, y2 = dets[0].box
    assert (x1, x2) == pytest.approx((90.0, 110.0))  # (320 +- 32) / 3.2
    assert (y1, y2) == pytest.approx((30.0, 70.0))  # ((320 +- 64) - 160) / 3.2
    assert dets[0].score == pytest.approx(0.9)


def test_decode_with_no_person_is_empty() -> None:
    assert decode(_pred([(10, 10, 5, 5, 0.01)]), 1.0, 0, 0, 100, 100) == []


def test_letterbox_geometry() -> None:
    pytest.importorskip("cv2")
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    canvas, scale, left, top = letterbox(img, 640)
    assert canvas.shape == (640, 640, 3)
    assert (scale, left, top) == (3.2, 0, 160)


@pytest.mark.skipif(
    not (ROOT / "models" / "yolov8n.onnx").exists() or not (ROOT / "assets" / "bus.jpg").exists(),
    reason="run `make export` and `make assets` first",
)
def test_real_model_finds_the_people_in_the_sample_image() -> None:
    import cv2

    from camlidar.onnx_detector import OnnxPersonDetector

    det = OnnxPersonDetector(str(ROOT / "models" / "yolov8n.onnx"))
    dets, times = det.detect_image(cv2.imread(str(ROOT / "assets" / "bus.jpg")))
    assert 3 <= len(dets) <= 6
    assert all(d.score >= 0.3 for d in dets)
    assert times.total > 0
