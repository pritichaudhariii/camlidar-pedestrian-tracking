# camlidar: camera-lidar pedestrian tracking

[![CI](https://github.com/pritichaudhariii/camlidar-pedestrian-tracking/actions/workflows/ci.yml/badge.svg)](https://github.com/pritichaudhariii/camlidar-pedestrian-tracking/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![C++](https://img.shields.io/badge/C%2B%2B-17-informational)
![License](https://img.shields.io/badge/license-MIT-green)

A small, tested perception pipeline: a 2D person detection is lifted to a 3D position using the lidar
points in its image frustum, and a C++ Kalman tracker with Hungarian association turns those positions
into persistent tracks. Around it: a replay regression gate that runs in CI, and Prometheus telemetry
with a confidence-drift alert.

> **All camera-lidar data in this repo is simulated.** No real sensor logs, no nuScenes, no ROS2 node,
> no fine-tuning, and nothing has been run on a Jetson or with TensorRT. The 2D detections used for
> tracking come from a *simulated* detector with realistic failure modes, not a neural network. A real
> YOLOv8n person detector (ONNX, CPU) is included and runs on an image. Details in
> [What this does and does not do](#what-this-does-and-does-not-do).

```mermaid
flowchart LR
    S[Simulated scene<br/>camera + lidar + truth] --> D[2D person boxes<br/>SimulatedDetector]
    S --> L[Lidar points]
    D --> F[Frustum fusion<br/>drop ground, depth clusters]
    L --> F
    F -->|x, y per box| T[C++ tracker<br/>Kalman + Mahalanobis gate<br/>+ Hungarian]
    T --> M[CLEAR-MOT metrics]
    M --> G[Replay gate<br/>vs committed baseline]
    D --> P[Prometheus telemetry<br/>latency, confidence, PSI drift]
    Y[YOLOv8n ONNX<br/>onnxruntime CPU] -.->|runs on images only| D
```

## What is measured

Everything below was produced by commands in this repo on an Apple M2 (CPU only) and is reproducible
with the commands shown. Simulated data: numbers describe this simulator, not real roads.

**Replay suites** (`camlidar replay`): 8 fixed scenes of 100 frames at 10 Hz, 6 pedestrians, 3 parked
boxes and a back wall, 4,364 pedestrian-frames in camera view. `degraded` raises the simulated
detector's miss and false-positive rates and lowers its confidence (a stand-in for night or rain).

| suite | MOTA | MOTP (m) | id switches | misses | false positives | fusion error median / p90 (m) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| nominal | 0.473 | 0.231 | 107 | 1,685 | 509 | 0.227 / 4.47 |
| degraded | 0.351 | 0.226 | 117 | 2,413 | 301 | 0.226 / 3.85 |

MOTA is moderate on purpose: half the pedestrians are beyond 17 m where a lidar gives them only a few
returns, pedestrians occlude each other, and the detector misses and hallucinates. I did not tune the
simulator to make this number look better.

**Where it fails.** The 90th-percentile fusion error (4.5 m) against a 0.23 m median says a minority of
detections are fused to the wrong object. The two causes are a *nearer pedestrian* whose box overlaps the
box being fused, and a *parked vehicle in front* of a far pedestrian: the nearest depth cluster in the
frustum is then the wrong object. Both are covered by a test that pins the behaviour
(`test_a_closer_object_in_the_frustum_wins`).

**Nearest-cluster vs median depth.** On the full simulation they are indistinguishable
(`camlidar demo`: nominal MOTA 0.473 vs 0.477, degraded 0.351 vs 0.354). The reason is the simulator's
occlusion model, which hides background points behind each pedestrian's silhouette, so there is little
background inside the box to pull a median. The reason to keep clustering is shown by a constructed unit
test (10 pedestrian returns in front of 60 wall returns): nearest-cluster returns 12 m, the median
returns the wall at 40 m (`test_nearest_cluster_ignores_background_that_outnumbers_the_pedestrian`).
So it is a robustness choice that this simulation does not reward, not a measured accuracy gain.

**Fusion sweep** (`python scripts/sweep.py`, nominal suite, seeds 1-4). Defaults are shrink 0.8,
min points 3, nearest.

| box shrink | min points | mode | MOTA | id sw | misses | FP | fusion err median (m) | p90 (m) |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6 | 2 | nearest | 0.381 | 54 | 937 | 300 | 0.240 | 5.68 |
| 0.6 | 2 | median | 0.402 | 44 | 928 | 274 | 0.240 | 5.13 |
| 0.6 | 3 | nearest | 0.315 | 46 | 1113 | 269 | 0.240 | 5.67 |
| 0.6 | 3 | median | 0.333 | 37 | 1101 | 253 | 0.240 | 5.22 |
| 0.8 | 2 | nearest | 0.452 | 60 | 783 | 299 | 0.228 | 5.40 |
| 0.8 | 2 | median | 0.456 | 70 | 776 | 287 | 0.226 | 5.05 |
| **0.8** | **3** | **nearest** | **0.421** | 59 | 858 | 290 | 0.228 | 5.24 |
| 0.8 | 3 | median | 0.420 | 68 | 854 | 286 | 0.226 | 5.08 |
| 1.0 | 2 | nearest | 0.441 | 71 | 764 | 330 | 0.218 | 5.34 |
| 1.0 | 2 | median | 0.450 | 54 | 778 | 315 | 0.209 | 5.63 |
| 1.0 | 3 | nearest | 0.435 | 68 | 787 | 323 | 0.218 | 5.22 |
| 1.0 | 3 | median | 0.442 | 54 | 793 | 315 | 0.209 | 5.64 |

Shrinking the box to its central 60% starved far pedestrians of returns, so 0.8 is the default. Using
2 minimum points scores a little higher but accepts 2-point clusters; I kept 3.

**Latency** (simulated scenes, M2): fusion 0.27 ms median per frame (p95 0.36 ms); tracker 0.005 ms.
The C++ tracker takes 0.005 ms per frame with 20 targets versus 0.97 ms for the Python reference that
the tests hold it to (500 frames).

**ONNX person detector** (`camlidar bench-onnx`, YOLOv8n exported at 640x640, FP32, ONNX Runtime 1.32.0,
CPU only, Apple M2, 50 runs after 5 warm-up, one 810x1080 image): median 38.9 ms total (p95 40.1 ms)
with all 8 cores: 3.0 ms preprocess, 35.7 ms inference, 0.24 ms postprocess. With one thread: 119.5 ms
median. It finds the 4 people in the sample image (`camlidar detect`). These are CPU numbers on a
laptop; they say nothing about a Jetson.

**Drift alert** (`camlidar drift-demo`): detector confidence scores in a sliding window are compared with
the nominal baseline using the population stability index. On nominal scenes the peak PSI is 0.157 and no
alert fires (the threshold is 0.2, so the margin is not large). On the degraded scenes the PSI peaks at
2.39 and the alert fires at frame 14.

## What this does and does not do

Does:
- Projects lidar points into a pinhole camera, drops ground, clusters by depth inside each box and
  returns a 3D position.
- Tracks in the ground plane with a constant-velocity Kalman filter (Joseph-form update),
  Mahalanobis gating and Hungarian assignment, written in C++17 with pybind11. A pure-Python reference
  implements the same maths and the tests require both to produce the same track ids and states on
  random sequences.
- Scores tracking with CLEAR-MOT (MOTA, MOTP, id switches) in bird's-eye view.
- Gates changes: `camlidar replay --gate baselines/baseline.json` fails when MOTA, id switches or
  fusion error get worse than the committed baseline. CI runs it on every push.
- Exposes Prometheus metrics (stage latency, detection confidence, confidence PSI, drift alert,
  temperature when thermal zones exist).
- Exports YOLOv8n to ONNX and runs it with ONNX Runtime, with hand-written, unit-tested letterbox,
  decode and NMS.

Does not:
- **Use real sensor data.** Scenes are simulated with ground truth. There is no nuScenes adapter.
- **Use a neural network inside the tracking evaluation.** The detector in the suites is simulated. The
  ONNX detector is not connected to lidar because the repo has no real camera images paired with lidar.
- **Fine-tune anything.** The YOLO weights are the stock COCO ones, person class only.
- **Run ROS2, TensorRT or a Jetson.** There is no ROS2 node. [docs/JETSON.md](docs/JETSON.md) holds
  untested porting notes and is labelled as such. The thermal reader is exercised only against a fake
  sysfs directory in the tests.
- Model a moving vehicle, sensor timing offsets, rolling shutter or calibration error. The sensor is
  static and camera and lidar are perfectly synchronised and calibrated.

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,onnx]"        # builds the C++ extension (needs a C++17 compiler)
pytest                              # 85 tests
camlidar demo                       # nearest-cluster vs median fusion on the nominal suite
camlidar replay --gate baselines/baseline.json
camlidar drift-demo

pip install -e ".[export]"          # ultralytics + onnx, only to export the detector
make assets export bench            # sample image, YOLOv8n -> ONNX, latency
```

`camlidar replay --write baselines/baseline.json` regenerates the baseline; commit it only when a
change is meant to move the numbers.

## Layout

| path | what |
| :--- | :--- |
| `cpp/tracker_module.cpp` | Kalman filter, Mahalanobis gate, Hungarian, pybind11 bindings |
| `src/camlidar/tracker_ref.py` | Python reference of the same tracker (for the differential test) |
| `src/camlidar/geometry.py`, `sim.py` | camera model; scene simulator with occlusion |
| `src/camlidar/fusion.py` | frustum fusion (nearest cluster / median) |
| `src/camlidar/metrics.py`, `replay.py` | CLEAR-MOT, replay suites, regression gate |
| `src/camlidar/telemetry.py` | Prometheus metrics, PSI drift, thermal reader |
| `src/camlidar/onnx_detector.py`, `export.py` | ONNX Runtime detector, export |
| `docs/DESIGN.md` | decisions and what each one cost |
| `docs/JETSON.md` | porting notes, not run |

Design decisions and their trade-offs: [docs/DESIGN.md](docs/DESIGN.md).

## License

MIT.
