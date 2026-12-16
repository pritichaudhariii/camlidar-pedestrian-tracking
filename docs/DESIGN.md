# Design notes

Every number here comes from `camlidar demo`, `camlidar replay`, `python scripts/sweep.py` or the tests.
Sections 1 to 5 are about the simulated scenes; the last section is about ROS2 and nuScenes.

## 1. Fusion: how to pick a depth for a 2D box

A pedestrian's frustum contains more than the pedestrian. After dropping the ground (points within
0.25 m of the ground plane), what is left in the box is the pedestrian plus whatever else lies on the
same ray: a back wall, a parked vehicle, another pedestrian.

- **Median of everything in the box.** One line, and it breaks as soon as the other returns outnumber
  the pedestrian's. A far pedestrian has only a handful of returns.
- **Nearest depth cluster (default).** Sort the depths of the points in the box, split wherever
  consecutive depths jump by more than 0.6 m, take the nearest cluster with at least `min_points`
  returns. Background behind the pedestrian can no longer move the answer.

**What the simulation says.** The two are indistinguishable (nominal MOTA 0.473 vs 0.477). The simulator
hides points behind every pedestrian's silhouette, so a box rarely contains much background, and the
errors that remain come from something *in front*, where nearest-cluster and median fail alike. The
advantage shows only in a constructed test where background outnumbers the pedestrian
(`tests/test_fusion.py`). I kept the clustering because it is the safer rule when background leaks in
(arms, legs, box jitter on real data), not because this simulation measured a gain.

**Known failure.** If a nearer object overlaps the box, nearest-cluster picks it. That is a pinned test,
not a hidden behaviour. A fix would use the track prediction to choose the cluster nearest to where the
pedestrian should be; it is not implemented.

**Box shrink and minimum points.** Only the central fraction of the box is used, because the edges are
mostly background. At 0.6 far pedestrians do not collect 3 points, MOTA drops (0.315 at 3 points vs 0.421
at 0.8). Sweep (`scripts/sweep.py`, nominal, seeds 1-4):

| shrink | min points | mode | MOTA | id sw | misses | FP |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 0.6 | 3 | nearest | 0.315 | 46 | 1113 | 269 |
| 0.8 | 3 | nearest | 0.421 | 59 | 858 | 290 |
| 0.8 | 2 | nearest | 0.452 | 60 | 783 | 299 |
| 1.0 | 3 | nearest | 0.435 | 68 | 787 | 323 |

The full 12-row table is in the README. 0.8 with 3 points: most of the gain of using the whole box
without accepting 2-point clusters.

## 2. Tracker: bird's-eye view, gated Hungarian

- State `[x, y, vx, vy]` on the ground plane, measurement `[x, y]`. Pedestrian height carries no
  information for association and a 2D filter keeps the matrices tiny.
- Constant-velocity model with white-noise acceleration (`accel_std` 1.0 m/s^2). Joseph-form covariance
  update so the covariance stays symmetric and positive.
- Association cost is the squared Mahalanobis distance of the measurement under the predicted innovation
  covariance; pairs above the chi-square 99% value for 2 degrees of freedom (9.21) are forbidden. The
  Hungarian algorithm (shortest-augmenting-path, with potentials) solves the assignment; forbidden pairs
  are discarded after solving.
- Lifecycle: a new track is tentative and becomes confirmed after 3 hits; a tentative track dies after
  more than 1 miss, a confirmed one after more than 5. Only confirmed tracks matched in the current
  frame are reported, so a coasting track is not output.
- **Why C++.** The per-frame cost is small either way (0.005 ms C++ vs 0.97 ms Python with 20 targets,
  500 frames), so the case for C++ here is the deployment shape (a node in a real-time pipeline), not this
  simulator's speed. The Python reference exists so the C++ can be tested: `test_cpp_matches_python_reference`
  runs both on 8 random sequences with dropouts and clutter and requires equal ids and states.
- Hungarian is also tested against `scipy.optimize.linear_sum_assignment` on 40 random rectangular
  matrices (equal total cost).

## 3. Metrics

CLEAR-MOT on the ground plane with a 1 m match threshold. Matches from the previous frame are kept while
they stay within the threshold; the rest are re-matched by minimum total distance. An id switch is a
ground-truth pedestrian matched to a different track id than it last had. Only pedestrians in camera view
and between 6 m and 40 m count.

## 4. The replay gate

`camlidar replay --gate baselines/baseline.json` re-runs the 8 nominal and 8 degraded scenes and fails if,
per suite, MOTA drops by more than 0.02, id switches rise by more than max(3, 10%), or median fusion error
grows by more than 15% + 0.02 m. The tolerances absorb floating-point differences between machines; the
test `test_gate_flags_each_kind_of_regression` shows each rule firing. CI runs it after the unit tests.

## 5. Telemetry and drift

Prometheus histograms for per-stage latency and detector confidence, a PSI gauge and a 0/1 drift alert.
PSI compares the confidence histogram (10 bins) of the last 300 scores with the nominal baseline, after
at least 60 scores. The threshold is 0.2, the usual "moderate shift" line. Result: nominal peaks at 0.157
(no alert), degraded peaks at 2.39 and alerts at frame 14. The margin on the nominal side is not wide;
a real deployment would pick the threshold from the false-alarm rate on real validation data.

Temperature is read from `/sys/class/thermal/thermal_zone*/temp` when present and is NaN otherwise. The
reader is tested against a fake directory only.

## 6. Simulator limits

Static sensor, perfect calibration and synchronisation, flat ground, cylinders for pedestrians, lidar
returns drawn from a range-dependent Poisson density (about 15 returns at 20 m) with Gaussian noise. The
detector model is a distribution over misses, jitter and false positives, not a vision model. These
choices make failure modes controllable and known; they also mean the numbers cannot be compared with
published benchmarks.

## ROS2 and nuScenes

- **Composition for zero-copy.** The four C++ components share one process with intra-process
  communication, so the 4.3 MB decoded image moves as a pointer. The cost: one crash takes all four down.
- **Waiting for the sweep.** Callbacks of different topics run in no fixed order, so boxes are held until
  a sweep at or after the image has arrived, and then fused with the latest sweep *before* it. This keeps
  replays repeatable at the price of up to one lidar period of latency.
- **Ego motion.** Each sweep and image carries its own sensor pose, so points go through the map frame.
  Without it a car at 10 m/s moves 0.5 m between a sweep and an image 50 ms apart.
- **CI without the dataset.** The regression bag is generated from the simulator. It exercises the C++
  fusion, tracker and message plumbing, not the detector.
