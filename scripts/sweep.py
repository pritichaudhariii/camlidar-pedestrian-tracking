"""Fusion parameter sweep on the nominal suite (seeds 1-4): box shrink x min points x mode.

python scripts/sweep.py
"""

from camlidar.fusion import FusionConfig
from camlidar.replay import run_suite

HEADER = f"{'shrink':>6} {'minpts':>6} {'mode':>8} {'MOTA':>6} {'IDsw':>5} {'FN':>5} {'FP':>4} {'err med':>8} {'err p90':>8}"

if __name__ == "__main__":
    print(HEADER)
    for shrink in (0.6, 0.8, 1.0):
        for min_points in (2, 3):
            for mode in ("nearest", "median"):
                cfg = FusionConfig(box_shrink=shrink, min_points=min_points, mode=mode)  # type: ignore[arg-type]
                r = run_suite(0.0, seeds=(1, 2, 3, 4), fusion_cfg=cfg).summary()
                print(
                    f"{shrink:>6} {min_points:>6} {mode:>8} {r['mota']:>6.3f} "
                    f"{r['id_switches']:>5.0f} {r['misses']:>5.0f} {r['false_positives']:>4.0f} "
                    f"{r['fusion_error_median_m']:>8.3f} {r['fusion_error_p90_m']:>8.2f}"
                )
