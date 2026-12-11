"""CLEAR-MOT metrics on the ground plane (bird's-eye view)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment

F64 = npt.NDArray[np.float64]


@dataclass
class MotCounts:
    gt: int = 0
    misses: int = 0
    false_positives: int = 0
    id_switches: int = 0
    matches: int = 0
    dist_sum: float = 0.0

    def add(self, other: MotCounts) -> None:
        self.gt += other.gt
        self.misses += other.misses
        self.false_positives += other.false_positives
        self.id_switches += other.id_switches
        self.matches += other.matches
        self.dist_sum += other.dist_sum

    @property
    def mota(self) -> float:
        if self.gt == 0:
            return 1.0
        return 1.0 - (self.misses + self.false_positives + self.id_switches) / self.gt

    @property
    def motp(self) -> float:
        """Mean ground-plane distance (m) between matched ground truth and tracks."""
        return self.dist_sum / self.matches if self.matches else float("nan")


def evaluate(
    gt_per_frame: list[F64], tracks_per_frame: list[F64], threshold: float = 1.0
) -> MotCounts:
    """gt rows: [id, x, y]. Track rows: [id, x, y, vx, vy]. A match needs distance < threshold.

    Matches from the previous frame are kept while they stay within the threshold; the rest are
    re-matched by minimum total distance. A ground-truth object whose matched track id differs
    from the last one it had counts as an id switch.
    """
    counts = MotCounts()
    last_track: dict[int, int] = {}
    current: dict[int, int] = {}
    for gt, tracks in zip(gt_per_frame, tracks_per_frame, strict=True):
        counts.gt += len(gt)
        track_xy = {int(t[0]): t[1:3] for t in tracks}
        matched_gt: dict[int, int] = {}
        for g in gt:
            gid = int(g[0])
            tid = current.get(gid)
            if tid in track_xy and np.hypot(*(g[1:3] - track_xy[tid])) < threshold:
                matched_gt[gid] = tid
        taken = set(matched_gt.values())
        free_gt = [g for g in gt if int(g[0]) not in matched_gt]
        free_tr = [t for t in tracks if int(t[0]) not in taken]
        if free_gt and free_tr:
            dist = np.array([[np.hypot(*(g[1:3] - t[1:3])) for t in free_tr] for g in free_gt])
            rows, cols = linear_sum_assignment(np.where(dist < threshold, dist, 1e6))
            for r, c in zip(rows, cols, strict=True):
                if dist[r, c] < threshold:
                    matched_gt[int(free_gt[r][0])] = int(free_tr[c][0])
        for g in gt:
            gid = int(g[0])
            if gid not in matched_gt:
                continue
            tid = matched_gt[gid]
            if gid in last_track and last_track[gid] != tid:
                counts.id_switches += 1
            last_track[gid] = tid
            counts.dist_sum += float(np.hypot(*(g[1:3] - track_xy[tid])))
            counts.matches += 1
        counts.misses += len(gt) - len(matched_gt)
        counts.false_positives += len(tracks) - len(matched_gt)
        current = matched_gt
    return counts
