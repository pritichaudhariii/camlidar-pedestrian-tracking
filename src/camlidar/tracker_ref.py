"""Pure-Python reference of the C++ tracker.

Same maths and lifecycle as ``cpp/tracker_module.cpp``, written for clarity with numpy and
scipy. The tests run both implementations on the same measurement sequences and require the
same track ids and states, so the C++ is held to this file.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.optimize import linear_sum_assignment

F64 = npt.NDArray[np.float64]
BIG = 1e6


@dataclass
class _Track:
    id: int
    x: F64
    P: F64
    hits: int
    misses: int
    confirmed: bool


class ReferenceTracker:
    def __init__(
        self,
        dt: float,
        gate: float = 9.21,
        max_age: int = 5,
        min_hits: int = 3,
        accel_std: float = 1.0,
        meas_std: float = 0.25,
        init_vel_std: float = 1.5,
    ) -> None:
        self.dt, self.gate = dt, gate
        self.max_age, self.min_hits = max_age, min_hits
        self.accel_std, self.meas_std, self.init_vel_std = accel_std, meas_std, init_vel_std
        self._tracks: list[_Track] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks = []
        self._next_id = 1

    def update(self, measurements: F64) -> F64:
        z = np.asarray(measurements, dtype=np.float64).reshape(-1, 2)
        dt = self.dt
        r2 = self.meas_std**2

        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        g = np.array(
            [
                [dt**4 / 4, 0, dt**3 / 2, 0],
                [0, dt**4 / 4, 0, dt**3 / 2],
                [dt**3 / 2, 0, dt**2, 0],
                [0, dt**3 / 2, 0, dt**2],
            ]
        )
        q = self.accel_std**2 * g
        for t in self._tracks:
            t.x = f @ t.x
            t.P = f @ t.P @ f.T + q

        n_tracks, n_meas = len(self._tracks), len(z)
        cost = np.full((n_tracks, n_meas), BIG)
        for i, t in enumerate(self._tracks):
            s_inv = np.linalg.inv(t.P[:2, :2] + r2 * np.eye(2))
            for j in range(n_meas):
                y = z[j] - t.x[:2]
                d2 = float(y @ s_inv @ y)
                if d2 <= self.gate:
                    cost[i, j] = d2

        used = np.zeros(n_meas, dtype=bool)
        matched: dict[int, int] = {}
        if n_tracks and n_meas:
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols, strict=True):
                if cost[i, j] < BIG:
                    matched[int(i)] = int(j)

        h = np.zeros((2, 4))
        h[0, 0] = h[1, 1] = 1.0
        r = r2 * np.eye(2)
        for i, t in enumerate(self._tracks):
            if i in matched:
                j = matched[i]
                s_inv = np.linalg.inv(t.P[:2, :2] + r)
                k = t.P @ h.T @ s_inv
                t.x = t.x + k @ (z[j] - t.x[:2])
                a = np.eye(4) - k @ h
                t.P = a @ t.P @ a.T + k @ r @ k.T
                t.hits += 1
                t.misses = 0
                if t.hits >= self.min_hits:
                    t.confirmed = True
                used[j] = True
            else:
                t.misses += 1

        self._tracks = [t for t in self._tracks if t.misses <= (self.max_age if t.confirmed else 1)]

        for j in range(n_meas):
            if used[j]:
                continue
            p = np.diag([r2, r2, self.init_vel_std**2, self.init_vel_std**2])
            x = np.array([z[j, 0], z[j, 1], 0.0, 0.0])
            self._tracks.append(_Track(self._next_id, x, p, 1, 0, 1 >= self.min_hits))
            self._next_id += 1

        rows_out = [
            [float(t.id), *t.x.tolist()] for t in self._tracks if t.confirmed and t.misses == 0
        ]
        return np.array(rows_out, dtype=np.float64).reshape(-1, 5)
