import numpy as np
import numpy.typing as npt

class BevTracker:
    def __init__(
        self,
        dt: float,
        gate: float = ...,
        max_age: int = ...,
        min_hits: int = ...,
        accel_std: float = ...,
        meas_std: float = ...,
        init_vel_std: float = ...,
    ) -> None: ...
    def update(
        self, measurements: npt.NDArray[np.float64], dt: float = ...
    ) -> npt.NDArray[np.float64]: ...
    def reset(self) -> None: ...

def solve_assignment(cost: npt.NDArray[np.float64]) -> list[int]: ...
