import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from camlidar._tracker import BevTracker, solve_assignment
from camlidar.tracker_ref import ReferenceTracker


def _total(cost: np.ndarray, assign: list[int]) -> float:
    return float(sum(cost[i, j] for i, j in enumerate(assign) if j >= 0))


@pytest.mark.parametrize("seed", range(40))
def test_hungarian_matches_scipy_total_cost(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, m = rng.integers(1, 9, size=2)
    cost = rng.uniform(0, 10, size=(n, m))
    assign = solve_assignment(cost)
    rows, cols = linear_sum_assignment(cost)
    assert _total(cost, assign) == pytest.approx(cost[rows, cols].sum())
    used = [j for j in assign if j >= 0]
    assert len(used) == len(set(used)) == min(n, m)  # a valid partial matching of maximal size


def test_hungarian_empty() -> None:
    assert solve_assignment(np.zeros((0, 3))) == []
    assert solve_assignment(np.zeros((2, 0))) == [-1, -1]


def test_constant_velocity_target_keeps_one_id_and_learns_velocity() -> None:
    rng = np.random.default_rng(0)
    trk = BevTracker(0.1)
    ids = set()
    last = None
    for k in range(60):
        pos = np.array([10.0 + 1.0 * 0.1 * k, 2.0 + 0.5 * 0.1 * k]) + rng.normal(0, 0.15, 2)
        out = trk.update(pos[None, :])
        for row in out:
            ids.add(int(row[0]))
            last = row
    assert len(ids) == 1
    assert last is not None
    assert last[3] == pytest.approx(1.0, abs=0.35)
    assert last[4] == pytest.approx(0.5, abs=0.35)


def test_coasts_through_short_dropout_and_keeps_id() -> None:
    trk = BevTracker(0.1)
    first = None
    for k in range(10):
        out = trk.update(np.array([[10.0 + 0.1 * k, 0.0]]))
        if len(out):
            first = first if first is not None else int(out[0, 0])
    assert first is not None
    for _ in range(3):  # below max_age=5: not reported, still alive
        assert len(trk.update(np.zeros((0, 2)))) == 0
    out = trk.update(np.array([[10.0 + 0.1 * 13, 0.0]]))
    assert len(out) == 1 and int(out[0, 0]) == first


def test_track_dies_after_max_age_and_new_id_is_issued() -> None:
    trk = BevTracker(0.1, max_age=3)
    first = None
    for _ in range(6):
        out = trk.update(np.array([[10.0, 0.0]]))
        if len(out):
            first = int(out[0, 0])
    for _ in range(4):
        trk.update(np.zeros((0, 2)))
    ids = []
    for _ in range(6):
        out = trk.update(np.array([[10.0, 0.0]]))
        if len(out):
            ids.append(int(out[0, 0]))
    assert first is not None and ids and ids[0] != first


def test_single_false_positive_is_never_reported() -> None:
    trk = BevTracker(0.1)
    assert len(trk.update(np.array([[5.0, 5.0]]))) == 0
    for _ in range(5):
        assert len(trk.update(np.zeros((0, 2)))) == 0


def test_two_separated_targets_get_two_ids() -> None:
    trk = BevTracker(0.1)
    seen = set()
    for k in range(15):
        z = np.array([[10.0 + 0.1 * k, 3.0], [20.0, -4.0 - 0.1 * k]])
        for row in trk.update(z):
            seen.add(int(row[0]))
    assert len(seen) == 2


def test_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError):
        BevTracker(0.1).update(np.zeros((3, 3)))


@pytest.mark.parametrize("seed", range(8))
def test_cpp_matches_python_reference(seed: int) -> None:
    """Same measurements in, same ids and states out, frame by frame."""
    rng = np.random.default_rng(seed)
    cpp, ref = BevTracker(0.1), ReferenceTracker(0.1)
    n_targets = int(rng.integers(2, 7))
    pos = rng.uniform([6, -8], [30, 8], size=(n_targets, 2))
    vel = rng.normal(0, 1.0, size=(n_targets, 2))
    for _ in range(120):
        pos = pos + 0.1 * vel + rng.normal(0, 0.02, pos.shape)
        keep = rng.random(n_targets) > 0.15
        z = pos[keep] + rng.normal(0, 0.2, (keep.sum(), 2))
        clutter = rng.uniform([6, -10], [32, 10], size=(int(rng.poisson(0.5)), 2))
        z = rng.permutation(np.vstack([z, clutter]))
        a, b = cpp.update(z), ref.update(z)
        assert a.shape == b.shape
        if len(a):
            a, b = a[np.argsort(a[:, 0])], b[np.argsort(b[:, 0])]
            np.testing.assert_allclose(a, b, atol=1e-6)


def test_update_uses_the_time_step_it_is_given() -> None:
    trk = BevTracker(0.1, min_hits=1)
    for k in range(20):
        trk.update(np.array([[1.0 * 0.5 * k, 0.0]]), dt=0.5)  # 1 m/s sampled every 0.5 s
    ((_, _, _, vx, _),) = trk.update(np.array([[10.0, 0.0]]), dt=0.5)
    assert vx == pytest.approx(1.0, abs=0.05)
