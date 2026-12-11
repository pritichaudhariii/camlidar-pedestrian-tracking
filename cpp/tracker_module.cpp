// Bird's-eye-view multi-object tracker: constant-velocity Kalman filters, Mahalanobis gating and
// Hungarian (Kuhn-Munkres) association. Exposed to Python with pybind11.
//
// State per track: [x, y, vx, vy] on the ground plane. Measurement: [x, y].
// Python reference with the same maths and lifecycle: src/camlidar/tracker_ref.py.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;

namespace {

constexpr double kBig = 1e6;  // cost of a forbidden (gated-out) pairing

using Vec4 = std::array<double, 4>;
using Mat4 = std::array<std::array<double, 4>, 4>;

Mat4 identity() {
  Mat4 m{};
  for (int i = 0; i < 4; ++i) m[i][i] = 1.0;
  return m;
}

Mat4 mul(const Mat4& a, const Mat4& b) {
  Mat4 c{};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      double s = 0.0;
      for (int k = 0; k < 4; ++k) s += a[i][k] * b[k][j];
      c[i][j] = s;
    }
  return c;
}

Mat4 transpose(const Mat4& a) {
  Mat4 t{};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) t[j][i] = a[i][j];
  return t;
}

// Minimum-cost assignment of rows to columns for an n x m row-major cost matrix.
// Returns, for each row, its assigned column or -1 (when n > m some rows stay unassigned).
// O(min(n,m)^2 * max(n,m)) shortest-augmenting-path Hungarian algorithm with potentials.
std::vector<int> hungarian(const std::vector<double>& cost, int n, int m) {
  std::vector<int> result(n, -1);
  if (n == 0 || m == 0) return result;
  const bool transposed = n > m;
  const int rows = transposed ? m : n;
  const int cols = transposed ? n : m;
  auto at = [&](int i, int j) {
    return transposed ? cost[static_cast<size_t>(j) * m + i] : cost[static_cast<size_t>(i) * m + j];
  };

  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> u(rows + 1, 0.0), v(cols + 1, 0.0);
  std::vector<int> p(cols + 1, 0), way(cols + 1, 0);
  for (int i = 1; i <= rows; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(cols + 1, inf);
    std::vector<char> used(cols + 1, 0);
    do {
      used[j0] = 1;
      const int i0 = p[j0];
      double delta = inf;
      int j1 = 0;
      for (int j = 1; j <= cols; ++j) {
        if (used[j]) continue;
        const double cur = at(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      for (int j = 0; j <= cols; ++j) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] != 0);
    do {
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0);
  }
  for (int j = 1; j <= cols; ++j) {
    if (p[j] == 0) continue;
    const int r = p[j] - 1;  // row of the (possibly transposed) matrix
    const int c = j - 1;
    if (transposed)
      result[c] = r;
    else
      result[r] = c;
  }
  return result;
}

struct Track {
  int id;
  Vec4 x;
  Mat4 P;
  int hits;
  int misses;
  bool confirmed;
};

class BevTracker {
 public:
  BevTracker(double dt, double gate, int max_age, int min_hits, double accel_std, double meas_std,
             double init_vel_std)
      : dt_(dt),
        gate_(gate),
        max_age_(max_age),
        min_hits_(min_hits),
        accel_std_(accel_std),
        meas_std_(meas_std),
        init_vel_std_(init_vel_std) {
    if (dt <= 0.0) throw std::invalid_argument("dt must be positive");
    if (meas_std <= 0.0) throw std::invalid_argument("meas_std must be positive");
  }

  void reset() {
    tracks_.clear();
    next_id_ = 1;
  }

  // measurements: (N, 2) array of [x, y]. Returns (K, 5) rows [id, x, y, vx, vy] for every
  // confirmed track that was matched to a measurement in this frame.
  py::array_t<double> update(py::array_t<double, py::array::c_style | py::array::forcecast> meas) {
    std::vector<std::array<double, 2>> z;
    if (meas.size() > 0) {
      if (meas.ndim() != 2 || meas.shape(1) != 2)
        throw std::invalid_argument("measurements must have shape (N, 2)");
      const double* d = meas.data();
      for (py::ssize_t i = 0; i < meas.shape(0); ++i) z.push_back({d[2 * i], d[2 * i + 1]});
    }

    predict();

    const int T = static_cast<int>(tracks_.size());
    const int N = static_cast<int>(z.size());
    const double r2 = meas_std_ * meas_std_;
    std::vector<double> cost(static_cast<size_t>(T) * N, kBig);
    for (int t = 0; t < T; ++t) {
      const Track& tr = tracks_[t];
      const double s00 = tr.P[0][0] + r2, s01 = tr.P[0][1], s10 = tr.P[1][0], s11 = tr.P[1][1] + r2;
      const double det = s00 * s11 - s01 * s10;
      const double i00 = s11 / det, i01 = -s01 / det, i10 = -s10 / det, i11 = s00 / det;
      for (int n = 0; n < N; ++n) {
        const double y0 = z[n][0] - tr.x[0], y1 = z[n][1] - tr.x[1];
        const double d2 = y0 * (i00 * y0 + i01 * y1) + y1 * (i10 * y0 + i11 * y1);
        if (d2 <= gate_) cost[static_cast<size_t>(t) * N + n] = d2;
      }
    }

    const std::vector<int> assign = hungarian(cost, T, N);
    std::vector<char> meas_used(N, 0);
    for (int t = 0; t < T; ++t) {
      const int n = assign[t];
      if (n >= 0 && cost[static_cast<size_t>(t) * N + n] < kBig) {
        correct(tracks_[t], z[n]);
        tracks_[t].hits += 1;
        tracks_[t].misses = 0;
        if (tracks_[t].hits >= min_hits_) tracks_[t].confirmed = true;
        meas_used[n] = 1;
      } else {
        tracks_[t].misses += 1;
      }
    }

    std::vector<Track> kept;
    for (const Track& tr : tracks_) {
      const int limit = tr.confirmed ? max_age_ : 1;
      if (tr.misses <= limit) kept.push_back(tr);
    }
    tracks_ = std::move(kept);

    for (int n = 0; n < N; ++n) {
      if (meas_used[n]) continue;
      Track tr{};
      tr.id = next_id_++;
      tr.x = {z[n][0], z[n][1], 0.0, 0.0};
      tr.P = Mat4{};
      tr.P[0][0] = r2;
      tr.P[1][1] = r2;
      tr.P[2][2] = init_vel_std_ * init_vel_std_;
      tr.P[3][3] = init_vel_std_ * init_vel_std_;
      tr.hits = 1;
      tr.misses = 0;
      tr.confirmed = tr.hits >= min_hits_;
      tracks_.push_back(tr);
    }

    std::vector<std::array<double, 5>> out;
    for (const Track& tr : tracks_)
      if (tr.confirmed && tr.misses == 0) out.push_back({double(tr.id), tr.x[0], tr.x[1], tr.x[2], tr.x[3]});

    py::array_t<double> result({static_cast<py::ssize_t>(out.size()), static_cast<py::ssize_t>(5)});
    auto r = result.mutable_unchecked<2>();
    for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(out.size()); ++i)
      for (py::ssize_t j = 0; j < 5; ++j) r(i, j) = out[i][j];
    return result;
  }

 private:
  void predict() {
    Mat4 F = identity();
    F[0][2] = dt_;
    F[1][3] = dt_;
    const double a2 = accel_std_ * accel_std_;
    const double d2 = dt_ * dt_, d3 = d2 * dt_, d4 = d3 * dt_;
    Mat4 Q{};
    Q[0][0] = a2 * d4 / 4.0;
    Q[1][1] = a2 * d4 / 4.0;
    Q[0][2] = Q[2][0] = a2 * d3 / 2.0;
    Q[1][3] = Q[3][1] = a2 * d3 / 2.0;
    Q[2][2] = a2 * d2;
    Q[3][3] = a2 * d2;
    const Mat4 Ft = transpose(F);
    for (Track& tr : tracks_) {
      tr.x = {tr.x[0] + dt_ * tr.x[2], tr.x[1] + dt_ * tr.x[3], tr.x[2], tr.x[3]};
      Mat4 P = mul(mul(F, tr.P), Ft);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) P[i][j] += Q[i][j];
      tr.P = P;
    }
  }

  // Kalman measurement update with the Joseph-form covariance, H = [I2 0].
  void correct(Track& tr, const std::array<double, 2>& z) const {
    const double r2 = meas_std_ * meas_std_;
    const double s00 = tr.P[0][0] + r2, s01 = tr.P[0][1], s10 = tr.P[1][0], s11 = tr.P[1][1] + r2;
    const double det = s00 * s11 - s01 * s10;
    const double i00 = s11 / det, i01 = -s01 / det, i10 = -s10 / det, i11 = s00 / det;
    double K[4][2];
    for (int i = 0; i < 4; ++i) {
      K[i][0] = tr.P[i][0] * i00 + tr.P[i][1] * i10;
      K[i][1] = tr.P[i][0] * i01 + tr.P[i][1] * i11;
    }
    const double y0 = z[0] - tr.x[0], y1 = z[1] - tr.x[1];
    for (int i = 0; i < 4; ++i) tr.x[i] += K[i][0] * y0 + K[i][1] * y1;

    Mat4 A = identity();
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 2; ++j) A[i][j] -= K[i][j];
    Mat4 P = mul(mul(A, tr.P), transpose(A));
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) P[i][j] += r2 * (K[i][0] * K[j][0] + K[i][1] * K[j][1]);
    tr.P = P;
  }

  double dt_, gate_;
  int max_age_, min_hits_;
  double accel_std_, meas_std_, init_vel_std_;
  int next_id_ = 1;
  std::vector<Track> tracks_;
};

}  // namespace

PYBIND11_MODULE(_tracker, m) {
  m.doc() = "Bird's-eye-view Kalman tracker with Hungarian association (C++).";

  m.def(
      "solve_assignment",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> cost) {
        if (cost.ndim() != 2) throw std::invalid_argument("cost must be 2-D");
        const int n = static_cast<int>(cost.shape(0)), mm = static_cast<int>(cost.shape(1));
        std::vector<double> c(cost.data(), cost.data() + cost.size());
        return hungarian(c, n, mm);
      },
      py::arg("cost"),
      "Minimum-cost assignment: for each row the assigned column, or -1.");

  py::class_<BevTracker>(m, "BevTracker")
      .def(py::init<double, double, int, int, double, double, double>(), py::arg("dt"),
           py::arg("gate") = 9.21, py::arg("max_age") = 5, py::arg("min_hits") = 3,
           py::arg("accel_std") = 1.0, py::arg("meas_std") = 0.25, py::arg("init_vel_std") = 1.5)
      .def("update", &BevTracker::update, py::arg("measurements"))
      .def("reset", &BevTracker::reset);
}
