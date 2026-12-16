// Python binding (pybind11) of the tracker in tracker_core.hpp.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <vector>

#include "tracker_core.hpp"

namespace py = pybind11;

namespace {

using camlidar::BevTracker;

// measurements: (N, 2) array of [x, y]. Returns (K, 5) rows [id, x, y, vx, vy].
py::array_t<double> update(BevTracker& self,
                           py::array_t<double, py::array::c_style | py::array::forcecast> meas,
                           double dt) {
  std::vector<std::array<double, 2>> z;
  if (meas.size() > 0) {
    if (meas.ndim() != 2 || meas.shape(1) != 2)
      throw std::invalid_argument("measurements must have shape (N, 2)");
    const double* d = meas.data();
    for (py::ssize_t i = 0; i < meas.shape(0); ++i) z.push_back({d[2 * i], d[2 * i + 1]});
  }

  const auto out = self.update(z, dt);
  py::array_t<double> result({static_cast<py::ssize_t>(out.size()), static_cast<py::ssize_t>(5)});
  auto r = result.mutable_unchecked<2>();
  for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(out.size()); ++i)
    for (py::ssize_t j = 0; j < 5; ++j) r(i, j) = out[i][j];
  return result;
}

}  // namespace

PYBIND11_MODULE(_tracker, m) {
  m.doc() = "Bird's-eye-view Kalman tracker with Hungarian association (C++).";

  m.def(
      "solve_assignment",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> cost) {
        if (cost.ndim() != 2) throw std::invalid_argument("cost must be 2-D");
        const int n = static_cast<int>(cost.shape(0)), mm = static_cast<int>(cost.shape(1));
        std::vector<double> c(cost.data(), cost.data() + cost.size());
        return camlidar::hungarian(c, n, mm);
      },
      py::arg("cost"),
      "Minimum-cost assignment: for each row the assigned column, or -1.");

  py::class_<BevTracker>(m, "BevTracker")
      .def(py::init<double, double, int, int, double, double, double>(), py::arg("dt"),
           py::arg("gate") = 9.21, py::arg("max_age") = 5, py::arg("min_hits") = 3,
           py::arg("accel_std") = 1.0, py::arg("meas_std") = 0.25, py::arg("init_vel_std") = 1.5)
      .def("update", &update, py::arg("measurements"), py::arg("dt") = 0.0)
      .def("reset", &BevTracker::reset);
}
