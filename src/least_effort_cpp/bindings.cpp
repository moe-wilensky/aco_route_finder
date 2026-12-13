// pybind11 boundary: converts numpy arrays to core views. No logic lives here.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>

#include "least_effort/terrain.hpp"

namespace py = pybind11;
using least_effort::GridView;

namespace {

using Elevation = py::array_t<float, py::array::c_style>;
using MaskArray = py::array_t<std::uint8_t, py::array::c_style>;

GridView view(const Elevation& elevation, const MaskArray& mask) {
    if (elevation.ndim() != 2 || mask.ndim() != 2) throw std::invalid_argument("elevation and mask must be 2-D");
    if (elevation.shape(0) != mask.shape(0) || elevation.shape(1) != mask.shape(1))
        throw std::invalid_argument("elevation and mask shapes differ");
    return GridView{elevation.data(), mask.data(), static_cast<std::size_t>(elevation.shape(0)),
                    static_cast<std::size_t>(elevation.shape(1))};
}

}  // namespace

PYBIND11_MODULE(least_effort_native, m) {
    m.doc() = "Least-effort journey engine (native core)";
    m.def(
        "checksum",
        [](const Elevation& elevation, const MaskArray& mask) {
            const auto c = least_effort::checksum(view(elevation, mask));
            py::dict out;
            out["rows"] = c.rows;
            out["cols"] = c.cols;
            out["nan_count"] = c.nan_count;
            out["finite_sum"] = c.finite_sum;
            out["barrier_count"] = c.barrier_count;
            out["unknown_count"] = c.unknown_count;
            return out;
        },
        // noconvert: a float64 or non-contiguous array is a contract error, not a silent copy.
        py::arg("elevation").noconvert(), py::arg("mask").noconvert());
}
