// pybind11 boundary: converts numpy arrays to core views. No logic lives here.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>

#include "least_effort/effort.hpp"
#include "least_effort/routing.hpp"
#include "least_effort/search.hpp"
#include "least_effort/terrain.hpp"

namespace py = pybind11;
using least_effort::GridView;

namespace {

using Elevation = py::array_t<float, py::array::c_style>;
using MaskArray = py::array_t<std::uint8_t, py::array::c_style>;
using Curve = py::array_t<double, py::array::c_style>;
using Cell = std::pair<long, long>;

GridView view(const Elevation& elevation, const MaskArray& mask, double cell_m = 1.0) {
    if (elevation.ndim() != 2 || mask.ndim() != 2) throw std::invalid_argument("elevation and mask must be 2-D");
    if (elevation.shape(0) != mask.shape(0) || elevation.shape(1) != mask.shape(1))
        throw std::invalid_argument("elevation and mask shapes differ");
    return GridView{elevation.data(), mask.data(), static_cast<std::size_t>(elevation.shape(0)),
                    static_cast<std::size_t>(elevation.shape(1)), cell_m};
}

std::vector<double> vector(const Curve& curve) {
    if (curve.ndim() != 1) throw std::invalid_argument("cross-slope curve arrays must be 1-D");
    return {curve.data(), curve.data() + curve.shape(0)};
}

std::size_t index(const GridView& grid, const Cell& cell) {
    if (!grid.inside(cell.first, cell.second)) throw std::invalid_argument("source or goal lies outside the grid");
    return grid.index(cell.first, cell.second);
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
    m.def(
        "walk",
        [](const Elevation& elevation, const MaskArray& mask, double cell_m, double pace_m_per_min,
           double max_uphill_grade, double max_downhill_grade, double surface, const Curve& cross_slopes,
           const Curve& cross_slope_factors, const Cell& source, const Cell& goal, double time_limit_s,
           std::size_t max_expansions, std::size_t memory_limit_bytes) {
            const GridView grid = view(elevation, mask, cell_m);
            const least_effort::EffortParams params{pace_m_per_min, max_uphill_grade, max_downhill_grade, surface,
                                                    vector(cross_slopes), vector(cross_slope_factors)};
            const std::size_t s = index(grid, source), g = index(grid, goal);
            least_effort::Limits limits;
            limits.time_limit_s = time_limit_s;
            limits.max_expansions = max_expansions;
            limits.memory_limit_bytes = memory_limit_bytes;
            least_effort::SearchResult r;
            least_effort::Path path;
            {
                py::gil_scoped_release release;  // the arrays stay referenced by the caller's objects
                r = least_effort::reverse_dijkstra(grid, params, s, g, limits);
                if (r.status == least_effort::Status::kOptimal) path = least_effort::reconstruct(grid, r.next_dir, s, g);
            }
            py::array_t<std::int32_t> cells({static_cast<py::ssize_t>(path.cells.size()), py::ssize_t{2}});
            auto out_cells = cells.mutable_unchecked<2>();
            for (std::size_t k = 0; k < path.cells.size(); ++k) {
                out_cells(k, 0) = static_cast<std::int32_t>(path.cells[k] / grid.cols);
                out_cells(k, 1) = static_cast<std::int32_t>(path.cells[k] % grid.cols);
            }
            py::dict out;
            out["status"] = least_effort::status_name(r.status);
            out["limit"] = r.limit;
            out["cost"] = r.cost;
            out["cells"] = cells;
            out["length_m"] = path.length_m;
            out["expanded"] = r.expanded;
            out["peak_bytes"] = r.peak_bytes;
            out["runtime_s"] = r.runtime_s;
            return out;
        },
        py::arg("elevation").noconvert(), py::arg("mask").noconvert(), py::arg("cell_m"), py::arg("pace_m_per_min"),
        py::arg("max_uphill_grade"), py::arg("max_downhill_grade"), py::arg("surface"),
        py::arg("cross_slopes").noconvert(), py::arg("cross_slope_factors").noconvert(), py::arg("source"),
        py::arg("goal"), py::arg("time_limit_s"), py::arg("max_expansions") = 0, py::arg("memory_limit_bytes") = 0);
}
