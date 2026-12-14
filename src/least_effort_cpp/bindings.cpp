// pybind11 boundary: converts numpy arrays to core views. No logic lives here.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "least_effort/effort.hpp"
#include "least_effort/network.hpp"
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
template <class T>
using Array = py::array_t<T, py::array::c_style>;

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

// A (rows, columns) array's row count; throws unless its shape matches.
template <class T>
std::size_t rows(const Array<T>& a, py::ssize_t columns, const char* name) {
    const bool ok = columns ? (a.ndim() == 2 && a.shape(1) == columns) || (a.ndim() == 1 && a.shape(0) == 0)
                            : a.ndim() == 1;
    if (!ok) throw std::invalid_argument(std::string(name) + " has the wrong shape");
    return a.ndim() ? static_cast<std::size_t>(a.shape(0)) : 0;
}

least_effort::NetworkView network_view(const Array<double>& nodes, const Array<double>& node_z,
                                       const Array<std::int32_t>& edges, const Array<std::int8_t>& edge_surface,
                                       const Array<std::uint8_t>& edge_flags, const Array<std::int32_t>& connectors) {
    least_effort::NetworkView net;
    net.node_count = rows(nodes, 2, "nodes");
    net.edge_count = rows(edges, 2, "edges");
    net.connector_count = rows(connectors, 3, "connectors");
    if (rows(node_z, 0, "node_z") != net.node_count) throw std::invalid_argument("node_z must have one entry per node");
    if (rows(edge_surface, 0, "edge_surface") != net.edge_count || rows(edge_flags, 0, "edge_flags") != net.edge_count)
        throw std::invalid_argument("edge_surface and edge_flags must have one entry per edge");
    net.nodes = nodes.data();
    net.node_z = node_z.data();
    net.edges = edges.data();
    net.edge_surface = edge_surface.data();
    net.edge_flags = edge_flags.data();
    net.connectors = connectors.data();
    return net;
}

template <class T>
Array<T> empty(py::ssize_t columns = 0) {
    return columns ? Array<T>(std::vector<py::ssize_t>{0, columns}) : Array<T>(std::vector<py::ssize_t>{0});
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
        "min_effort_per_m",
        [](double pace_m_per_min, double max_uphill_grade, double max_downhill_grade, double surface,
           const Curve& cross_slopes, const Curve& cross_slope_factors, const Curve& surface_factors) {
            least_effort::EffortParams params{pace_m_per_min, max_uphill_grade, max_downhill_grade, surface,
                                              vector(cross_slopes), vector(cross_slope_factors)};
            params.surface_factors = vector(surface_factors);
            params.check();
            return least_effort::min_effort_per_m(params);
        },
        py::arg("pace_m_per_min"), py::arg("max_uphill_grade"), py::arg("max_downhill_grade"), py::arg("surface"),
        py::arg("cross_slopes").noconvert(), py::arg("cross_slope_factors").noconvert(),
        py::arg("surface_factors").noconvert() = empty<double>());
    m.def(
        "walk",
        [](const Elevation& elevation, const MaskArray& mask, double cell_m, double pace_m_per_min,
           double max_uphill_grade, double max_downhill_grade, double surface, const Curve& cross_slopes,
           const Curve& cross_slope_factors, const Cell& source, const Cell& goal, double time_limit_s,
           std::size_t max_expansions, std::size_t memory_limit_bytes, double origin_x, double origin_y,
           const Curve& surface_factors, const Array<double>& nodes, const Array<double>& node_z,
           const Array<std::int32_t>& edges, const Array<std::int8_t>& edge_surface,
           const Array<std::uint8_t>& edge_flags, const Array<std::int32_t>& connectors, bool judge_edge) {
            GridView grid = view(elevation, mask, cell_m);
            grid.origin_x = origin_x;
            grid.origin_y = origin_y;
            least_effort::EffortParams params{pace_m_per_min, max_uphill_grade, max_downhill_grade, surface,
                                              vector(cross_slopes), vector(cross_slope_factors)};
            params.surface_factors = vector(surface_factors);
            const auto net = network_view(nodes, node_z, edges, edge_surface, edge_flags, connectors);
            const std::size_t s = index(grid, source), g = index(grid, goal);
            least_effort::Limits limits;
            limits.time_limit_s = time_limit_s;
            limits.max_expansions = max_expansions;
            limits.memory_limit_bytes = memory_limit_bytes;
            least_effort::SearchResult r;
            least_effort::Path path;
            {
                py::gil_scoped_release release;  // the arrays stay referenced by the caller's objects
                least_effort::Graph graph;
                r = least_effort::walk(grid, params, s, g, limits, net, graph, judge_edge);
                if (r.status == least_effort::Status::kOptimal) path = least_effort::reconstruct(grid, graph, r, s, g);
            }
            const auto count = static_cast<py::ssize_t>(path.states.size());
            Array<std::int64_t> states(std::vector<py::ssize_t>{count});
            Array<double> dist(std::vector<py::ssize_t>{count}), cumulative(std::vector<py::ssize_t>{count});
            Array<std::int64_t> moved(std::vector<py::ssize_t>{static_cast<py::ssize_t>(path.edges.size())});
            for (std::size_t k = 0; k < path.states.size(); ++k) {
                states.mutable_at(k) = static_cast<std::int64_t>(path.states[k]);
                dist.mutable_at(k) = path.dist[k];
                cumulative.mutable_at(k) = path.cumulative_m[k];
            }
            for (std::size_t k = 0; k < path.edges.size(); ++k) moved.mutable_at(k) = path.edges[k];
            py::dict out;
            out["status"] = least_effort::status_name(r.status);
            out["limit"] = r.limit;
            out["limit_phase"] = r.limit_phase;
            out["elevation_gap"] = r.elevation_gap;
            out["grid_edge"] = r.grid_edge;
            out["edge_join"] = r.edge_join;
            out["cost"] = r.cost;
            out["states"] = states;
            out["dist"] = dist;
            out["cumulative_m"] = cumulative;
            out["edges"] = moved;
            out["length_m"] = path.length_m;
            out["expanded"] = r.expanded;
            out["peak_bytes"] = r.peak_bytes;
            out["runtime_s"] = r.runtime_s;
            return out;
        },
        py::arg("elevation").noconvert(), py::arg("mask").noconvert(), py::arg("cell_m"), py::arg("pace_m_per_min"),
        py::arg("max_uphill_grade"), py::arg("max_downhill_grade"), py::arg("surface"),
        py::arg("cross_slopes").noconvert(), py::arg("cross_slope_factors").noconvert(), py::arg("source"),
        py::arg("goal"), py::arg("time_limit_s"), py::arg("max_expansions") = 0, py::arg("memory_limit_bytes") = 0,
        py::arg("origin_x") = 0.0, py::arg("origin_y") = 0.0, py::arg("surface_factors").noconvert() = empty<double>(),
        py::arg("nodes").noconvert() = empty<double>(2), py::arg("node_z").noconvert() = empty<double>(),
        py::arg("edges").noconvert() = empty<std::int32_t>(2), py::arg("edge_surface").noconvert() = empty<std::int8_t>(),
        py::arg("edge_flags").noconvert() = empty<std::uint8_t>(),
        py::arg("connectors").noconvert() = empty<std::int32_t>(3), py::arg("judge_edge") = true);
}
