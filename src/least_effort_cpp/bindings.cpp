// pybind11 boundary: converts numpy arrays to core views. No logic lives here.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "least_effort/core.hpp"
#include "least_effort/drive.hpp"
#include "least_effort/effort.hpp"
#include "least_effort/network.hpp"
#include "least_effort/passable.hpp"
#include "least_effort/routing.hpp"
#include "least_effort/search.hpp"
#include "least_effort/terrain.hpp"

namespace py = pybind11;
using least_effort::GridView;

namespace {

struct KeptSearch {
    std::string key;
    least_effort::ReverseField field;
    bool busy = false;
};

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

least_effort::EffortParams effort_params(double pace_m_per_min, double max_uphill_grade, double max_downhill_grade,
                                         double surface, const Curve& cross_slopes, const Curve& cross_slope_factors,
                                         const Curve& surface_factors) {
    least_effort::EffortParams params{pace_m_per_min, max_uphill_grade, max_downhill_grade, surface,
                                      vector(cross_slopes), vector(cross_slope_factors)};
    params.surface_factors = vector(surface_factors);
    return params;
}

// A reconstructed path's arrays into `out`: states, dist, cumulative_m, edges, length_m.
void put_path(py::dict& out, const least_effort::Path& path) {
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
    out["states"] = states;
    out["dist"] = dist;
    out["cumulative_m"] = cumulative;
    out["edges"] = moved;
    out["length_m"] = path.length_m;
}

// closed_steps (one uint16 per cell, or empty: none) onto the grid view.
void set_closed_steps(GridView& grid, const Array<std::uint16_t>& closed_steps) {
    if (closed_steps.size() == 0) return;
    if (closed_steps.ndim() != 2 || static_cast<std::size_t>(closed_steps.shape(0)) != grid.rows ||
        static_cast<std::size_t>(closed_steps.shape(1)) != grid.cols)
        throw std::invalid_argument("closed_steps must have the grid's shape");
    grid.closed_steps = closed_steps.data();
}

std::size_t index(const GridView& grid, const Cell& cell) {
    if (!grid.inside(cell.first, cell.second)) throw std::invalid_argument("source or goal lies outside the grid");
    return grid.index(cell.first, cell.second);
}

}  // namespace

static least_effort::Guidance mode(const std::string& strategy, const std::string& guidance) {
    using least_effort::Guidance;
    if (strategy == "reverse_dijkstra") return Guidance::reverse;
    if (strategy != "forward_astar" && strategy != "reverse_astar") throw std::invalid_argument("unknown search strategy");
    if (guidance == "none") return Guidance::none;
    if (guidance == "flat") return Guidance::flat;
    if (guidance == "elevation") return Guidance::elevation;
    throw std::invalid_argument("unknown guidance");
}

PYBIND11_MODULE(least_effort_native, m) {
    py::class_<KeptSearch>(m, "KeptSearch").def(py::init<>());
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
            const auto params = effort_params(pace_m_per_min, max_uphill_grade, max_downhill_grade, surface,
                                              cross_slopes, cross_slope_factors, surface_factors);
            params.check();
            return least_effort::min_effort_per_m(params);
        },
        py::arg("pace_m_per_min"), py::arg("max_uphill_grade"), py::arg("max_downhill_grade"), py::arg("surface"),
        py::arg("cross_slopes").noconvert(), py::arg("cross_slope_factors").noconvert(),
        py::arg("surface_factors").noconvert() = empty<double>());
    m.def(
        "min_effort",
        [](double pace_m_per_min, double max_uphill_grade, double max_downhill_grade, double surface,
           const Curve& cross_slopes, const Curve& cross_slope_factors, const Curve& surface_factors,
           const Curve& horizontal_m, const Curve& rise_m) {
            const auto params = effort_params(pace_m_per_min, max_uphill_grade, max_downhill_grade, surface,
                                              cross_slopes, cross_slope_factors, surface_factors);
            params.check();
            if (horizontal_m.ndim() != 1 || rise_m.ndim() != 1 || horizontal_m.shape(0) != rise_m.shape(0))
                throw std::invalid_argument("horizontal_m and rise_m must be 1-D and equally long");
            const least_effort::EffortBound bound(params);
            Array<double> out(std::vector<py::ssize_t>{horizontal_m.shape(0)});
            for (py::ssize_t k = 0; k < horizontal_m.shape(0); ++k) out.mutable_at(k) = bound(horizontal_m.at(k), rise_m.at(k));
            return out;
        },
        py::arg("pace_m_per_min"), py::arg("max_uphill_grade"), py::arg("max_downhill_grade"), py::arg("surface"),
        py::arg("cross_slopes").noconvert(), py::arg("cross_slope_factors").noconvert(),
        py::arg("surface_factors").noconvert(), py::arg("horizontal_m").noconvert(), py::arg("rise_m").noconvert());
    m.def(
        "walk",
        [](const Elevation& elevation, const MaskArray& mask, double cell_m, double pace_m_per_min,
           double max_uphill_grade, double max_downhill_grade, double surface, const Curve& cross_slopes,
           const Curve& cross_slope_factors, const Cell& source, const Cell& goal, double time_limit_s,
           std::size_t max_expansions, std::size_t memory_limit_bytes, double origin_x, double origin_y,
           const Curve& surface_factors, const Array<double>& nodes, const Array<double>& node_z,
           const Array<std::int32_t>& edges, const Array<std::int8_t>& edge_surface,
           const Array<std::uint8_t>& edge_flags, const Array<std::int32_t>& connectors, bool judge_edge,
           const std::string& strategy, const std::string& guidance, int directions,
           const Array<std::uint16_t>& closed_steps) {
            GridView grid = view(elevation, mask, cell_m);
            set_closed_steps(grid, closed_steps);
            if (directions != 8 && (directions != 16 || strategy != "reverse_dijkstra"))
                throw std::invalid_argument("extended terrain requires 16 directions and reverse_dijkstra");
            grid.directions = directions;
            grid.origin_x = origin_x;
            grid.origin_y = origin_y;
            const auto params = effort_params(pace_m_per_min, max_uphill_grade, max_downhill_grade, surface,
                                              cross_slopes, cross_slope_factors, surface_factors);
            const auto net = network_view(nodes, node_z, edges, edge_surface, edge_flags, connectors);
            const std::size_t s = index(grid, source), g = index(grid, goal);
            least_effort::Limits limits;
            limits.time_limit_s = time_limit_s;
            limits.max_expansions = max_expansions;
            limits.memory_limit_bytes = memory_limit_bytes;
            limits.guidance = mode(strategy, guidance);
            limits.reverse_astar = strategy == "reverse_astar";
            least_effort::SearchResult r;
            least_effort::Path path;
            {
                py::gil_scoped_release release;  // the arrays stay referenced by the caller's objects
                least_effort::Graph graph;
                r = least_effort::walk(grid, params, s, g, limits, net, graph, judge_edge);
                if (r.status == least_effort::Status::kOptimal) path = strategy != "reverse_dijkstra"
                    ? std::move(r.path) : least_effort::reconstruct(grid, graph, r, s, g);
            }
            py::dict out;
            out["status"] = least_effort::status_name(r.status);
            out["trace"] = r.trace;
            out["reopened"] = r.reopened;
            out["search"] = r.search;
            out["seeds_settled"] = r.seeds_settled;
            out["limit"] = r.limit;
            out["limit_phase"] = r.limit_phase;
            out["elevation_gap"] = r.elevation_gap;
            out["grid_edge"] = r.grid_edge;
            out["edge_join"] = r.edge_join;
            out["cost"] = r.cost;
            put_path(out, path);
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
        py::arg("connectors").noconvert() = empty<std::int32_t>(3), py::arg("judge_edge") = true,
        py::arg("strategy") = "reverse_dijkstra", py::arg("guidance") = "elevation", py::arg("directions") = 8,
        py::arg("closed_steps").noconvert() = empty<std::uint16_t>());

    m.def(
        "journey",
        [](const Elevation& elevation, const MaskArray& mask, double cell_m, double pace_m_per_min,
           double max_uphill_grade, double max_downhill_grade, double surface, const Curve& cross_slopes,
           const Curve& cross_slope_factors, std::size_t goal, const Array<std::int64_t>& seed_state,
           const Curve& seed_access, const Array<std::int32_t>& seed_comparison, std::size_t comparisons,
           double time_limit_s, std::size_t max_expansions, std::size_t memory_limit_bytes, double origin_x,
           double origin_y, const Curve& surface_factors, const Array<double>& nodes, const Array<double>& node_z,
           const Array<std::int32_t>& edges, const Array<std::int8_t>& edge_surface,
           const Array<std::uint8_t>& edge_flags, const Array<std::int32_t>& connectors, bool judge_edge,
           const Array<std::int64_t>& probe_states, const std::string& strategy, const std::string& guidance,
           KeptSearch* kept, const std::string& context, int directions, const py::object& progress,
           double progress_interval_s, bool return_dist, const Array<std::uint16_t>& closed_steps) {
            GridView grid = view(elevation, mask, cell_m);
            set_closed_steps(grid, closed_steps);
            if (directions != 8 && (directions != 16 || strategy != "reverse_dijkstra"))
                throw std::invalid_argument("extended terrain requires 16 directions and reverse_dijkstra");
            grid.directions = directions;
            grid.origin_x = origin_x;
            grid.origin_y = origin_y;
            const auto params = effort_params(pace_m_per_min, max_uphill_grade, max_downhill_grade, surface,
                                              cross_slopes, cross_slope_factors, surface_factors);
            const auto net = network_view(nodes, node_z, edges, edge_surface, edge_flags, connectors);
            const std::size_t probes = rows(probe_states, 0, "probe_states");
            for (std::size_t k = 0; k < probes; ++k)
                if (probe_states.at(k) < 0 ||
                    static_cast<std::size_t>(probe_states.at(k)) >= grid.rows * grid.cols + net.node_count)
                    throw std::invalid_argument("a probe state does not exist");
            const std::size_t seeds = rows(seed_state, 0, "seed_state");
            if (rows(seed_access, 0, "seed_access") != seeds || rows(seed_comparison, 0, "seed_comparison") != seeds)
                throw std::invalid_argument("seed_state, seed_access and seed_comparison need one entry per seed");
            std::vector<least_effort::Comparison> list(comparisons);
            for (std::size_t k = 0; k < seeds; ++k) {
                const auto c = seed_comparison.at(k);
                if (c < 0 || static_cast<std::size_t>(c) >= comparisons || seed_state.at(k) < 0)
                    throw std::invalid_argument("a seed names a comparison or state that does not exist");
                list[static_cast<std::size_t>(c)].seeds.push_back(
                    {static_cast<std::size_t>(seed_state.at(k)), seed_access.at(k)});
            }
            least_effort::Limits limits;
            limits.time_limit_s = time_limit_s;
            limits.max_expansions = max_expansions;
            limits.memory_limit_bytes = memory_limit_bytes;
            limits.guidance = mode(strategy, guidance);
            limits.reverse_astar = strategy == "reverse_astar";
            // progress(report) with the GIL held; an exception it raises cancels the search and is raised here.
            std::exception_ptr raised;
            if (!progress.is_none()) {
                if (!(progress_interval_s >= 0)) throw std::invalid_argument("progress_interval_s must not be negative");
                limits.progress_interval_s = progress_interval_s;
                limits.progress = [&](const least_effort::Progress& p) {
                    py::gil_scoped_acquire acquire;
                    try {
                        py::list candidates;
                        for (const auto& c : p.candidates) {
                            py::dict one;
                            one["comparison"] = c.comparison;
                            one["seed"] = c.seed;
                            one["cost"] = c.cost;
                            one["lower_bound"] = c.lower_bound;
                            one["proven"] = c.proven;
                            put_path(one, *c.path);
                            candidates.append(one);
                        }
                        py::dict report;
                        report["elapsed_s"] = p.elapsed_s;
                        report["lower_bounds"] = p.lower_bounds;
                        report["candidates"] = candidates;
                        const py::object go_on = progress(report);  // None: go on
                        return go_on.is_none() || py::cast<bool>(go_on);
                    } catch (...) {
                        raised = std::current_exception();
                        return false;
                    }
                };
            }
            least_effort::JourneyResult r;
            limits.probes = probe_states.data();
            limits.probe_count = probes;
            std::vector<least_effort::Path> paths(comparisons);
            // Validate array contents too: views can change in place and
            // snapping a destination can allocate a new equivalent graph.
            if (kept && strategy != "forward_astar") {
                limits.started = std::chrono::steady_clock::now();
                auto hash = py::module_::import("hashlib").attr("sha256")();
                hash.attr("update")(py::bytes(py::repr(py::make_tuple(
                    context, strategy, guidance, directions, goal, judge_edge, origin_x, origin_y, cell_m,
                    pace_m_per_min, max_uphill_grade, max_downhill_grade, surface))));
                const auto add = [&](const py::array& array) {
                    hash.attr("update")(py::bytes(py::repr(array.attr("shape"))));
                    hash.attr("update")(array);
                };
                add(elevation);
                add(mask);
                add(cross_slopes);
                add(cross_slope_factors);
                add(surface_factors);
                add(nodes);
                add(node_z);
                add(edges);
                add(edge_surface);
                add(edge_flags);
                add(connectors);
                add(closed_steps);
                const auto key = hash.attr("hexdigest")().cast<std::string>();
                if (kept->busy) throw std::invalid_argument("kept search already in use");
                if (!kept->key.empty() && kept->key != key)
                    throw std::invalid_argument("kept search requires the same grid, network, goal, coverage and model");
                kept->key = key;
                // Equal-cost J3 links depend on the previous heuristic. On a
                // grid with UNKNOWN cells a tie can change path coverage, so
                // preserve the fresh search's tie order there.
                if (!limits.reverse_astar ||
                    std::find(grid.mask, grid.mask + grid.size(), least_effort::kUnknown) == grid.mask + grid.size()) {
                    kept->busy = true;
                    limits.field = &kept->field;
                }
            }
            struct Guard {
                KeptSearch* search;
                bool saved = false;
                ~Guard() {
                    if (!search) return;
                    if (!saved) search->field = {};
                    search->busy = false;
                }
            } guard{limits.field ? kept : nullptr};
            {
                py::gil_scoped_release release;
                least_effort::Graph graph;
                r = least_effort::journey(grid, params, goal, list, limits, net, graph, judge_edge);
                if (raised) {
                    py::gil_scoped_acquire acquire;
                    std::rethrow_exception(raised);
                }
                for (std::size_t k = 0; k < comparisons; ++k)
                    if (r.comparisons[k].status == least_effort::Status::kOptimal) {
                        if (strategy != "reverse_dijkstra") continue;
                        const auto& seed = list[k].seeds[static_cast<std::size_t>(r.comparisons[k].seed)];
                        const auto began = std::chrono::steady_clock::now();
                        paths[k] = least_effort::reconstruct(grid, graph, r.dist, r.next_dir, r.next_state, seed.state,
                                                             goal);
                        r.reconstruction_s += std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - began).count();
                    }
            }
            py::list results;
            for (std::size_t k = 0; k < comparisons; ++k) {
                const auto& c = r.comparisons[k];
                py::dict one;
                one["status"] = least_effort::status_name(c.status);
                one["trace"] = c.trace;
                one["reopened"] = c.reopened;
                one["search"] = c.search;
                one["stops_expanded"] = c.stops_expanded;
                one["seeds_settled"] = c.seeds_settled;
                one["limit"] = c.limit;
                one["limit_phase"] = c.limit_phase;
                one["cost"] = c.cost;
                one["coverage_cost"] = c.coverage_cost;
                one["seed"] = c.seed;
                one["lower_bound"] = c.lower_bound;
                one["elevation_gap"] = c.elevation_gap;
                one["grid_edge"] = c.grid_edge;
                one["edge_join"] = c.edge_join;
                put_path(one, c.path ? *c.path : paths[k]);
                results.append(one);
            }
            // dist at the probe states (effort to the goal; past the last state settled, a tentative value no
            // less than the true one; inf: not reached).
            Array<double> probe_dist(std::vector<py::ssize_t>{static_cast<py::ssize_t>(probes)});
            for (std::size_t k = 0; k < probes; ++k) {
                const auto state = static_cast<std::size_t>(probe_states.at(k));
                probe_dist.mutable_at(k) = state < r.dist.size() ? r.dist[state] : std::numeric_limits<double>::infinity();
            }
            py::dict out;
            if (return_dist) {  // effort to the goal per state (B3), copied before a kept search takes the labels
                Array<double> dist(std::vector<py::ssize_t>{static_cast<py::ssize_t>(r.dist.size())});
                std::copy(r.dist.begin(), r.dist.end(), dist.mutable_data());
                out["dist"] = dist;
            }
            const bool reverse = strategy == "reverse_dijkstra";
            out["frontier"] = reverse ? py::cast(r.frontier) : py::none();
            out["drained"] = reverse && r.drained;
            out["status"] = least_effort::status_name(r.status);
            out["limit"] = r.limit;
            out["limit_phase"] = r.limit_phase;
            out["comparisons"] = results;
            if (limits.field && r.status == least_effort::Status::kOptimal) {
                if (!limits.reverse_astar) limits.field->swap_labels(r);
                guard.saved = true;
            }
            out["probe_dist"] = probe_dist;
            out["search_s"] = r.search_s;
            out["proof_s"] = r.proof_s < 0 ? py::none() : py::cast(r.proof_s);
            out["total_s"] = r.runtime_s + (strategy == "reverse_dijkstra" ? r.reconstruction_s : 0.);
            out["cells_expanded"] = r.cells_expanded;
            out["vertices_expanded"] = r.vertices_expanded;
            out["cells_reopened"] = r.cells_reopened;
            out["vertices_reopened"] = r.vertices_reopened;
            out["seeds_s"] = r.seeds_s;
            out["index_s"] = r.index_s;
            out["coverage_s"] = r.coverage_s;
            out["heuristic_s"] = r.heuristic_s;
            out["reconstruction_s"] = r.reconstruction_s;
            out["expanded"] = r.expanded;
            out["peak_bytes"] = r.peak_bytes;
            out["runtime_s"] = r.runtime_s;
            out["gap_records"] = r.gap_records;
            out["edge_records"] = r.edge_records;
            out["records_s"] = r.records_s;
            return out;
        },
        py::arg("elevation").noconvert(), py::arg("mask").noconvert(), py::arg("cell_m"), py::arg("pace_m_per_min"),
        py::arg("max_uphill_grade"), py::arg("max_downhill_grade"), py::arg("surface"),
        py::arg("cross_slopes").noconvert(), py::arg("cross_slope_factors").noconvert(), py::arg("goal"),
        py::arg("seed_state").noconvert(), py::arg("seed_access").noconvert(), py::arg("seed_comparison").noconvert(),
        py::arg("comparisons"), py::arg("time_limit_s"), py::arg("max_expansions") = 0,
        py::arg("memory_limit_bytes") = 0, py::arg("origin_x") = 0.0, py::arg("origin_y") = 0.0,
        py::arg("surface_factors").noconvert() = empty<double>(), py::arg("nodes").noconvert() = empty<double>(2),
        py::arg("node_z").noconvert() = empty<double>(), py::arg("edges").noconvert() = empty<std::int32_t>(2),
        py::arg("edge_surface").noconvert() = empty<std::int8_t>(),
        py::arg("edge_flags").noconvert() = empty<std::uint8_t>(),
        py::arg("connectors").noconvert() = empty<std::int32_t>(3), py::arg("judge_edge") = true,
        py::arg("probe_states").noconvert() = empty<std::int64_t>(),
        py::arg("strategy") = "reverse_dijkstra", py::arg("guidance") = "elevation",
        py::arg("kept") = nullptr, py::arg("context") = "", py::arg("directions") = 8,
        py::arg("progress") = py::none(), py::arg("progress_interval_s") = 0.25, py::arg("return_dist") = false,
        py::arg("closed_steps").noconvert() = empty<std::uint16_t>());

    m.def(
        "passable_steps",
        [](const Elevation& elevation, const MaskArray& mask, int directions, const Elevation& fine, long row0,
           long col0, int k, double max_uphill_grade, double max_downhill_grade, double half_window, double spacing_m,
           long r0, long r1, long c0, long c1, int threads) {
            GridView grid = view(elevation, mask);
            if (directions != 8 && directions != 16) throw std::invalid_argument("directions must be 8 or 16");
            grid.directions = directions;
            if (fine.ndim() != 2) throw std::invalid_argument("fine heights must be 2-D");
            const least_effort::FineView view_fine{fine.data(), static_cast<std::size_t>(fine.shape(0)),
                                                   static_cast<std::size_t>(fine.shape(1)), row0, col0, k};
            const least_effort::PassableParams params{max_uphill_grade, max_downhill_grade, half_window, spacing_m};
            least_effort::StepFlags flags;
            {
                py::gil_scoped_release release;  // the arrays stay referenced by the caller
                flags = least_effort::passable_steps(grid, view_fine, params, r0, r1, c0, c1, threads);
            }
            const std::vector<py::ssize_t> shape{r1 - r0, c1 - c0};
            Array<std::uint16_t> closed(shape), unknown(shape);
            std::copy(flags.closed.begin(), flags.closed.end(), closed.mutable_data());
            std::copy(flags.unknown.begin(), flags.unknown.end(), unknown.mutable_data());
            py::dict out;
            out["closed"] = closed;
            out["unknown"] = unknown;
            return out;
        },
        "Steps fine terrain does not allow (least_effort/passable.hpp), for cells [r0, r1) x [c0, c1).",
        py::arg("elevation").noconvert(), py::arg("mask").noconvert(), py::arg("directions"), py::arg("fine").noconvert(),
        py::arg("row0"), py::arg("col0"), py::arg("k"), py::arg("max_uphill_grade"), py::arg("max_downhill_grade"),
        py::arg("half_window"), py::arg("spacing_m"), py::arg("r0"), py::arg("r1"), py::arg("c0"), py::arg("c1"),
        py::arg("threads") = 1);

    m.def(
        "fine_grade",
        [](const Elevation& fine, long i, long j, int e, double half_window, double spacing_m) {
            if (fine.ndim() != 2 || e < 0 || e >= least_effort::kDirections) throw std::invalid_argument("bad arguments");
            const least_effort::FineView view_fine{fine.data(), static_cast<std::size_t>(fine.shape(0)),
                                                   static_cast<std::size_t>(fine.shape(1)), 0, 0, 2};
            return least_effort::fine_grade(view_fine, {1.0, 1.0, half_window, spacing_m}, i, j, e);
        },
        py::arg("fine").noconvert(), py::arg("i"), py::arg("j"), py::arg("e"), py::arg("half_window"), py::arg("spacing_m"));

    m.def(
        "drive",
        [](const Array<double>& nodes, const Array<std::int32_t>& edges, const Array<double>& length_m,
           const Array<std::int8_t>& edge_class, const Array<std::int8_t>& edge_surface,
           const Array<std::uint8_t>& edge_flags, const Array<double>& speed_kmh, const Curve& effort,
           std::size_t start, const std::string& policy, double max_drive_min, double max_drive_m,
           double time_limit_s, std::size_t max_expansions, std::size_t memory_limit_bytes, long target) {
            least_effort::VehicleView vehicle;
            vehicle.node_count = rows(nodes, 2, "nodes");
            vehicle.edge_count = rows(edges, 2, "edges");
            if (rows(length_m, 0, "length_m") != vehicle.edge_count || rows(edge_class, 0, "edge_class") != vehicle.edge_count ||
                rows(edge_surface, 0, "edge_surface") != vehicle.edge_count ||
                rows(edge_flags, 0, "edge_flags") != vehicle.edge_count)
                throw std::invalid_argument("length_m, edge_class, edge_surface and edge_flags need one entry per edge");
            vehicle.nodes = nodes.data();
            vehicle.edges = edges.data();
            vehicle.length_m = length_m.data();
            vehicle.edge_class = edge_class.data();
            vehicle.edge_surface = edge_surface.data();
            vehicle.edge_flags = edge_flags.data();
            if (speed_kmh.ndim() != 2) throw std::invalid_argument("speed_kmh must be 2-D (classes, surfaces)");
            least_effort::DriveParams params;
            params.classes = static_cast<std::size_t>(speed_kmh.shape(0));
            params.surfaces = static_cast<std::size_t>(speed_kmh.shape(1));
            params.speed_kmh.assign(speed_kmh.data(), speed_kmh.data() + speed_kmh.size());
            params.effort = vector(effort);
            least_effort::Policy mode;
            if (policy == "primary") mode = least_effort::Policy::kPrimary;
            else if (policy == "conservative") mode = least_effort::Policy::kConservative;
            else throw std::invalid_argument("policy must be primary or conservative");
            if (target >= static_cast<long>(vehicle.node_count)) throw std::invalid_argument("target lies outside the nodes");
            least_effort::DriveCaps caps{max_drive_min, max_drive_m};
            least_effort::Limits limits;
            limits.time_limit_s = time_limit_s;
            limits.max_expansions = max_expansions;
            limits.memory_limit_bytes = memory_limit_bytes;
            least_effort::DriveResult r;
            std::vector<std::int32_t> path;
            {
                py::gil_scoped_release release;
                r = least_effort::drive(vehicle, params, start, mode, caps, limits);
                if (target >= 0 && r.status == least_effort::Status::kOptimal)
                    path = least_effort::drive_path(r, static_cast<std::size_t>(target));
            }
            const auto count = static_cast<py::ssize_t>(r.cost.size());
            Array<double> cost(std::vector<py::ssize_t>{count}), minutes(std::vector<py::ssize_t>{count}),
                metres(std::vector<py::ssize_t>{count});
            for (std::size_t v = 0; v < r.cost.size(); ++v) {
                cost.mutable_at(v) = r.cost[v];
                minutes.mutable_at(v) = r.minutes[v];
                metres.mutable_at(v) = r.metres[v];
            }
            Array<std::int64_t> path_edges(std::vector<py::ssize_t>{static_cast<py::ssize_t>(path.size())});
            for (std::size_t k = 0; k < path.size(); ++k) path_edges.mutable_at(k) = path[k];
            // Labels for any vertex's path: the label settled first there, each label's parent and edge.
            Array<std::int64_t> label(std::vector<py::ssize_t>{count});
            for (std::size_t v = 0; v < r.label.size(); ++v) label.mutable_at(v) = r.label[v];
            const auto labels = static_cast<py::ssize_t>(r.labels.size());
            Array<std::int64_t> parent(std::vector<py::ssize_t>{labels}), edge(std::vector<py::ssize_t>{labels});
            for (std::size_t k = 0; k < r.labels.size(); ++k) {
                parent.mutable_at(k) = r.labels[k].parent;
                edge.mutable_at(k) = r.labels[k].edge;
            }
            py::dict out;
            out["status"] = least_effort::status_name(r.status);
            out["limit"] = r.limit;
            out["limit_phase"] = r.limit_phase;
            out["cost"] = cost;
            out["minutes"] = minutes;
            out["metres"] = metres;
            out["labels"] = r.labels.size();
            out["path_edges"] = path_edges;
            out["label"] = label;
            out["label_parent"] = parent;
            out["label_edge"] = edge;
            out["expanded"] = r.expanded;
            out["peak_bytes"] = r.peak_bytes;
            out["runtime_s"] = r.runtime_s;
            return out;
        },
        py::arg("nodes").noconvert(), py::arg("edges").noconvert(), py::arg("length_m").noconvert(),
        py::arg("edge_class").noconvert(), py::arg("edge_surface").noconvert(), py::arg("edge_flags").noconvert(),
        py::arg("speed_kmh").noconvert(), py::arg("effort").noconvert(), py::arg("start"), py::arg("policy"),
        py::arg("max_drive_min") = 0.0, py::arg("max_drive_m") = 0.0, py::arg("time_limit_s") = 60.0,
        py::arg("max_expansions") = 0, py::arg("memory_limit_bytes") = 0, py::arg("target") = -1);
}
