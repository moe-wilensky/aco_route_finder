#include "least_effort/core.hpp"
#include "least_effort/routing.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <string_view>

namespace least_effort {

namespace {

struct SeedRef {
    std::size_t state;
    std::uint32_t comparison, index;
};

// A state's position: a cell's centre and elevation, or a vertex's point and height (NaN where missing).
struct Spot {
    double x, y, z;
    long row, col;  // -1 for a vertex
};

// Distance to a superset of virtual starts, in metres. Empty boxes give infinity.
struct Box {
    double left = kInf, right = -kInf, bottom = kInf, top = -kInf;
    void include(Spot p) {
        left = std::min(left, p.x);
        right = std::max(right, p.x);
        bottom = std::min(bottom, p.y);
        top = std::max(top, p.y);
    }
    double distance(Spot p) const {
        return std::max({0., left - p.x, p.x - right, bottom - p.y, p.y - top});
    }
};

}  // namespace

const char* status_name(Status status) {
    switch (status) {
        case Status::kOptimal: return "optimal";
        case Status::kExhausted: return "exhausted_infeasible";
        case Status::kIncompleteCoverage: return "exhausted_incomplete_coverage";
        case Status::kLimit: return "limit";
    }
    return "?";
}

JourneyResult journey(const GridView& grid, const EffortParams& params, std::size_t goal,
                      const std::vector<Comparison>& comparisons, const Limits& limits, const Graph* graph,
                      bool judge_edge) {
    params.check();
    if (!(grid.cell_m > 0 && std::isfinite(grid.cell_m))) throw std::invalid_argument("cell size must be positive");
    static const Graph kEmpty;
    const Graph& net = graph ? *graph : kEmpty;
    if (!net.built_on(grid)) throw std::invalid_argument("the network graph was built on another grid");
    const std::size_t n = grid.size(), vertices = net.vertices(), states = n + vertices;
    if (goal >= states) throw std::invalid_argument("source or goal lies outside the grid");
    const std::size_t count = comparisons.size();
    const auto seed_start = std::chrono::steady_clock::now();
    std::vector<SeedRef> refs;
    for (std::size_t k = 0; k < count; ++k) {
        if (comparisons[k].seeds.empty()) throw std::invalid_argument("a comparison needs a seed");
        for (std::size_t j = 0; j < comparisons[k].seeds.size(); ++j) {
            const Seed& seed = comparisons[k].seeds[j];
            if (seed.state >= states) throw std::invalid_argument("source or goal lies outside the grid");
            if (!(seed.access >= 0 && std::isfinite(seed.access)))
                throw std::invalid_argument("a seed's access must be finite and not negative");
            refs.push_back({seed.state, static_cast<std::uint32_t>(k), static_cast<std::uint32_t>(j)});
        }
    }
    std::sort(refs.begin(), refs.end(), [](const SeedRef& a, const SeedRef& b) {
        return std::tie(a.state, a.comparison, a.index) < std::tie(b.state, b.comparison, b.index);
    });
    const auto start = limits.started.value_or(std::chrono::steady_clock::now());
    const auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };

    JourneyResult out;
    out.comparisons.resize(count);
    const bool many = refs.size() > kInlineSeeds;
    std::vector<std::uint64_t> seed_bits(many ? (states + 63) / 64 : 0);
    for (const SeedRef& ref : refs)
        if (many) seed_bits[ref.state >> 6] |= std::uint64_t{1} << (ref.state & 63);
    // Per comparison: seeds by (access, index) and the first not yet settled, settled flags, best and winner.
    std::vector<std::vector<std::uint32_t>> order(count);
    std::vector<std::vector<std::uint8_t>> settled(count);
    std::vector<std::size_t> next_unsettled(count, 0);
    std::vector<double> best(count, kInf);
    std::vector<std::uint8_t> done(count, 0), now(count, 0);
    std::size_t seed_bytes = many ? seed_bits.size() * sizeof(std::uint64_t) + refs.size() * sizeof(SeedRef) : 0;
    for (std::size_t k = 0; k < count; ++k) {
        const auto& seeds = comparisons[k].seeds;
        order[k].resize(seeds.size());
        std::iota(order[k].begin(), order[k].end(), 0U);
        std::stable_sort(order[k].begin(), order[k].end(),
                         [&](std::uint32_t a, std::uint32_t b) { return seeds[a].access < seeds[b].access; });
        settled[k].assign(seeds.size(), 0);
        if (many) seed_bytes += seeds.size() * (sizeof(std::uint32_t) + 1 + sizeof(Spot));
    }

    // Coverage: the bound L (its hull is part of the search's memory).
    out.seeds_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - seed_start).count();
    const bool judging = count > 0;
    std::optional<EffortBound> bound;
    const double index_start = elapsed();
    if (judging) bound.emplace(params);
    out.index_s = elapsed() - index_start;
    SearchCore core(grid, net, params, limits, out, start);
    const char* phase = "search";
    auto& gap_records = core.gap_records;
    auto& edge_records = core.edge_records;
    const double search_start = elapsed();
    double coverage_start = -1;
    const auto expanded = [&](std::size_t state) {
        ++out.expanded;
        ++(state < n ? out.cells_expanded : out.vertices_expanded);
    };
    const auto finish = [&] {
        out.runtime_s = elapsed();
        out.heuristic_s = core.lookup_seconds();
        // Inclusive of heuristic lookups and interleaved J1 coverage.
        out.search_s = (coverage_start < 0 ? out.runtime_s : coverage_start) - search_start;
        out.coverage_s = coverage_start < 0 ? out.records_s : out.runtime_s - coverage_start +
                         (limits.guidance == Guidance::reverse ? out.records_s : 0.);
        out.gap_records = gap_records.size();
        out.edge_records = edge_records.size();
        return std::move(out);
    };
    std::vector<double> astar_cost;
    const bool astar = limits.guidance != Guidance::reverse && judging;
    // J1's best journey so far per comparison and a lower bound on its optimum (Candidate).
    double& frontier = out.frontier;  // the last value settled: every state not yet settled lies at least this far
    const auto candidate = [&](std::size_t k) {
        Candidate c;
        c.comparison = k;
        c.cost = best[k];
        c.seed = out.comparisons[k].seed;
        double unsettled = kInf;
        const auto& seeds = comparisons[k].seeds;
        const bool labelled = out.dist.size() == states;
        for (std::size_t j = 0; j < seeds.size(); ++j) {
            if (settled[k][j]) continue;
            unsettled = std::min(unsettled, seeds[j].access);
            const double total = labelled ? seeds[j].access + out.dist[seeds[j].state] : kInf;
            if (total < c.cost) {
                c.cost = total;
                c.seed = static_cast<std::int64_t>(j);
            }
        }
        c.lower_bound = std::min(best[k], frontier + unsettled);
        return c;
    };
    // The candidate's moves to the goal (not counted in peak_bytes: the caller's copy, as for a proven path).
    const auto path_of = [&](const Candidate& c) -> std::shared_ptr<Path> {
        if (c.seed < 0 || !std::isfinite(c.cost)) return nullptr;
        return std::make_shared<Path>(reconstruct(grid, net, out.dist, out.next_dir, out.next_state,
                                                  comparisons[c.comparison].seeds[c.seed].state, goal));
    };
    const auto stop = [&](const char* why) {
        out.status = Status::kLimit;
        out.limit = why;
        out.limit_phase = phase;
        const bool searching = !astar && std::string_view(phase) == "search";
        for (std::size_t k = 0; k < count; ++k) {
            if (done[k]) continue;
            auto& result = out.comparisons[k];
            const Candidate c = searching ? candidate(k) : Candidate{};
            result.path = {};
            result.seed = -1;
            result.cost = kInf;
            result.lower_bound = 0.0;
            if (searching) {  // J1 keeps its best journey so far
                result.lower_bound = c.lower_bound;
                if (auto path = path_of(c)) {
                    result.path = std::move(path);
                    result.seed = c.seed;
                    result.cost = c.cost;
                }
            }
            result.status = Status::kLimit;
            result.limit = why;
            result.limit_phase = phase;
        }
        return finish();
    };
    // Progress: J1 reports each comparison's candidate when it improves and once when it is proven; the
    // A* strategies only let the caller cancel.
    std::vector<double> reported(count, kInf);
    std::vector<std::uint8_t> told(count, 0);
    if (limits.progress) core.tick = [&] {
        Progress progress;
        progress.elapsed_s = elapsed();
        if (!astar && std::string_view(phase) == "search") {
            progress.lower_bounds.resize(count);
            for (std::size_t k = 0; k < count; ++k) {
                Candidate c;
                if (done[k]) {
                    c.comparison = k;
                    c.cost = c.lower_bound = best[k];
                    c.seed = out.comparisons[k].seed;
                    c.proven = true;
                } else {
                    c = candidate(k);
                }
                progress.lower_bounds[k] = c.lower_bound;
                if (told[k] || !(c.proven || c.cost < reported[k])) continue;
                c.path = path_of(c);
                if (!c.path) continue;
                reported[k] = c.cost;
                told[k] = c.proven;
                progress.candidates.push_back(std::move(c));
            }
        }
        return limits.progress(progress);
    };
    auto* field = limits.field;
    auto* dijkstra = astar ? nullptr : field;
    if (astar || field) seed_bytes += ((states + 63) / 64) * sizeof(std::uint64_t);
    if (astar) seed_bytes += count * sizeof(Box);
    const auto extra = seed_bytes + (bound ? bound->bytes() : 0);
    if (!core.initialize(extra, field)) return stop("memory");
    if (field && elapsed() > limits.time_limit_s) return stop("time");

    const auto spot = [&](std::size_t s) {
        if (s < n) {
            const long r = static_cast<long>(s / grid.cols), c = static_cast<long>(s % grid.cols);
            return Spot{grid.centre_x(c), grid.centre_y(r), static_cast<double>(grid.elevation[s]), r, c};
        }
        return Spot{net.x(s - n), net.y(s - n), net.z(s - n), -1, -1};
    };
    // Coverage: L(p, x) from a seed's spot to a state's; between cells the distance is cell_m x the offset.
    const double flat = judging ? bound->flat() : 0.0;
    const auto reach = [&](const Spot& from, const Spot& to) {
        const double horizontal =
            from.row >= 0 && to.row >= 0
                ? grid.cell_m * std::hypot(static_cast<double>(to.row - from.row), static_cast<double>(to.col - from.col))
                : std::hypot(to.x - from.x, to.y - from.y);
        return (*bound)(horizontal, to.z - from.z);
    };
    std::vector<std::vector<Spot>> seed_spots(count);
    bool lazy = false;
    for (std::size_t k = 0; k < count; ++k) {
        for (const Seed& seed : comparisons[k].seeds) seed_spots[k].push_back(spot(seed.state));
        lazy = lazy || comparisons[k].seeds.size() > 1;
    }
    // One-seed comparisons: the least dist + L over gap movements and over edge states (less a cell at the flat
    // bound for a cell), as the search goes.
    std::vector<double> gap_least(count, kInf), edge_least(count, kInf);

    // Edge states: cells in the outer rows and columns, vertices on the grid's boundary (where a line leaves it).
    const double west = grid.origin_x, east = grid.origin_x + static_cast<double>(grid.cols) * grid.cell_m;
    const double north = grid.origin_y, south = grid.origin_y - static_cast<double>(grid.rows) * grid.cell_m;
    const auto on_boundary = [&](std::size_t v) {
        return net.x(v) <= west + kBoundaryM || net.x(v) >= east - kBoundaryM || net.y(v) >= north - kBoundaryM ||
               net.y(v) <= south + kBoundaryM;
    };
    const auto edge_cell = [&](long r, long c) {
        // A two-cell move can enter the second ring directly from outside.
        const long width = grid.directions == 16 ? 2 : 1;
        return r < width || c < width || r + width >= static_cast<long>(grid.rows) ||
               c + width >= static_cast<long>(grid.cols);
    };
    const auto edge_state = [&](std::size_t s) {
        return s < n ? edge_cell(static_cast<long>(s / grid.cols), static_cast<long>(s % grid.cols)) : on_boundary(s - n);
    };
    // Whether the states that can reach g border a movement closed only by missing elevation (or g lacks it),
    // and include an edge state.
    bool goal_gap = core.void_state(goal), goal_edge = false;
    goal_gap = goal_gap || !gap_records.empty();
    goal_edge = !edge_records.empty();
    bool recording_failed = false;
    const auto any_lazy_open = [&] {
        for (std::size_t k = 0; k < count; ++k)
            if (!done[k] && comparisons[k].seeds.size() > 1) return true;
        return false;
    };
    // A movement closed only by missing elevation, into a settled state at `dist` from state w.
    const auto border = [&](std::size_t w, double dist) {
        goal_gap = true;
        if (!judging) return;
        const Spot at = spot(w);
        for (std::size_t k = 0; k < count; ++k)
            if (!done[k] && comparisons[k].seeds.size() == 1)
                gap_least[k] = std::min(gap_least[k], dist + (comparisons[k].seeds[0].access + reach(seed_spots[k][0], at)));
        if (dijkstra || (lazy && any_lazy_open())) {
            if (!core.grow(gap_records, kMinRecords)) {
                recording_failed = true;
                return;
            }
            gap_records.push_back({w, dist});
        }
    };
    const auto is_seed = [&](std::size_t s) {
        if (many) return ((seed_bits[s >> 6] >> (s & 63)) & 1U) != 0;
        for (const SeedRef& ref : refs)
            if (ref.state == s) return true;
        return false;
    };
    // The least access over comparison k's seeds not yet settled.
    const auto least_unsettled = [&](std::size_t k) {
        auto& i = next_unsettled[k];
        while (i < order[k].size() && settled[k][order[k][i]]) ++i;
        return i < order[k].size() ? comparisons[k].seeds[order[k][i]].access : kInf;
    };

    // Decides comparison k (its best is final and every cheaper journey would pass a state settled): status,
    // cost and coverage flags (none for a cost of 0, which nothing beats). Records count up to now, those of
    // states at most its cost away.
    const auto decide = [&](std::size_t k) {
        if (!astar && !k && out.proof_s < 0) out.proof_s = elapsed();
        done[k] = 1;
        auto& result = out.comparisons[k];
        result.status = Status::kOptimal;
        result.coverage_cost = best[k];
        result.cost = astar ? astar_cost[k] : best[k];
        if (!(best[k] > 0)) return;
        if (!dijkstra && comparisons[k].seeds.size() == 1) {
            result.elevation_gap = gap_least[k] < best[k];
            result.grid_edge = edge_least[k] < best[k];
            return;
        }
        const auto& seeds = comparisons[k].seeds;
        const double began = elapsed();
        // dist + (L_k(x) - slack) < cost; seeds by access, none past one whose access alone fails (L >= 0).
        const auto cheaper = [&](const Record& record, double slack) {
            const Spot at = spot(record.state);
            for (const std::uint32_t j : order[k]) {
                const double access = seeds[j].access;
                if (!(record.dist + (access - slack) < best[k])) return false;
                if (record.dist + ((access + reach(seed_spots[k][j], at)) - slack) < best[k]) return true;
            }
            return false;
        };
        for (const Record& record : gap_records)
            if (record.dist <= best[k] && cheaper(record, 0.0)) {
                result.elevation_gap = true;
                break;
            }
        for (const Record& record : edge_records)
            if (record.dist <= best[k] && cheaper(record, record.state < n ? grid.cell_m * flat : 0.0)) {
                result.grid_edge = true;
                break;
            }
        out.records_s += elapsed() - began;
    };

    Box gaps, extra_probes;
    double gap_span = grid.cell_m;  // maximum displacement along either axis
    const auto gap_link = [&](std::size_t missing, std::size_t adjacent) {
        const Spot w = spot(missing), x = spot(adjacent);
        gaps.include(x);
        gap_span = std::max({gap_span, std::abs(x.x - w.x), std::abs(x.y - w.y)});
    };
    std::vector<Box> origins;
    bool bounded = false;
    if (astar) try {
        const Spot target = spot(goal);
        const auto guidance = [&](std::size_t s) {
            if (limits.guidance == Guidance::none) return 0.0;
            Spot from = spot(s);
            if (limits.guidance == Guidance::flat) from.z = std::numeric_limits<double>::quiet_NaN();
            return reach(from, target);
        };
        // Look up by state, retaining the cheapest duplicate and the first index on ties.
        const auto lookup = [&](std::size_t k, std::size_t state) {
            auto it = std::lower_bound(refs.begin(), refs.end(), state,
                                       [](const SeedRef& ref, std::size_t s) { return ref.state < s; });
            const auto& seeds = comparisons[k].seeds;
            auto j = seeds.size();
            for (; it != refs.end() && it->state == state; ++it)
                if (it->comparison == k && (j == seeds.size() || seeds[it->index].access < seeds[j].access))
                    j = it->index;
            return j;
        };
        for (std::size_t k = 0; k < count; ++k) {
            auto& result = out.comparisons[k];
            const auto& seeds = comparisons[k].seeds;
            result.search = "ran";
            bool reused = false;
            for (std::size_t a = 0; a < k; ++a) {
                const auto& other = comparisons[a].seeds;
                const auto& solved = out.comparisons[a];
                const bool same = seeds.size() == other.size() &&
                    std::equal(seeds.begin(), seeds.end(), other.begin(), [](Seed x, Seed y) {
                        return x.state == y.state && x.access == y.access;
                    });
                auto winner = solved.seed;
                if (!same) {
                    if (winner < 0) continue;
                    const Seed win = other[winner];
                    const auto j = lookup(k, win.state);
                    if (j == seeds.size() || seeds[j].access != win.access) continue;
                    if (!std::all_of(seeds.begin(), seeds.end(), [&](Seed b) {
                        const auto i = lookup(a, b.state);
                        return i < other.size() && other[i].access <= b.access;
                    })) continue;
                    winner = static_cast<std::int64_t>(j);
                }
                reused = true;
                result.search = same ? "copied" : "covered";
                result.seed = winner;
                result.path = solved.path;
                best[k] = best[a];
                if (winner >= 0) result.trace.emplace_back(elapsed(), best[k]);
                break;
            }
            if (reused || !core.standable_state(goal)) continue;
            if (limits.reverse_astar) {
                // Keep settled seeds in h too: improved labels can reopen. Access order
                // allows an exact cutoff because every remaining L is nonnegative.
                const auto reverse_bound = [&, k](std::size_t state) {
                    if (limits.guidance == Guidance::none) return 0.0;
                    Spot at = spot(state);
                    if (limits.guidance == Guidance::flat) at.z = std::numeric_limits<double>::quiet_NaN();
                    double h = kInf;
                    std::size_t scanned = 0;
                    for (const auto j : order[k]) {
                        core.check_seed_deadline(++scanned);
                        if (seeds[j].access >= h) break;
                        h = std::min(h, seeds[j].access + reach(seed_spots[k][j], at));
                    }
                    return h;
                };
                if (field) {
                    if (!core.retarget(result, reverse_bound)) return stop("time");
                    // Even an open label supplies an upper bound. Only the
                    // re-keyed queue can certify it for this set of seeds.
                    for (std::size_t j = 0; j < seeds.size(); ++j) {
                        const auto state = seeds[j].state;
                        const double total = out.dist[state] + seeds[j].access;
                        if (core.settled(state)) {
                            ++result.seeds_settled;
                            result.stops_expanded += j != 0;
                        }
                        if (total < best[k]) {
                            best[k] = total;
                            result.seed = static_cast<std::int64_t>(j);
                            result.trace.emplace_back(elapsed(), total);
                        }
                    }
                } else {
                    core.reset(&result, reverse_bound);
                }
                if (!core.seed(goal)) return stop("memory");
                Entry entry;
                while (core.pop_astar(entry, best[k])) {
                    if (const char* why = core.limit()) return stop(why);
                    expanded(entry.cell);
                    if (is_seed(entry.cell)) {
                        const auto j = lookup(k, entry.cell);
                        if (j < seeds.size()) {
                            ++result.seeds_settled;
                            result.stops_expanded += j != 0;
                            const double total = entry.cost + seeds[j].access;
                            if (total < best[k]) {
                                best[k] = total;
                                result.seed = static_cast<std::int64_t>(j);
                                result.trace.emplace_back(elapsed(), total);
                            }
                        }
                    }
                    if (!core.expand<Direction::reverse>(entry, [](std::size_t, double) {})) return stop("memory");
                }
                const double proved = elapsed();
                if (!k && result.seed >= 0) out.proof_s = proved;
                if (result.seed >= 0)
                    result.path = std::make_shared<Path>(reconstruct(
                        grid, net, out.dist, out.next_dir, out.next_state, seeds[result.seed].state, goal, false, &core));
                out.reconstruction_s += elapsed() - proved;
                continue;
            }
            core.reset(&result, guidance);
            const auto improve = [&] {
                if (out.dist[goal] < best[k]) {
                    best[k] = out.dist[goal];
                    result.trace.emplace_back(elapsed(), best[k]);
                }
            };
            for (const Seed& seed : seeds) {
                if (core.standable_state(seed.state) && !core.seed(seed.state, seed.access)) return stop("memory");
                if (seed.state == goal) improve();
            }
            Entry entry;
            while (core.pop_astar(entry, best[k])) {
                if (const char* why = core.limit()) return stop(why);
                expanded(entry.cell);
                if (entry.cell < n ? out.next_dir[entry.cell] < 0 : out.next_state[entry.cell - n] < 0) {
                    ++result.seeds_settled;
                    result.stops_expanded += lookup(k, entry.cell) != 0;
                }
                if (entry.cell == goal) continue;
                if (!core.expand<Direction::forward>(entry, [](std::size_t, double) {})) return stop("memory");
                improve();
            }
            if (std::isfinite(best[k])) {
                const double proved = elapsed();
                if (!k) out.proof_s = proved;
                result.path = std::make_shared<Path>(reconstruct(
                    grid, net, out.dist, out.next_dir, out.next_state, goal, kNoCell, true, &core));
                out.reconstruction_s += elapsed() - proved;
                const auto winner = lookup(k, result.path->states.front());
                if (winner == seeds.size()) throw std::logic_error("forward path has no seed");
                result.seed = static_cast<std::int64_t>(winner);
            }
        }
        coverage_start = elapsed();
        astar_cost = best;
        // J3 already sums in J1 order. J2 needs the reverse sum even for a one-ulp
        // difference at the inclusive boundary cutoff. Exhaustion needs the entire region.
        if (!limits.reverse_astar) std::fill(best.begin(), best.end(), kInf);
        if (field) {
            field->swap_labels(out);
            core.swap_frontier(*field);
            if (!core.initialize(extra + field->bytes() - field->closed.capacity() / 8)) return stop("memory");
        }
        core.reset();
        phase = "coverage";
        bounded = std::all_of(astar_cost.begin(), astar_cost.end(), [](double c) { return std::isfinite(c); });
        if (bounded) {
            origins.resize(count);
            for (std::size_t k = 0; k < count; ++k)
                for (const Spot p : seed_spots[k]) origins[k].include(p);
            // A missing cell can close a step from any adjacent cell. Network
            // movements can be longer, so include their actual known endpoint.
            for (std::size_t s = 0; s < n; ++s) {
                if (!(s % 65536) && elapsed() > limits.time_limit_s) return stop("time");
                if (std::isnan(grid.elevation[s]) && !grid.closed(s)) gaps.include(spot(s));
            }
            for (std::size_t v = 0; v < vertices; ++v)
                if (core.void_state(n + v))
                    for (auto i = net.offsets[v]; i < net.offsets[v + 1]; ++i)
                        gap_link(n + v, n + net.target[i]);
            for (std::size_t i = 0; i < net.conn_cell.size(); ++i) {
                const std::size_t s = net.conn_cell[i], v = n + net.conn_node[i];
                if (core.void_state(s)) gap_link(s, v);
                if (core.void_state(v)) gap_link(v, s);
            }
            for (std::size_t i = 0; i < limits.probe_count; ++i)
                if (!edge_state(limits.probes[i])) extra_probes.include(spot(limits.probes[i]));
        }
    } catch (const PathLimit&) {
        return stop("memory");
    } catch (const Deadline&) {
        return stop("time");
    }
    // Fuse the virtual-start queries into one bounded reverse Dijkstra. On
    // popping x, every continuation through x costs at least d plus the flat
    // rate to its objective. Drop a branch only if ALL objectives fail.
    // Unlike a flag inferred from a tentative label, this preserves J1's
    // settlement order for every witness, including d == C with cell slack.
    const auto needed = [&](Entry entry) {
        const Spot x = spot(entry.cell);
        const double side = std::min({x.x - west, east - x.x, north - x.y, x.y - south});
        const double edge = std::max(0., side - grid.cell_m * .5 - kBoundaryM);
        const double gap = std::max(0., gaps.distance(x) - grid.cell_m);
        for (std::size_t k = 0; k < count; ++k) {
            if (done[k]) continue;
            // Positive sums in either order have at most states additions.
            // Inflate only the pruning bound, never the actual verdict.
            const double eps = states * std::numeric_limits<double>::epsilon();
            const double cap = std::min(best[k], eps < .25 ? astar_cost[k] * (1 + 4 * eps) : kInf);
            const double remaining = (cap - entry.cost) / flat + kBoundaryM;
            if (limits.probe_count && std::min(edge, extra_probes.distance(x)) <= remaining) return true;
            const double origin = origins[k].distance(x);
            if (!limits.reverse_astar && origin <= remaining) return true;
            // Gap access pays to reach w, but skips the closed movement w -> neighbour.
            if (gap <= remaining && origin <= remaining + gap_span) return true;
            // To witness grid_edge the path via the boundary also has to
            // cover the distance from a seed to x, less one cell of slack.
            if (judge_edge && edge <= remaining && origin <= remaining + grid.cell_m) return true;
        }
        return false;
    };
    if (core.standable_state(goal)) {
        bool open = count == 0;
        for (const SeedRef& ref : refs) open = open || core.standable_state(ref.state) || core.void_state(ref.state);
        if (open) {
            if (!core.seed(goal)) return stop("memory");
        }
    }
    const auto consider = [&](const SeedRef& ref, double d) {
        settled[ref.comparison][ref.index] = 1;
        if (done[ref.comparison]) return;
        auto& result = out.comparisons[ref.comparison];
        if (!astar) {
            ++result.seeds_settled;
            result.stops_expanded += ref.index != 0;
        }
        const double total = comparisons[ref.comparison].seeds[ref.index].access + d;
        if (astar) {
            best[ref.comparison] = std::min(total, best[ref.comparison]);
            return;
        }
        if (total < best[ref.comparison] ||
            (total == best[ref.comparison] && static_cast<std::int64_t>(ref.index) < result.seed)) {
            if (total < best[ref.comparison]) result.trace.emplace_back(elapsed(), total);
            best[ref.comparison] = total;
            result.seed = ref.index;
        }
    };
    const auto ready = [&](double d) {
        bool all_done = count > 0;
        for (std::size_t k = 0; k < count; ++k) {
            const double lower = d + least_unsettled(k);
            if (!astar && !k && out.proof_s < 0 && std::isfinite(best[k]) && best[k] <= lower)
                out.proof_s = elapsed();
            now[k] = !done[k] && best[k] < lower && best[k] <= d;
            all_done = all_done && (done[k] || now[k]);
        }
        return all_done;
    };
    const auto close_ready = [&] {
        for (std::size_t k = 0; k < count; ++k) {
            if (!now[k]) continue;
            decide(k);
            if (field && elapsed() > limits.time_limit_s) {
                done[k] = 0;
                return false;
            }
        }
        return true;
    };
    if (dijkstra && dijkstra->radius >= 0) {
        frontier = dijkstra->radius;
        for (const auto& ref : refs)
            if (core.settled(ref.state)) consider(ref, out.dist[ref.state]);
        ready(dijkstra->radius);
        if (!close_ready()) return stop("time");
    }
    Entry top;
    const bool complete = count && std::all_of(done.begin(), done.end(), [](auto x) { return x; });
    bool broke = false;
    while (!complete && core.pop(top)) {
        if (const char* why = core.limit()) return stop(why);
        if (bounded && !needed(top)) continue;
        expanded(top.cell);
        const double d = top.cost;
        if (!astar) frontier = d;
        if (count && is_seed(top.cell)) {
            const auto first = std::lower_bound(refs.begin(), refs.end(), top.cell,
                                                [](const SeedRef& ref, std::size_t s) { return ref.state < s; });
            for (auto it = first; it != refs.end() && it->state == top.cell; ++it)
                consider(*it, d);
        }
        const bool all_done = ready(d);
        if (judging && judge_edge && edge_state(top.cell)) {
            goal_edge = true;
            const Spot at = spot(top.cell);
            const double slack = top.cell < n ? grid.cell_m * flat : 0.0;  // a cell: one cell less, at the flat bound
            for (std::size_t k = 0; k < count; ++k)
                if (!done[k] && (!now[k] || d <= best[k]) && comparisons[k].seeds.size() == 1)
                    edge_least[k] = std::min(edge_least[k],
                                             d + ((comparisons[k].seeds[0].access + reach(seed_spots[k][0], at)) - slack));
            if (dijkstra || (lazy && any_lazy_open())) {
                if (core.grow(edge_records, kMinRecords)) {
                    edge_records.push_back({top.cell, d});
                } else {
                    recording_failed = true;
                }
            }
        }
        if (recording_failed) return stop("memory");
        if (!close_ready()) return stop("time");
        if (all_done && !dijkstra) {
            broke = true;
            break;
        }
        // A later query may need paths through this final settled state.
        if (dijkstra) {
            core.settle(top.cell);
            dijkstra->radius = d;
        }
        if (!core.expand<Direction::reverse>(top, border)) return stop("memory");
        if (recording_failed) return stop("memory");
        if (all_done) {
            broke = true;
            break;
        }
    }
    out.drained = !complete && !broke;
    // The heap is empty (or every comparison decided): every state that can reach g within a comparison's
    // cost is settled.
    for (std::size_t k = 0; k < count; ++k)
        now[k] = !done[k] && std::isfinite(best[k]);
    if (!close_ready()) return stop("time");
    out.runtime_s = elapsed();
    if (count == 0) return finish();

    phase = "coverage";
    if (!astar) coverage_start = elapsed();
    if (const char* why = core.exhausted(comparisons, done, goal, goal_gap, goal_edge, edge_state))
        return stop(why);
    if (dijkstra) core.swap_frontier(*dijkstra);
    return finish();
}

JourneyResult journey(const GridView& grid, const EffortParams& params, std::size_t goal,
                      const std::vector<Comparison>& comparisons, Limits limits, const NetworkView& network,
                      Graph& graph, bool judge_edge) {
    params.check();
    if (!limits.started) limits.started = std::chrono::steady_clock::now();
    const auto elapsed = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - *limits.started).count();
    };
    const auto retained = limits.field ? limits.field->bytes() : 0;
    const std::size_t build_bytes = Graph::estimate_bytes(grid, network) + retained;
    const auto stop = [&](const char* why) {
        JourneyResult out;
        out.status = Status::kLimit;
        out.limit = why;
        out.limit_phase = "graph";
        out.peak_bytes = why == std::string_view("memory") ? 0 : build_bytes;
        out.runtime_s = elapsed();
        out.comparisons.resize(comparisons.size());
        for (auto& result : out.comparisons) {
            result.status = Status::kLimit;
            result.limit = why;
            result.limit_phase = "graph";
        }
        return out;
    };
    graph = Graph();
    if (limits.memory_limit_bytes && build_bytes > limits.memory_limit_bytes) return stop("memory");
    if (build_bytes > retained) {
        graph = Graph(grid, network, params);
        if (elapsed() > limits.time_limit_s) return stop("time");
    }
    const double graph_s = elapsed();
    JourneyResult out = journey(grid, params, goal, comparisons, limits, &graph, judge_edge);
    out.index_s += graph_s;
    out.peak_bytes = std::max(out.peak_bytes, build_bytes);
    return out;
}

namespace {

SearchResult as_walk(JourneyResult&& journey) {
    SearchResult out;
    out.expanded = journey.expanded;
    out.peak_bytes = journey.peak_bytes;
    out.runtime_s = journey.runtime_s;
    if (journey.comparisons.empty()) {
        out.status = journey.status;
        out.limit = journey.limit;
        out.limit_phase = journey.limit_phase;
    } else {
        auto& walk = journey.comparisons.front();
        // A walk reports no candidate at a limit: cost stays infinite unless kOptimal (SearchResult).
        const bool proven = walk.status == Status::kOptimal;
        if (walk.path && proven) out.path = std::move(*walk.path);
        out.search = walk.search;
        out.reopened = walk.reopened;
        out.trace = std::move(walk.trace);
        out.seeds_settled = walk.seeds_settled;
        out.status = walk.status;
        out.limit = walk.limit;
        out.limit_phase = walk.limit_phase;
        out.cost = proven ? walk.cost : kInf;
        out.elevation_gap = walk.elevation_gap;
        out.grid_edge = walk.grid_edge;
        out.edge_join = walk.edge_join;
    }
    out.dist = std::move(journey.dist);
    out.next_dir = std::move(journey.next_dir);
    out.next_state = std::move(journey.next_state);
    return out;
}

std::vector<Comparison> one_walk(const GridView& grid, std::size_t source, std::size_t goal) {
    if (goal >= grid.size() || (source != kNoCell && source >= grid.size()))
        throw std::invalid_argument("source or goal lies outside the grid");
    if (source == kNoCell) return {};
    return {Comparison{{Seed{source, 0.0}}}};
}

}  // namespace

SearchResult reverse_dijkstra(const GridView& grid, const EffortParams& params, std::size_t source,
                              std::size_t goal, const Limits& limits, const Graph* graph, bool judge_edge) {
    const auto comparisons = one_walk(grid, source, goal);
    return as_walk(journey(grid, params, goal, comparisons, limits, graph, judge_edge));
}

SearchResult walk(const GridView& grid, const EffortParams& params, std::size_t source, std::size_t goal,
                  Limits limits, const NetworkView& network, Graph& graph, bool judge_edge) {
    const auto comparisons = one_walk(grid, source, goal);
    return as_walk(journey(grid, params, goal, comparisons, limits, network, graph, judge_edge));
}

}  // namespace least_effort
