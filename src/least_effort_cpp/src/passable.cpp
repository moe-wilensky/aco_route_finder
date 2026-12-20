#include "least_effort/passable.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <thread>

namespace least_effort {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Bilinear height at fractional lattice coordinates (row y, column x); corners with zero weight are not read.
double sample(const FineView& f, double y, double x) {
    if (!(y >= 0 && x >= 0 && y <= static_cast<double>(f.rows - 1) && x <= static_cast<double>(f.cols - 1)))
        return kNaN;
    long i = static_cast<long>(std::floor(y)), j = static_cast<long>(std::floor(x));
    double fy = y - i, fx = x - j;
    if (i == static_cast<long>(f.rows) - 1 && i > 0) { --i; fy = 1.0; }
    if (j == static_cast<long>(f.cols) - 1 && j > 0) { --j; fx = 1.0; }
    double total = 0.0;
    for (int di : {0, 1}) {
        const double wy = di ? fy : 1.0 - fy;
        if (wy == 0.0) continue;
        for (int dj : {0, 1}) {
            const double w = wy * (dj ? fx : 1.0 - fx);
            if (w == 0.0) continue;
            const float z = f.z[static_cast<std::size_t>(i + di) * f.cols + static_cast<std::size_t>(j + dj)];
            if (std::isnan(z)) return kNaN;
            total += w * z;
        }
    }
    return total;
}

// Move bits per node: bit e (0-7) the move in direction e is allowed, bit 8 + e it could not be measured.
std::vector<std::uint16_t> move_bits(const FineView& f, const PassableParams& p, int threads) {
    std::vector<std::uint16_t> bits(f.rows * f.cols, 0);
    const auto work = [&](std::size_t first, std::size_t last) {
        for (std::size_t i = first; i < last; ++i)
            for (std::size_t j = 0; j < f.cols; ++j) {
                std::uint16_t b = 0;
                for (int e = 0; e < kDirections; ++e) {
                    const long qi = static_cast<long>(i) + kDr[e], qj = static_cast<long>(j) + kDc[e];
                    const double g = (qi < 0 || qj < 0 || qi >= static_cast<long>(f.rows) || qj >= static_cast<long>(f.cols))
                                         ? kNaN : fine_grade(f, p, static_cast<long>(i), static_cast<long>(j), e);
                    if (std::isnan(g)) b |= static_cast<std::uint16_t>(1u << (8 + e));
                    else if (g <= p.max_uphill_grade && g >= -p.max_downhill_grade) b |= static_cast<std::uint16_t>(1u << e);
                }
                bits[i * f.cols + j] = b;
            }
    };
    const std::size_t n = std::max(1, threads);
    std::vector<std::thread> pool;
    const std::size_t chunk = (f.rows + n - 1) / n;
    for (std::size_t t = 0; t < n && t * chunk < f.rows; ++t)
        pool.emplace_back(work, t * chunk, std::min(f.rows, (t + 1) * chunk));
    for (auto& th : pool) th.join();
    return bits;
}

struct Cells {
    std::array<long, 4> r{}, c{};
    int n = 0;
    void add(long rr, long cc) { r[n] = rr; c[n] = cc; ++n; }
};

// The cells a step touches: its two ends, a diagonal's two corners, a knight move's two interior cells (in
// least_effort.contract.TerrainGrid.interior's order).
Cells corridor(long r, long c, int dir) {
    Cells out;
    const int dr = kDr[dir], dc = kDc[dir];
    out.add(r, c);
    out.add(r + dr, c + dc);
    if (dir < kDirections) {
        if (dr != 0 && dc != 0) { out.add(r, c + dc); out.add(r + dr, c); }
    } else if (std::abs(dr) == 2) {
        out.add(r + dr / 2, c);
        out.add(r + dr / 2, c + dc);
    } else {
        out.add(r, c + dc / 2);
        out.add(r + dr, c + dc / 2);
    }
    return out;
}

enum class Verdict { kPassable, kClosed, kUnknown };

struct Scratch {
    std::vector<char> member;
    std::vector<std::uint32_t> stamp;
    std::uint32_t round = 0;
    std::vector<long> queue;
    std::vector<long> unmeasured;  // targets of moves that could not be measured
};

Verdict judge(const FineView& f, const std::vector<std::uint16_t>& bits, long r, long c, int dir, Scratch& s) {
    const Cells cells = corridor(r, c, dir);
    const long k = f.k;
    long i_lo = std::numeric_limits<long>::max(), i_hi = std::numeric_limits<long>::min(), j_lo = i_lo, j_hi = i_hi;
    for (int q = 0; q < cells.n; ++q) {
        i_lo = std::min(i_lo, (cells.r[q] - f.row0) * k);
        i_hi = std::max(i_hi, (cells.r[q] - f.row0 + 1) * k);
        j_lo = std::min(j_lo, (cells.c[q] - f.col0) * k);
        j_hi = std::max(j_hi, (cells.c[q] - f.col0 + 1) * k);
    }
    if (i_lo < 0 || j_lo < 0 || i_hi >= static_cast<long>(f.rows) || j_hi >= static_cast<long>(f.cols))
        return Verdict::kUnknown;
    const long h = i_hi - i_lo + 1, w = j_hi - j_lo + 1;
    const long si = (r - f.row0) * k + k / 2 - i_lo, sj = (c - f.col0) * k + k / 2 - j_lo;
    const long gi = (r + kDr[dir] - f.row0) * k + k / 2 - i_lo, gj = (c + kDc[dir] - f.col0) * k + k / 2 - j_lo;
    const auto bit = [&](long i, long j) { return bits[static_cast<std::size_t>(i + i_lo) * f.cols + static_cast<std::size_t>(j + j_lo)]; };
    // No move from the start can be measured: none reaches a node, each leads to an unreached one.
    if ((bit(si, sj) >> 8) == 0xFF) return Verdict::kUnknown;
    // An ordinary step's corridor is its bounding box; a knight move's is an L of four cells.
    const bool box = dir < kDirections;
    if (!box) {
        s.member.assign(static_cast<std::size_t>(h * w), 0);
        for (int q = 0; q < cells.n; ++q) {
            const long a = (cells.r[q] - f.row0) * k - i_lo, b = (cells.c[q] - f.col0) * k - j_lo;
            for (long i = a; i <= a + k; ++i)
                std::fill_n(s.member.begin() + i * w + b, k + 1, 1);
        }
    }
    const auto member = [&](long node) { return box || s.member[static_cast<std::size_t>(node)]; };
    const auto direction = [](long di, long dj) {
        for (int e = 0; e < kDirections; ++e)
            if (kDr[e] == di && kDc[e] == dj) return e;
        return -1;
    };
    // Quick accept: the 8-connected line of nodes between the centres (Bresenham).
    {
        long i = si, j = sj;
        const long di = std::abs(gi - si), dj = std::abs(gj - sj), sy = gi > si ? 1 : -1, sx = gj > sj ? 1 : -1;
        long err = dj - di;
        bool ok = true;
        while ((i != gi || j != gj) && ok) {
            const long e2 = 2 * err;
            long ni = i, nj = j;
            if (e2 > -di) { err -= di; nj += sx; }
            if (e2 < dj) { err += dj; ni += sy; }
            const int e = direction(ni - i, nj - j);
            ok = member(ni * w + nj) && (bit(i, j) >> e & 1u);
            i = ni;
            j = nj;
        }
        if (ok) return Verdict::kPassable;
    }
    // Breadth-first over allowed moves inside the corridor.
    if (s.stamp.size() < static_cast<std::size_t>(h * w)) s.stamp.assign(static_cast<std::size_t>(h * w), 0);
    if (++s.round == 0) {
        std::fill(s.stamp.begin(), s.stamp.end(), 0);
        s.round = 1;
    }
    s.queue.clear();
    s.unmeasured.clear();
    s.queue.push_back(si * w + sj);
    s.stamp[static_cast<std::size_t>(si * w + sj)] = s.round;
    for (std::size_t head = 0; head < s.queue.size(); ++head) {
        const long node = s.queue[head], i = node / w, j = node % w;
        const std::uint16_t b = bit(i, j);
        for (int e = 0; e < kDirections; ++e) {
            const long ni = i + kDr[e], nj = j + kDc[e];
            if (ni < 0 || nj < 0 || ni >= h || nj >= w) continue;
            const long next = ni * w + nj;
            if (!member(next) || s.stamp[static_cast<std::size_t>(next)] == s.round) continue;
            if (b >> (8 + e) & 1u) { s.unmeasured.push_back(next); continue; }
            if (!(b >> e & 1u)) continue;
            if (ni == gi && nj == gj) return Verdict::kPassable;
            s.stamp[static_cast<std::size_t>(next)] = s.round;
            s.queue.push_back(next);
        }
    }
    // Unknown when a move that could not be measured leads to a node the allowed moves never reached: a path
    // might pass there. (Judged on the final reached set, so the verdict does not depend on the visiting order.)
    for (const long node : s.unmeasured)
        if (s.stamp[static_cast<std::size_t>(node)] != s.round) return Verdict::kUnknown;
    return Verdict::kClosed;
}

}  // namespace

double fine_grade(const FineView& fine, const PassableParams& params, long i, long j, int e) {
    const double dr = kDr[e], dc = kDc[e], len = std::hypot(dr, dc);
    const double y = i + dr / 2, x = j + dc / 2, oy = params.half_window * dr / len, ox = params.half_window * dc / len;
    const double ahead = sample(fine, y + oy, x + ox), behind = sample(fine, y - oy, x - ox);
    return (ahead - behind) / (2.0 * params.half_window * params.spacing_m);
}

StepFlags passable_steps(const GridView& grid, const FineView& fine, const PassableParams& params, long r0, long r1,
                         long c0, long c1, int threads) {
    if (fine.k < 2 || fine.k % 2) throw std::invalid_argument("the fine lattice needs an even number of intervals per cell");
    if (!(params.half_window > 0) || !(params.spacing_m > 0) || !(params.max_uphill_grade > 0) || !(params.max_downhill_grade > 0))
        throw std::invalid_argument("window, spacing and grade limits must be positive");
    if (r0 < 0 || c0 < 0 || r1 > static_cast<long>(grid.rows) || c1 > static_cast<long>(grid.cols) || r0 > r1 || c0 > c1)
        throw std::invalid_argument("the cells must lie inside the grid");
    GridView plain = grid;
    plain.closed_steps = nullptr;
    const auto bits = move_bits(fine, params, threads);
    StepFlags out;
    const std::size_t width = static_cast<std::size_t>(c1 - c0), height = static_cast<std::size_t>(r1 - r0);
    out.closed.assign(width * height, 0);
    out.unknown.assign(width * height, 0);
    const auto work = [&](long first, long last) {
        Scratch scratch;
        for (long r = first; r < last; ++r)
            for (long c = c0; c < c1; ++c) {
                const std::size_t at = static_cast<std::size_t>(r - r0) * width + static_cast<std::size_t>(c - c0);
                for (int dir = 0; dir < grid.directions; ++dir) {
                    if (!grid.inside(r + kDr[dir], c + kDc[dir]) || !step_open(plain, r, c, dir)) continue;
                    const Verdict v = judge(fine, bits, r, c, dir, scratch);
                    if (v == Verdict::kClosed) out.closed[at] |= static_cast<std::uint16_t>(1u << dir);
                    else if (v == Verdict::kUnknown) out.unknown[at] |= static_cast<std::uint16_t>(1u << dir);
                }
            }
    };
    const long n = std::max(1, threads), chunk = (static_cast<long>(height) + n - 1) / n;
    std::vector<std::thread> pool;
    for (long t = 0; t < n && r0 + t * chunk < r1; ++t)
        pool.emplace_back(work, r0 + t * chunk, std::min(r1, r0 + (t + 1) * chunk));
    for (auto& th : pool) th.join();
    return out;
}

}  // namespace least_effort
