#include "tracking/hungarian.hpp"
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace tracking {
namespace {
// Dense Hungarian (Jonker-Volgenant style potentials) on one component.
// cost[r*cols+c] is either a valid edge cost or +inf. Each row gets a dummy
// column with a large unmatched penalty, so the solver maximizes the valid
// match count first and then minimizes the summed cost. Gated (+inf) edges are
// replaced by a "forbidden" value larger than any number of unmatched rows, so
// they can never steal a valid pairing.
void solve(const std::vector<double>& cost, int n, int real_columns, double max_cost,
           std::vector<int>& result) {
    const int m = real_columns + n;
    const double unmatched = (n + 1.0) * (max_cost + 1.0);
    const double forbidden = unmatched * (n + 2.0);
    auto value = [&](int row, int col) {
        if (col >= real_columns) return unmatched;
        const double c = cost[static_cast<std::size_t>(row) * real_columns + col];
        return std::isfinite(c) ? c : forbidden;
    };
    std::vector<double> u(n + 1, 0.0), v(m + 1, 0.0), minv(m + 1);
    std::vector<int> p(m + 1, 0), way(m + 1, 0);
    std::vector<char> used(m + 1);
    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::fill(minv.begin(), minv.end(), std::numeric_limits<double>::infinity());
        std::fill(used.begin(), used.end(), 0);
        do {
            used[j0] = 1;
            const int i0 = p[j0];
            double delta = std::numeric_limits<double>::infinity();
            int j1 = 0;
            for (int j = 1; j <= m; ++j) if (!used[j]) {
                const double cur = value(i0 - 1, j - 1) - u[i0] - v[j];
                if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
                if (minv[j] < delta) { delta = minv[j]; j1 = j; }
            }
            for (int j = 0; j <= m; ++j) {
                if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
                else minv[j] -= delta;
            }
            j0 = j1;
        } while (p[j0] != 0);
        do { const int j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
    }
    result.assign(n, -1);
    for (int j = 1; j <= real_columns; ++j)
        if (p[j] && value(p[j] - 1, j - 1) < unmatched) result[p[j] - 1] = j - 1;
}

int find(std::vector<int>& parent, int x) {
    while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
}
} // namespace

std::vector<int> assign(const std::vector<std::vector<double>>& costs, double max_cost) {
    if (!std::isfinite(max_cost) || max_cost < 0) throw std::invalid_argument("invalid assignment threshold");
    const int n = static_cast<int>(costs.size());
    if (!n) return {};
    const int columns = static_cast<int>(costs.front().size());
    for (const auto& row : costs) if (static_cast<int>(row.size()) != columns) throw std::invalid_argument("ragged cost matrix");
    std::vector<int> result(n, -1);
    auto valid = [&](int r, int c) { const double x = costs[r][c]; return std::isfinite(x) && x >= 0 && x <= max_cost; };

    // The objective (most valid matches, then least cost) is a sum over the
    // connected components of the valid-edge graph, so each component can be
    // solved on its own. In a classroom most faces gate only against their own
    // track, which turns one large cubic solve into many tiny ones.
    std::vector<int> parent(n + columns);
    std::iota(parent.begin(), parent.end(), 0);
    std::vector<int> degree(n, 0);
    for (int r = 0; r < n; ++r) for (int c = 0; c < columns; ++c) if (valid(r, c)) {
        ++degree[r];
        const int a = find(parent, r), b = find(parent, n + c);
        if (a != b) parent[a] = b;
    }
    std::vector<int> component_of(n + columns, -1);
    std::vector<std::vector<int>> rows, cols;
    for (int r = 0; r < n; ++r) {
        if (!degree[r]) continue;
        const int root = find(parent, r);
        if (component_of[root] < 0) { component_of[root] = static_cast<int>(rows.size()); rows.emplace_back(); cols.emplace_back(); }
        rows[component_of[root]].push_back(r);
    }
    for (int c = 0; c < columns; ++c) {
        const int root = find(parent, n + c);
        if (component_of[root] >= 0) cols[component_of[root]].push_back(c);
    }
    std::vector<double> dense;
    std::vector<int> local;
    for (std::size_t k = 0; k < rows.size(); ++k) {
        const auto& rs = rows[k];
        const auto& cs = cols[k];
        if (rs.size() == 1 && cs.size() == 1) { result[rs[0]] = cs[0]; continue; }
        dense.assign(rs.size() * cs.size(), std::numeric_limits<double>::infinity());
        for (std::size_t i = 0; i < rs.size(); ++i) for (std::size_t j = 0; j < cs.size(); ++j)
            if (valid(rs[i], cs[j])) dense[i * cs.size() + j] = costs[rs[i]][cs[j]];
        solve(dense, static_cast<int>(rs.size()), static_cast<int>(cs.size()), max_cost, local);
        for (std::size_t i = 0; i < rs.size(); ++i) if (local[i] >= 0) result[rs[i]] = cs[static_cast<std::size_t>(local[i])];
    }
    return result;
}
} // namespace tracking
