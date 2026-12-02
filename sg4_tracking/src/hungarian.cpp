#include "tracking/hungarian.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tracking {
std::vector<int> assign(const std::vector<std::vector<double>>& costs, double max_cost) {
    if (!std::isfinite(max_cost) || max_cost < 0) throw std::invalid_argument("invalid assignment threshold");
    const int n = static_cast<int>(costs.size());
    if (!n) return {};
    const int real_columns = static_cast<int>(costs.front().size());
    for (const auto& row : costs) if (static_cast<int>(row.size()) != real_columns) throw std::invalid_argument("ragged cost matrix");
    // Each row gets a dummy column. A large unmatched penalty maximizes valid
    // match count first, then minimizes cost; gated edges can never steal a match.
    const int m = real_columns + n;
    const double unmatched = (n + 1.0) * (max_cost + 1.0);
    const double forbidden = unmatched * (n + 2.0);
    auto value = [&](int row, int col) {
        if (col >= real_columns) return unmatched;
        const double c = costs[row][col];
        return std::isfinite(c) && c >= 0 && c <= max_cost ? c : forbidden;
    };
    std::vector<double> u(n + 1), v(m + 1);
    std::vector<int> p(m + 1), way(m + 1);
    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(m + 1, std::numeric_limits<double>::infinity());
        std::vector<bool> used(m + 1, false);
        do {
            used[j0] = true;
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
    std::vector<int> result(n, -1);
    for (int j = 1; j <= real_columns; ++j)
        if (p[j] && value(p[j] - 1, j - 1) < unmatched) result[p[j] - 1] = j - 1;
    return result;
}
}

