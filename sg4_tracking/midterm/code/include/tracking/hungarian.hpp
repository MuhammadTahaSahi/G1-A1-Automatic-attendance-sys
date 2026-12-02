#pragma once
#include <vector>
namespace tracking {
// -1 means unmatched. Invalid/expensive edges are excluded BEFORE optimization.
std::vector<int> assign(const std::vector<std::vector<double>>& costs, double max_cost);
}

