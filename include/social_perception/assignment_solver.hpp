#ifndef SOCIAL_PERCEPTION__ASSIGNMENT_SOLVER_HPP_
#define SOCIAL_PERCEPTION__ASSIGNMENT_SOLVER_HPP_

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace social_perception
{

constexpr double kForbiddenCost = 1e9;

struct LinearAssignmentSolution
{
  bool feasible = false;
  double total_cost = std::numeric_limits<double>::infinity();
  std::vector<int> row_to_col;  // Size = num_rows, each entry in [0, num_cols-1]
};

/**
 * @brief Exact O(N^3) Hungarian / Jonker-Volgenant algorithm for rectangular cost matrices
 * (num_rows <= num_cols), completely bounded in iterations and guarded against NaN/Inf.
 * Every row i in [0, num_rows-1] is assigned to a distinct column j in [0, num_cols-1].
 */
class AssignmentSolver
{
public:
  static LinearAssignmentSolution solveMinCost(const Eigen::MatrixXd & cost_matrix)
  {
    LinearAssignmentSolution sol;
    const int n = static_cast<int>(cost_matrix.rows());
    const int m = static_cast<int>(cost_matrix.cols());
    if (n == 0) {
      sol.feasible = true;
      sol.total_cost = 0.0;
      return sol;
    }
    if (m < n) {
      return sol;
    }

    // 1-indexed arrays for classic potential-based shortest augmenting path Hungarian
    std::vector<double> u(static_cast<size_t>(n + 1), 0.0);
    std::vector<double> v(static_cast<size_t>(m + 1), 0.0);
    std::vector<int> p(static_cast<size_t>(m + 1), 0);
    std::vector<int> way(static_cast<size_t>(m + 1), 0);

    auto safeCost = [&cost_matrix](int r0, int c0) -> double {
      const double val = cost_matrix(r0, c0);
      if (!std::isfinite(val) || val >= kForbiddenCost) {
        return kForbiddenCost;
      }
      return std::max(-1e7, val);
    };

    for (int i = 1; i <= n; ++i) {
      p[0] = i;
      int j0 = 0;
      std::vector<double> minv(static_cast<size_t>(m + 1), std::numeric_limits<double>::max() * 0.1);
      std::vector<bool> used(static_cast<size_t>(m + 1), false);

      int guard_iters = 0;
      const int max_iters = m + 4;
      do {
        used[static_cast<size_t>(j0)] = true;
        int i0 = p[static_cast<size_t>(j0)];
        double delta = std::numeric_limits<double>::max() * 0.1;
        int j1 = -1;

        for (int j = 1; j <= m; ++j) {
          if (!used[static_cast<size_t>(j)]) {
            const double cur =
              safeCost(i0 - 1, j - 1) - u[static_cast<size_t>(i0)] - v[static_cast<size_t>(j)];
            if (cur < minv[static_cast<size_t>(j)]) {
              minv[static_cast<size_t>(j)] = cur;
              way[static_cast<size_t>(j)] = j0;
            }
            if (minv[static_cast<size_t>(j)] < delta) {
              delta = minv[static_cast<size_t>(j)];
              j1 = j;
            }
          }
        }

        if (j1 < 0 || !std::isfinite(delta)) {
          return sol;
        }

        for (int j = 0; j <= m; ++j) {
          if (used[static_cast<size_t>(j)]) {
            u[static_cast<size_t>(p[static_cast<size_t>(j)])] += delta;
            v[static_cast<size_t>(j)] -= delta;
          } else {
            minv[static_cast<size_t>(j)] -= delta;
          }
        }
        j0 = j1;
        if (++guard_iters > max_iters) {
          return sol;
        }
      } while (p[static_cast<size_t>(j0)] != 0);

      int guard_back = 0;
      do {
        const int j1 = way[static_cast<size_t>(j0)];
        p[static_cast<size_t>(j0)] = p[static_cast<size_t>(j1)];
        j0 = j1;
        if (++guard_back > max_iters) {
          return sol;
        }
      } while (j0 != 0);
    }

    sol.row_to_col.assign(static_cast<size_t>(n), -1);
    for (int j = 1; j <= m; ++j) {
      const int row1 = p[static_cast<size_t>(j)];
      if (row1 >= 1 && row1 <= n) {
        sol.row_to_col[static_cast<size_t>(row1 - 1)] = j - 1;
      }
    }

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
      const int col = sol.row_to_col[static_cast<size_t>(i)];
      if (col < 0 || col >= m) {
        return LinearAssignmentSolution{};
      }
      const double c = safeCost(i, col);
      if (c >= kForbiddenCost * 0.5) {
        return LinearAssignmentSolution{};
      }
      sum += c;
    }

    sol.feasible = true;
    sol.total_cost = sum;
    return sol;
  }

  /**
   * @brief Murty's K-best linear assignment algorithm for MHT global hypothesis generation.
   * Partitions the solution space cleanly into disjoint constrained subproblems.
   */
  static std::vector<LinearAssignmentSolution> solveKBest(
    const Eigen::MatrixXd & base_cost_matrix,
    int k_best)
  {
    std::vector<LinearAssignmentSolution> results;
    if (k_best <= 0) {
      return results;
    }

    const auto root_sol = solveMinCost(base_cost_matrix);
    if (!root_sol.feasible) {
      return results;
    }
    if (base_cost_matrix.rows() == 0 || k_best == 1) {
      results.push_back(root_sol);
      return results;
    }

    struct SubproblemNode
    {
      Eigen::MatrixXd cost_mat;
      LinearAssignmentSolution best_sol;
      bool operator>(const SubproblemNode & other) const
      {
        return best_sol.total_cost > other.best_sol.total_cost;
      }
    };

    std::priority_queue<SubproblemNode, std::vector<SubproblemNode>, std::greater<SubproblemNode>> pq;
    pq.push({base_cost_matrix, root_sol});

    const int n = static_cast<int>(base_cost_matrix.rows());
    const int m = static_cast<int>(base_cost_matrix.cols());

    while (!pq.empty() && static_cast<int>(results.size()) < k_best) {
      SubproblemNode curr = pq.top();
      pq.pop();
      results.push_back(curr.best_sol);

      if (static_cast<int>(results.size()) >= k_best) {
        break;
      }

      Eigen::MatrixXd working_mat = curr.cost_mat;
      for (int r = 0; r < n; ++r) {
        const int assigned_c = curr.best_sol.row_to_col[static_cast<size_t>(r)];
        const double saved_cost = working_mat(r, assigned_c);
        if (saved_cost >= kForbiddenCost * 0.5) {
          continue;
        }

        // Branch 1: Forbid (r, assigned_c)
        Eigen::MatrixXd child_mat = working_mat;
        child_mat(r, assigned_c) = kForbiddenCost;
        const auto child_sol = solveMinCost(child_mat);
        if (child_sol.feasible) {
          pq.push({std::move(child_mat), child_sol});
        }

        // Fix (r, assigned_c) for subsequent partitions by forbidding all other cols in row r
        // and all other rows in col assigned_c
        for (int c = 0; c < m; ++c) {
          if (c != assigned_c) {
            working_mat(r, c) = kForbiddenCost;
          }
        }
        for (int r2 = r + 1; r2 < n; ++r2) {
          working_mat(r2, assigned_c) = kForbiddenCost;
        }
      }
    }

    return results;
  }
};

}  // namespace social_perception

#endif  // SOCIAL_PERCEPTION__ASSIGNMENT_SOLVER_HPP_

