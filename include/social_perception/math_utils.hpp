#ifndef SOCIAL_PERCEPTION__MATH_UTILS_HPP_
#define SOCIAL_PERCEPTION__MATH_UTILS_HPP_

#include <Eigen/Core>
#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace social_perception
{

constexpr double kEps = 1e-9;
constexpr double kCovMinDiag = 1e-6;
constexpr double kCovMaxDiag = 25.0;

/**
 * @brief Normalize angle to [-pi, pi] safely even for large magnitudes; returns 0.0 on NaN/Inf.
 */
inline double normalizeAngle(double angle) noexcept
{
  if (!std::isfinite(angle)) {
    return 0.0;
  }
  return std::atan2(std::sin(angle), std::cos(angle));
}

/**
 * @brief Shortest signed angular difference target - source in [-pi, pi].
 */
inline double shortestAngularDistance(double source, double target) noexcept
{
  return normalizeAngle(target - source);
}

/**
 * @brief Ensure a 2x2 matrix is finite, symmetric, and bounded positive-definite.
 */
inline Eigen::Matrix2d ensureBoundedSPD2x2(
  const Eigen::Matrix2d & mat,
  double min_eig = kCovMinDiag,
  double max_eig = kCovMaxDiag) noexcept
{
  if (!mat.allFinite()) {
    return Eigen::Matrix2d::Identity() * std::clamp(0.1, min_eig, max_eig);
  }
  Eigen::Matrix2d sym = 0.5 * (mat + mat.transpose());
  // Closed-form eigendecomposition of symmetric 2x2 matrix
  const double trace = sym(0, 0) + sym(1, 1);
  const double diff = sym(0, 0) - sym(1, 1);
  const double disc = std::hypot(diff, 2.0 * sym(0, 1));
  double l1 = 0.5 * (trace + disc);
  double l2 = 0.5 * (trace - disc);

  l1 = std::clamp(l1, min_eig, max_eig);
  l2 = std::clamp(l2, min_eig, max_eig);

  if (disc < 1e-12) {
    return Eigen::Matrix2d::Identity() * l1;
  }

  double vx = diff + disc;
  double vy = 2.0 * sym(0, 1);
  const double vnorm = std::hypot(vx, vy);
  if (vnorm < 1e-12) {
    Eigen::Matrix2d diag = Eigen::Matrix2d::Zero();
    diag(0, 0) = std::clamp(sym(0, 0), min_eig, max_eig);
    diag(1, 1) = std::clamp(sym(1, 1), min_eig, max_eig);
    return diag;
  }
  vx /= vnorm;
  vy /= vnorm;

  Eigen::Matrix2d Q;
  Q << vx, -vy,
       vy,  vx;
  Eigen::DiagonalMatrix<double, 2> D(l1, l2);
  return Q * D * Q.transpose();
}

/**
 * @brief Ensure a 4x4 covariance matrix is finite, symmetric, and bounded SPD.
 */
inline Eigen::Matrix4d ensureBoundedSPD4x4(
  const Eigen::Matrix4d & mat,
  double min_diag = kCovMinDiag,
  double max_diag = kCovMaxDiag) noexcept
{
  if (!mat.allFinite()) {
    return Eigen::Matrix4d::Identity() * 0.25;
  }
  Eigen::Matrix4d sym = 0.5 * (mat + mat.transpose());
  for (int i = 0; i < 4; ++i) {
    sym(i, i) = std::clamp(sym(i, i), min_diag, max_diag);
  }
  Eigen::LLT<Eigen::Matrix4d> llt(sym);
  if (llt.info() != Eigen::Success) {
    Eigen::Matrix4d reg = Eigen::Matrix4d::Zero();
    for (int i = 0; i < 4; ++i) {
      reg(i, i) = std::clamp(sym(i, i), std::max(min_diag, 1e-4), max_diag);
    }
    return reg;
  }
  return sym;
}

/**
 * @brief Safe 2D squared Mahalanobis distance r^T S^{-1} r without raw matrix inverse.
 */
inline double safeMahalanobisSquared2D(
  const Eigen::Vector2d & innovation,
  const Eigen::Matrix2d & innovation_cov) noexcept
{
  if (!innovation.allFinite() || !innovation_cov.allFinite()) {
    return std::numeric_limits<double>::infinity();
  }
  const Eigen::Matrix2d S = ensureBoundedSPD2x2(innovation_cov, 1e-6, 1e4);
  Eigen::LLT<Eigen::Matrix2d> llt(S);
  if (llt.info() != Eigen::Success) {
    return std::numeric_limits<double>::infinity();
  }
  const Eigen::Vector2d z = llt.matrixL().solve(innovation);
  const double d2 = z.squaredNorm();
  return std::isfinite(d2) ? d2 : std::numeric_limits<double>::infinity();
}

/**
 * @brief Safe log-determinant of a 2x2 SPD matrix.
 */
inline double safeLogDet2D(const Eigen::Matrix2d & cov) noexcept
{
  const Eigen::Matrix2d S = ensureBoundedSPD2x2(cov, 1e-6, 1e4);
  Eigen::LLT<Eigen::Matrix2d> llt(S);
  if (llt.info() != Eigen::Success) {
    return 0.0;
  }
  const auto & L = llt.matrixL();
  return 2.0 * (std::log(std::max(1e-9, L(0, 0))) + std::log(std::max(1e-9, L(1, 1))));
}

/**
 * @brief Intersect a 3D ray p(t) = origin + t * dir_unit (expressed in a ground-aligned frame
 * where the floor is at z = ground_z) with the ground plane.
 * Returns std::nullopt if the ray points upwards/parallel or exceeds max_range.
 */
inline std::optional<Eigen::Vector3d> intersectRayWithGroundPlane(
  const Eigen::Vector3d & ray_origin,
  const Eigen::Vector3d & ray_dir,
  double ground_z = 0.0,
  double max_range = 12.0,
  double min_downward_slope = 1e-3) noexcept
{
  if (!ray_origin.allFinite() || !ray_dir.allFinite()) {
    return std::nullopt;
  }
  const double norm = ray_dir.norm();
  if (norm < kEps) {
    return std::nullopt;
  }
  const Eigen::Vector3d dir = ray_dir / norm;
  const double dz = ground_z - ray_origin.z();

  // Camera above ground (dz < 0) requires dir.z() < -min_downward_slope
  if (std::abs(dir.z()) < min_downward_slope) {
    return std::nullopt;
  }
  const double t = dz / dir.z();
  if (!std::isfinite(t) || t <= 0.05 || t > max_range) {
    return std::nullopt;
  }
  const Eigen::Vector3d hit = ray_origin + t * dir;
  if (!hit.allFinite() || std::hypot(hit.x() - ray_origin.x(), hit.y() - ray_origin.y()) > max_range) {
    return std::nullopt;
  }
  return hit;
}

}  // namespace social_perception

#endif  // SOCIAL_PERCEPTION__MATH_UTILS_HPP_

