#ifndef SOCIAL_PERCEPTION__KALMAN_MODELS_HPP_
#define SOCIAL_PERCEPTION__KALMAN_MODELS_HPP_

#include <Eigen/Core>
#include <algorithm>
#include <cmath>

#include "kalman/LinearizedMeasurementModel.hpp"
#include "kalman/LinearizedSystemModel.hpp"
#include "kalman/Matrix.hpp"
#include "kalman/SquareRootBase.hpp"
#include "kalman/SquareRootExtendedKalmanFilter.hpp"
#include "social_perception/math_utils.hpp"

namespace social_perception
{

/**
 * @brief 4D Pedestrian State: [px, py, vx, vy]^T in fixed frame (e.g. odom).
 */
template<typename T>
class PedestrianState : public Kalman::Vector<T, 4>
{
public:
  KALMAN_VECTOR(PedestrianState, T, 4)

  static constexpr size_t PX = 0;
  static constexpr size_t PY = 1;
  static constexpr size_t VX = 2;
  static constexpr size_t VY = 3;

  T px() const { return (*this)[PX]; }
  T py() const { return (*this)[PY]; }
  T vx() const { return (*this)[VX]; }
  T vy() const { return (*this)[VY]; }

  T & px() { return (*this)[PX]; }
  T & py() { return (*this)[PY]; }
  T & vx() { return (*this)[VX]; }
  T & vy() { return (*this)[VY]; }
};

template<typename T>
class NoControl : public Kalman::Vector<T, 1>
{
public:
  KALMAN_VECTOR(NoControl, T, 1)
};

/**
 * @brief Constant-Velocity system model with white-acceleration process noise
 * using SquareRootBase for guaranteed positive-definite covariance propagation.
 */
template<typename T>
class ConstantVelocitySystemModel
  : public Kalman::LinearizedSystemModel<PedestrianState<T>, NoControl<T>, Kalman::SquareRootBase>
{
public:
  using State = PedestrianState<T>;
  using Control = NoControl<T>;

  ConstantVelocitySystemModel(T dt = static_cast<T>(0.1), T accel_noise_std = static_cast<T>(0.8))
  {
    configureStep(dt, accel_noise_std);
  }

  void configureStep(T dt, T accel_noise_std, T velocity_damping = static_cast<T>(1.0))
  {
    dt_ = std::clamp(dt, static_cast<T>(1e-3), static_cast<T>(2.0));
    damping_ = std::clamp(velocity_damping, static_cast<T>(0.1), static_cast<T>(1.0));
    const T sigma_a = std::max(static_cast<T>(1e-2), accel_noise_std);
    const T var_a = sigma_a * sigma_a;

    this->F.setIdentity();
    this->F(State::PX, State::VX) = dt_;
    this->F(State::PY, State::VY) = dt_;
    this->F(State::VX, State::VX) = damping_;
    this->F(State::VY, State::VY) = damping_;
    this->W.setIdentity();

    const T dt2 = dt_ * dt_;
    const T dt3 = dt2 * dt_;
    const T dt4 = dt2 * dt2;

    Kalman::Covariance<State> Q = Kalman::Covariance<State>::Zero();
    // Discrete white-noise acceleration block per axis + small regularization on diagonal
    const T q_pp = static_cast<T>(0.25) * dt4 * var_a + static_cast<T>(1e-6);
    const T q_pv = static_cast<T>(0.50) * dt3 * var_a;
    const T q_vv = dt2 * var_a + static_cast<T>(1e-5);

    Q(State::PX, State::PX) = q_pp;
    Q(State::PX, State::VX) = q_pv;
    Q(State::VX, State::PX) = q_pv;
    Q(State::VX, State::VX) = q_vv;

    Q(State::PY, State::PY) = q_pp;
    Q(State::PY, State::VY) = q_pv;
    Q(State::VY, State::PY) = q_pv;
    Q(State::VY, State::VY) = q_vv;

    if (!this->setCovariance(Q)) {
      Kalman::Covariance<State> diag_q = Kalman::Covariance<State>::Zero();
      diag_q(0, 0) = q_pp;
      diag_q(1, 1) = q_pp;
      diag_q(2, 2) = q_vv;
      diag_q(3, 3) = q_vv;
      this->setCovariance(diag_q);
    }
  }

  State f(const State & x, const Control & /*u*/) const override
  {
    State x_pred;
    x_pred.px() = x.px() + x.vx() * dt_;
    x_pred.py() = x.py() + x.vy() * dt_;
    x_pred.vx() = x.vx() * damping_;
    x_pred.vy() = x.vy() * damping_;
    return x_pred;
  }

protected:
  void updateJacobians(const State & /*x*/, const Control & /*u*/) override
  {
    // F and W are already configured in configureStep()
  }

private:
  T dt_ = static_cast<T>(0.1);
  T damping_ = static_cast<T>(1.0);
};

/**
 * @brief 2D Cartesian position measurement [px, py]^T (used for LiDAR and RGB-D refined points).
 */
template<typename T>
class CartesianPositionMeasurement : public Kalman::Vector<T, 2>
{
public:
  KALMAN_VECTOR(CartesianPositionMeasurement, T, 2)

  T px() const { return (*this)[0]; }
  T py() const { return (*this)[1]; }
  T & px() { return (*this)[0]; }
  T & py() { return (*this)[1]; }
};

template<typename T>
class CartesianPositionMeasurementModel
  : public Kalman::LinearizedMeasurementModel<
      PedestrianState<T>, CartesianPositionMeasurement<T>, Kalman::SquareRootBase>
{
public:
  using State = PedestrianState<T>;
  using Measurement = CartesianPositionMeasurement<T>;

  CartesianPositionMeasurementModel()
  {
    this->H.setZero();
    this->H(0, State::PX) = static_cast<T>(1.0);
    this->H(1, State::PY) = static_cast<T>(1.0);
    this->V.setIdentity();
    Eigen::Matrix2d R = Eigen::Matrix2d::Identity() * 0.01;
    setMeasurementCovariance(R);
  }

  void setMeasurementCovariance(const Eigen::Matrix2d & R)
  {
    const Eigen::Matrix2d R_safe = ensureBoundedSPD2x2(R, 1e-5, 25.0);
    this->setCovariance(R_safe.template cast<T>());
  }

  Measurement h(const State & x) const override
  {
    Measurement z;
    z.px() = x.px();
    z.py() = x.py();
    return z;
  }

  const Kalman::Jacobian<Measurement, State> & jacobianH() const { return this->H; }
};

/**
 * @brief Nonlinear Polar Bearing-Range measurement [azimuth, range]^T relative to a sensor origin
 * in the target frame (ideal for monocular 1.5m RGB detections and libhri face/body bearings).
 */
template<typename T>
class PolarBearingRangeMeasurement : public Kalman::Vector<T, 2>
{
public:
  KALMAN_VECTOR(PolarBearingRangeMeasurement, T, 2)

  T bearing() const { return (*this)[0]; }
  T range() const { return (*this)[1]; }
  T & bearing() { return (*this)[0]; }
  T & range() { return (*this)[1]; }
};

template<typename T>
class PolarBearingRangeMeasurementModel
  : public Kalman::LinearizedMeasurementModel<
      PedestrianState<T>, PolarBearingRangeMeasurement<T>, Kalman::SquareRootBase>
{
public:
  using State = PedestrianState<T>;
  using Measurement = PolarBearingRangeMeasurement<T>;

  PolarBearingRangeMeasurementModel(
    T sensor_x = static_cast<T>(0.0),
    T sensor_y = static_cast<T>(0.0),
    T bearing_std = static_cast<T>(0.035),
    T range_std = static_cast<T>(0.40))
  : sensor_x_(sensor_x), sensor_y_(sensor_y)
  {
    this->H.setZero();
    this->V.setIdentity();
    setNoiseStd(bearing_std, range_std);
  }

  void setSensorOrigin(T sx, T sy) noexcept
  {
    sensor_x_ = sx;
    sensor_y_ = sy;
  }

  void setNoiseStd(T bearing_std, T range_std)
  {
    Eigen::Matrix2d R = Eigen::Matrix2d::Zero();
    const double sb = std::clamp(static_cast<double>(bearing_std), 0.005, 1.5);
    const double sr = std::clamp(static_cast<double>(range_std), 0.02, 5.0);
    R(0, 0) = sb * sb;
    R(1, 1) = sr * sr;
    this->setCovariance(R.template cast<T>());
  }

  Measurement h(const State & x) const override
  {
    const T dx = x.px() - sensor_x_;
    const T dy = x.py() - sensor_y_;
    const T r = std::max(static_cast<T>(0.05), std::hypot(dx, dy));
    Measurement z;
    z.bearing() = std::atan2(dy, dx);
    z.range() = r;
    return z;
  }

  Kalman::Jacobian<Measurement, State> computeJacobianAt(const State & x) const
  {
    Kalman::Jacobian<Measurement, State> J = Kalman::Jacobian<Measurement, State>::Zero();
    const T dx = x.px() - sensor_x_;
    const T dy = x.py() - sensor_y_;
    const T r2 = std::max(static_cast<T>(2.5e-3), dx * dx + dy * dy);
    const T r = std::sqrt(r2);

    // d(atan2(dy, dx)) / d(px, py) = [-dy / r^2, dx / r^2]
    J(0, State::PX) = -dy / r2;
    J(0, State::PY) = dx / r2;
    // d(r) / d(px, py) = [dx / r, dy / r]
    J(1, State::PX) = dx / r;
    J(1, State::PY) = dy / r;
    return J;
  }

protected:
  void updateJacobians(const State & x) override
  {
    this->H = computeJacobianAt(x);
  }

private:
  T sensor_x_ = static_cast<T>(0.0);
  T sensor_y_ = static_cast<T>(0.0);
};

/**
 * @brief Numerically guarded wrapper around Kalman::SquareRootExtendedKalmanFilter<PedestrianState<double>>.
 */
class PedestrianSrEkf
{
public:
  using State = PedestrianState<double>;

  PedestrianSrEkf()
  {
    State x0;
    x0.setZero();
    init(x0, Eigen::Matrix4d::Identity() * 0.25);
  }

  void init(const State & initial_state, const Eigen::Matrix4d & initial_cov)
  {
    State safe_x = initial_state;
    if (!safe_x.allFinite()) {
      safe_x.setZero();
    }
    ekf_.init(safe_x);
    const Eigen::Matrix4d P = ensureBoundedSPD4x4(initial_cov, 1e-4, 9.0);
    ekf_.setCovariance(P);
  }

  void predict(double dt, double accel_noise_std, double velocity_damping = 1.0, double max_speed = 3.0)
  {
    if (!std::isfinite(dt) || dt <= 1e-4) {
      return;
    }
    ConstantVelocitySystemModel<double> sys(dt, accel_noise_std);
    sys.configureStep(dt, accel_noise_std, velocity_damping);
    ekf_.predict(sys);
    sanitize(max_speed);
  }

  double computeCartesianGateSquared(
    const Eigen::Vector2d & z_pos,
    const Eigen::Matrix2d & R,
    Eigen::Matrix2d * out_innovation_cov = nullptr) const
  {
    const State & x = ekf_.getState();
    const Eigen::Matrix4d P = ekf_.getCovariance();
    const Eigen::Matrix2d S = P.topLeftCorner<2, 2>() + ensureBoundedSPD2x2(R, 1e-5, 25.0);
    if (out_innovation_cov) {
      *out_innovation_cov = S;
    }
    const Eigen::Vector2d innov(z_pos.x() - x.px(), z_pos.y() - x.py());
    return safeMahalanobisSquared2D(innov, S);
  }

  void updateCartesian(
    const Eigen::Vector2d & z_pos,
    const Eigen::Matrix2d & R,
    double max_speed = 3.0)
  {
    if (!z_pos.allFinite()) {
      return;
    }
    CartesianPositionMeasurementModel<double> model;
    model.setMeasurementCovariance(R);
    CartesianPositionMeasurement<double> z;
    z.px() = z_pos.x();
    z.py() = z_pos.y();
    ekf_.update(model, z);
    sanitize(max_speed);
  }

  double computePolarGateSquared(
    double bearing_rad,
    double range_m,
    const Eigen::Vector2d & sensor_xy,
    double bearing_std,
    double range_std,
    Eigen::Matrix2d * out_innovation_cov = nullptr) const
  {
    PolarBearingRangeMeasurementModel<double> model(
      sensor_xy.x(), sensor_xy.y(), bearing_std, range_std);
    const State & x = ekf_.getState();
    const auto z_pred = model.h(x);
    const auto H = model.computeJacobianAt(x);
    const Eigen::Matrix4d P = ekf_.getCovariance();
    Eigen::Matrix2d R = Eigen::Matrix2d::Zero();
    R(0, 0) = std::max(1e-5, bearing_std * bearing_std);
    R(1, 1) = std::max(1e-4, range_std * range_std);

    const Eigen::Matrix2d S = ensureBoundedSPD2x2(H * P * H.transpose() + R, 1e-5, 25.0);
    if (out_innovation_cov) {
      *out_innovation_cov = S;
    }
    const Eigen::Vector2d innov(
      shortestAngularDistance(z_pred.bearing(), bearing_rad),
      range_m - z_pred.range());
    return safeMahalanobisSquared2D(innov, S);
  }

  void updatePolar(
    double bearing_rad,
    double range_m,
    const Eigen::Vector2d & sensor_xy,
    double bearing_std,
    double range_std,
    double max_speed = 3.0)
  {
    if (!std::isfinite(bearing_rad) || !std::isfinite(range_m) || !sensor_xy.allFinite() ||
        range_m <= 0.05)
    {
      return;
    }
    PolarBearingRangeMeasurementModel<double> model(
      sensor_xy.x(), sensor_xy.y(), bearing_std, range_std);
    const auto z_pred = model.h(ekf_.getState());

    // Unwrap measured bearing smoothly relative to predicted bearing to avoid +-pi jump inside EKF
    PolarBearingRangeMeasurement<double> z;
    z.bearing() = z_pred.bearing() + shortestAngularDistance(z_pred.bearing(), bearing_rad);
    z.range() = range_m;
    ekf_.update(model, z);
    sanitize(max_speed);
  }

  const State & state() const { return ekf_.getState(); }
  Eigen::Vector2d position() const { return Eigen::Vector2d(state().px(), state().py()); }
  Eigen::Vector2d velocity() const { return Eigen::Vector2d(state().vx(), state().vy()); }
  Eigen::Matrix4d covariance() const { return ensureBoundedSPD4x4(ekf_.getCovariance(), 1e-5, 9.0); }

private:
  void sanitize(double max_speed)
  {
    State x = ekf_.getState();
    Eigen::Matrix4d P = ekf_.getCovariance();
    bool state_modified = false;

    if (!x.allFinite()) {
      x.setZero();
      state_modified = true;
    }
    const double speed = std::hypot(x.vx(), x.vy());
    if (speed > max_speed && speed > 1e-6) {
      const double scale = max_speed / speed;
      x.vx() *= scale;
      x.vy() *= scale;
      state_modified = true;
    }

    const Eigen::Matrix4d P_safe = ensureBoundedSPD4x4(P, 1e-5, 9.0);
    if (state_modified) {
      ekf_.init(x);
    }
    ekf_.setCovariance(P_safe);
  }

  Kalman::SquareRootExtendedKalmanFilter<State> ekf_;
};

}  // namespace social_perception

#endif  // SOCIAL_PERCEPTION__KALMAN_MODELS_HPP_

