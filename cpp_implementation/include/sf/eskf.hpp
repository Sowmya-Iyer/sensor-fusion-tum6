#pragma once
/// Error-state Kalman filter for IMU + visual odometry + absolute pose fixes, with stochastic cloning.
///
///  Nominal state : p, v (world, z-up), R (body -> world), ba, bg
///  Error state   : [dp, dv, dtheta, dba, dbg | dp_c, dtheta_c]   (15 + 6 clone = 21)
///                  dtheta is a LOCAL attitude error:  R_true = R_hat * Exp(dtheta)
///
///  - IMU propagated sample by sample (zero-order hold), continuous-time noise densities.
///  - VO fused as a RELATIVE pose between the pose cloned at the VO source frame and the current pose;
///    the clone/current cross-covariance is kept in P, so VO information is never double counted.
///  - Absolute fixes are ordinary 6-DoF pose updates.
///  - Optional chi-square gate (hard) and Huber weighting (soft) per update.

#include "sf/geometry.hpp"

#include <array>
#include <optional>
#include <vector>

namespace sf
{
   struct ImuNoise
   {
      double sigma_a  = 0.0028;    ///< accel white noise      [m/s^2/sqrt(Hz)]
      double sigma_g  = 0.00016;   ///< gyro white noise       [rad/s/sqrt(Hz)]
      double sigma_ba = 0.00086;   ///< accel bias random walk [m/s^3/sqrt(Hz)]
      double sigma_bg = 0.000022;  ///< gyro bias random walk  [rad/s^2/sqrt(Hz)]
   };

   struct UpdateOptions
   {
      std::optional<double> gate;     ///< reject when NIS > gate (e.g. 12.59 = chi2 95 %, 6 dof)
      std::optional<double> huber_k;  ///< inflate R by d/k when the Mahalanobis distance d > k
   };

   struct UpdateResult
   {
      double nis      = 0.0;
      bool   accepted = false;
   };

   class Eskf
   {
   public:
      static constexpr int N = 21;
      using VecN  = Eigen::Matrix<double, N, 1>;
      using MatN  = Eigen::Matrix<double, N, N>;
      using Mat6N = Eigen::Matrix<double, 6, N>;

      /// P0 = initial variances of (p, v, theta, ba, bg)
      Eskf(const Vec3& p, const Mat3& R, const Vec3& v, const Vec3& ba, const Vec3& bg, const ImuNoise& noise,
           const std::array<double, 5>& P0 = { 1e-4, 0.25, 1e-4, 0.04, 1e-4 }, double gravity = kGravity);

      /// One IMU interval: specific force f and angular rate w (body frame, raw, bias not removed).
      void propagate(const Vec3& f, const Vec3& w, double dt);

      /// Replace the clone with the current pose (marginalises the previous clone).
      void clone(long frame_id);

      /// D: body-frame displacement from the cloned frame to now (T_clone^-1 * T_now).
      UpdateResult updateVo(const Mat4& D, const Mat6& Rm, const UpdateOptions& opt = {});

      /// A: absolute world pose of the body.
      UpdateResult updateAbs(const Mat4& A, const Mat6& Rm, const UpdateOptions& opt = {});

      Mat4   pose() const { return makePose(R_, p_); }
      Mat4   clonePose() const { return makePose(Rc_, pc_); }
      Mat6   poseCov() const;
      double nees(const Mat4& T_gt) const;
      long   cloneId() const { return clone_id_; }

      const Vec3& p() const { return p_; }
      const Vec3& v() const { return v_; }
      const Mat3& R() const { return R_; }
      const Vec3& ba() const { return ba_; }
      const Vec3& bg() const { return bg_; }
      const MatN& P() const { return P_; }

      std::vector<double> vo_nis, abs_nis;
      int                 vo_rejected  = 0;
      int                 abs_rejected = 0;

   private:
      UpdateResult update(const Vec6& r, const Mat6N& H, Mat6 Rm, const UpdateOptions& opt);
      void         inject(const VecN& dx);

      Vec3     p_, v_, ba_, bg_, g_;
      Mat3     R_;
      Vec3     pc_;
      Mat3     Rc_;
      long     clone_id_ = -1;
      MatN     P_        = MatN::Zero();
      ImuNoise q_;
   };
}
