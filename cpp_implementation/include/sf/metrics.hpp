#pragma once
/// Trajectory error metrics (TUM / evo conventions).

#include "sf/geometry.hpp"

#include <vector>

namespace sf
{
   struct TrajectoryErrors
   {
      double ate_rmse     = 0.0;   ///< [m]
      double rot_rmse_deg = 0.0;
      double rpe_t_rmse   = 0.0;   ///< over rpe_dt seconds [m]
      double rpe_r_rmse   = 0.0;   ///< [deg]
      double final_err    = 0.0;   ///< unaligned endpoint error [m]
      int    n            = 0;
   };

   /// align = true: SE(3) Umeyama alignment of positions before ATE (no scale).
   TrajectoryErrors evaluate(const std::vector<double>& t, const std::vector<Mat4>& est, const std::vector<Mat4>& gt,
                             bool align, double rpe_dt = 1.0);

   double rotAngleDeg(const Mat3& R);
}
