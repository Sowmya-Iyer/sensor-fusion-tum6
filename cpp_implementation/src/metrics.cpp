#include "sf/metrics.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>

namespace sf
{
   double rotAngleDeg(const Mat3& R)
   {
      return std::acos(std::clamp((R.trace() - 1.0) / 2.0, -1.0, 1.0)) * 180.0 / kPi;
   }

   TrajectoryErrors evaluate(const std::vector<double>& t, const std::vector<Mat4>& est, const std::vector<Mat4>& gt,
                             bool align, double rpe_dt)
   {
      const int        n = static_cast<int>(est.size());
      TrajectoryErrors e;
      e.n = n;
      if (n == 0)
      {
         return e;
      }
      Mat4 A = Mat4::Identity();
      if (align)
      {
         Eigen::Matrix3Xd src(3, n), dst(3, n);
         for (int i = 0; i < n; ++i)
         {
            src.col(i) = est[i].topRightCorner<3, 1>();
            dst.col(i) = gt[i].topRightCorner<3, 1>();
         }
         A = Eigen::umeyama(src, dst, false);
      }
      double ate2 = 0.0, rot2 = 0.0;
      for (int i = 0; i < n; ++i)
      {
         const Mat4 Ea = A * est[i];
         ate2 += (Ea.topRightCorner<3, 1>() - gt[i].topRightCorner<3, 1>()).squaredNorm();
         const double r = rotAngleDeg(gt[i].topLeftCorner<3, 3>().transpose() * Ea.topLeftCorner<3, 3>());
         rot2 += r * r;
      }
      e.ate_rmse     = std::sqrt(ate2 / n);
      e.rot_rmse_deg = std::sqrt(rot2 / n);

      double rt2 = 0.0, rr2 = 0.0;
      int    m   = 0;
      for (int i = 0; i < n; ++i)
      {
         const int j = static_cast<int>(std::lower_bound(t.begin(), t.end(), t[i] + rpe_dt) - t.begin());
         if (j >= n)
         {
            break;
         }
         const Mat4 dE  = est[i].inverse() * est[j];
         const Mat4 dG  = gt[i].inverse() * gt[j];
         const Mat4 err = dG.inverse() * dE;
         rt2 += err.topRightCorner<3, 1>().squaredNorm();
         const double r = rotAngleDeg(err.topLeftCorner<3, 3>());
         rr2 += r * r;
         ++m;
      }
      if (m > 0)
      {
         e.rpe_t_rmse = std::sqrt(rt2 / m);
         e.rpe_r_rmse = std::sqrt(rr2 / m);
      }
      e.final_err = (est.back().topRightCorner<3, 1>() - gt.back().topRightCorner<3, 1>()).norm();
      return e;
   }
}
