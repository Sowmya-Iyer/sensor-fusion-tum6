#pragma once
/// SO(3) / SE(3) helpers. Rotation matrices map body -> world; quaternions are (w, x, y, z).

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>

namespace sf
{
   using Vec3  = Eigen::Vector3d;
   using Mat3  = Eigen::Matrix3d;
   using Mat4  = Eigen::Matrix4d;
   using Vec6  = Eigen::Matrix<double, 6, 1>;
   using Mat6  = Eigen::Matrix<double, 6, 6>;
   using Vec15 = Eigen::Matrix<double, 15, 1>;
   using Mat15 = Eigen::Matrix<double, 15, 15>;

   constexpr double kPi      = 3.14159265358979323846;
   constexpr double kGravity = 9.80665;

   inline Mat3 skew(const Vec3& w)
   {
      Mat3 S;
      S << 0.0, -w.z(), w.y(),
         w.z(), 0.0, -w.x(),
         -w.y(), w.x(), 0.0;
      return S;
   }

   inline Mat3 so3Exp(const Vec3& phi)
   {
      const double a = phi.norm();
      if (a < 1e-10)
      {
         return Mat3::Identity() + skew(phi);
      }
      const Mat3 K = skew(phi / a);
      return Mat3::Identity() + std::sin(a) * K + (1.0 - std::cos(a)) * K * K;
   }

   inline Vec3 so3Log(const Mat3& R)
   {
      const double c = std::clamp((R.trace() - 1.0) / 2.0, -1.0, 1.0);
      const double a = std::acos(c);
      const Vec3   w(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
      if (a < 1e-7)
      {
         return 0.5 * w;
      }
      if (kPi - a < 1e-5)
      {
         // near pi: recover the axis from the symmetric part
         const Mat3 B = 0.5 * (R + Mat3::Identity());
         Vec3       axis;
         for (int k = 0; k < 3; ++k)
         {
            axis(k) = std::sqrt(std::max(B(k, k), 0.0));
         }
         int i = 0;
         axis.maxCoeff(&i);
         axis(i) = std::sqrt(B(i, i));
         for (int j = 0; j < 3; ++j)
         {
            if (j != i)
            {
               axis(j) = B(i, j) / axis(i);
            }
         }
         axis.normalize();
         const double s = (w.norm() > 0.0 && axis.dot(w) < 0.0) ? -1.0 : 1.0;
         return a * s * axis;
      }
      return a / (2.0 * std::sin(a)) * w;
   }

   /// Right Jacobian of SO(3)
   inline Mat3 jr(const Vec3& phi)
   {
      const double a = phi.norm();
      const Mat3   K = skew(phi);
      if (a < 1e-6)
      {
         return Mat3::Identity() - 0.5 * K;
      }
      return Mat3::Identity() - (1.0 - std::cos(a)) / (a * a) * K + (a - std::sin(a)) / (a * a * a) * K * K;
   }

   /// Inverse right Jacobian of SO(3)
   inline Mat3 jrInv(const Vec3& phi)
   {
      const double a = phi.norm();
      const Mat3   K = skew(phi);
      if (a < 1e-6)
      {
         return Mat3::Identity() + 0.5 * K;
      }
      return Mat3::Identity() + 0.5 * K + (1.0 / (a * a) - (1.0 + std::cos(a)) / (2.0 * a * std::sin(a))) * K * K;
   }

   inline Mat4 makePose(const Mat3& R, const Vec3& p)
   {
      Mat4 T = Mat4::Identity();
      T.topLeftCorner<3, 3>()  = R;
      T.topRightCorner<3, 1>() = p;
      return T;
   }

   inline Mat3 quatToR(double w, double x, double y, double z)
   {
      return Eigen::Quaterniond(w, x, y, z).normalized().toRotationMatrix();
   }

   /// ZYX Euler (roll, pitch, yaw) -> R
   inline Mat3 rpyToR(const Vec3& rpy)
   {
      return (Eigen::AngleAxisd(rpy.z(), Vec3::UnitZ()) * Eigen::AngleAxisd(rpy.y(), Vec3::UnitY()) *
              Eigen::AngleAxisd(rpy.x(), Vec3::UnitX())).toRotationMatrix();
   }
}
