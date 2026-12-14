#include "sf/eskf.hpp"

namespace sf
{
   Eskf::Eskf(const Vec3& p, const Mat3& R, const Vec3& v, const Vec3& ba, const Vec3& bg, const ImuNoise& noise,
              const std::array<double, 5>& P0, double gravity) :
      p_(p), v_(v), ba_(ba), bg_(bg), g_(0.0, 0.0, -gravity), R_(R), pc_(p), Rc_(R), q_(noise)
   {
      for (int k = 0; k < 5; ++k)
      {
         P_.block<3, 3>(3 * k, 3 * k) = P0[k] * Mat3::Identity();
      }
      clone(-1);
   }

   void Eskf::propagate(const Vec3& f, const Vec3& w, double dt)
   {
      if (dt <= 0.0)
      {
         return;
      }
      const Vec3 a_b = f - ba_;
      const Vec3 w_b = w - bg_;
      const Mat3 R   = R_;
      const Vec3 a_w = R * a_b + g_;
      p_ += v_ * dt + 0.5 * a_w * dt * dt;
      v_ += a_w * dt;
      const Mat3 dR = so3Exp(w_b * dt);
      R_ = R * dR;

      Mat15 F = Mat15::Identity();
      F.block<3, 3>(0, 3)   = Mat3::Identity() * dt;
      F.block<3, 3>(3, 6)   = -R * skew(a_b) * dt;
      F.block<3, 3>(3, 9)   = -R * dt;
      F.block<3, 3>(6, 6)   = dR.transpose();
      F.block<3, 3>(6, 12)  = -Mat3::Identity() * dt;

      Mat15 Q = Mat15::Zero();
      Q.block<3, 3>(3, 3)   = q_.sigma_a * q_.sigma_a * dt * Mat3::Identity();
      Q.block<3, 3>(6, 6)   = q_.sigma_g * q_.sigma_g * dt * Mat3::Identity();
      Q.block<3, 3>(9, 9)   = q_.sigma_ba * q_.sigma_ba * dt * Mat3::Identity();
      Q.block<3, 3>(12, 12) = q_.sigma_bg * q_.sigma_bg * dt * Mat3::Identity();

      const Mat15                         P15 = F * P_.topLeftCorner<15, 15>() * F.transpose() + Q;
      const Eigen::Matrix<double, 15, 6>  Pxc = F * P_.topRightCorner<15, 6>();
      P_.topLeftCorner<15, 15>()  = P15;
      P_.topRightCorner<15, 6>()  = Pxc;
      P_.bottomLeftCorner<6, 15>() = Pxc.transpose();
   }

   void Eskf::clone(long frame_id)
   {
      pc_       = p_;
      Rc_       = R_;
      clone_id_ = frame_id;
      Eigen::Matrix<double, 6, 15> J = Eigen::Matrix<double, 6, 15>::Zero();
      J.block<3, 3>(0, 0) = Mat3::Identity();
      J.block<3, 3>(3, 6) = Mat3::Identity();
      const Mat15 P15 = P_.topLeftCorner<15, 15>();
      P_.bottomRightCorner<6, 6>() = J * P15 * J.transpose();
      P_.topRightCorner<15, 6>()   = P15 * J.transpose();
      P_.bottomLeftCorner<6, 15>() = J * P15;
   }

   void Eskf::inject(const VecN& dx)
   {
      p_  += dx.segment<3>(0);
      v_  += dx.segment<3>(3);
      R_   = R_ * so3Exp(dx.segment<3>(6));
      ba_ += dx.segment<3>(9);
      bg_ += dx.segment<3>(12);
      pc_ += dx.segment<3>(15);
      Rc_  = Rc_ * so3Exp(dx.segment<3>(18));
      // reset Jacobian ~ identity (first order)
   }

   UpdateResult Eskf::update(const Vec6& r, const Mat6N& H, Mat6 Rm, const UpdateOptions& opt)
   {
      const Eigen::Matrix<double, N, 6> PHt = P_ * H.transpose();
      Mat6         S   = H * PHt + Rm;
      UpdateResult res;
      res.nis = r.dot(S.ldlt().solve(r));
      last_r_ = r;
      last_S_ = S;
      if (opt.gate && res.nis > *opt.gate)
      {
         return res;
      }
      if (opt.huber_k)
      {
         const double d = std::sqrt(res.nis);
         if (d > *opt.huber_k)
         {
            Rm *= d / *opt.huber_k;   // Huber weight k/d  <=>  inflate R by d/k
            S   = H * PHt + Rm;
         }
      }
      // K = P H^T S^-1  computed as (S^-1 H P)^T  (S, P symmetric)
      const Eigen::Matrix<double, N, 6> K = S.ldlt().solve(PHt.transpose()).transpose();
      inject(K * r);
      const MatN A = MatN::Identity() - K * H;
      P_ = A * P_ * A.transpose() + K * Rm * K.transpose();   // Joseph form
      P_ = (0.5 * (P_ + P_.transpose())).eval();   // eval: avoid reading P_ while writing it
      res.accepted = true;
      return res;
   }

   void Eskf::voResidual(const Mat4& D, Vec6& r, Mat6N& H) const
   {
      const Vec3 u     = Rc_.transpose() * (p_ - pc_);
      const Mat3 dRhat = Rc_.transpose() * R_;
      r << D.topRightCorner<3, 1>() - u, so3Log(dRhat.transpose() * D.topLeftCorner<3, 3>());
      H.setZero();
      H.block<3, 3>(0, 0)  = Rc_.transpose();
      H.block<3, 3>(0, 15) = -Rc_.transpose();
      H.block<3, 3>(0, 18) = skew(u);
      H.block<3, 3>(3, 6)  = Mat3::Identity();
      H.block<3, 3>(3, 18) = -dRhat.transpose();
   }

   std::pair<Vec6, Mat6> Eskf::voInnovation(const Mat4& D, const Mat6& Rm) const
   {
      Vec6  r;
      Mat6N H;
      voResidual(D, r, H);
      return { r, H * P_ * H.transpose() + Rm };
   }

   UpdateResult Eskf::updateVo(const Mat4& D, const Mat6& Rm, const UpdateOptions& opt)
   {
      Vec6  r;
      Mat6N H;
      voResidual(D, r, H);
      const UpdateResult res = update(r, H, Rm, opt);
      vo_nis.push_back(res.nis);
      if (!res.accepted)
      {
         ++vo_rejected;
      }
      return res;
   }

   UpdateResult Eskf::updateAbs(const Mat4& A, const Mat6& Rm, const UpdateOptions& opt)
   {
      Vec6 r;
      r << A.topRightCorner<3, 1>() - p_, so3Log(R_.transpose() * A.topLeftCorner<3, 3>());
      Mat6N H = Mat6N::Zero();
      H.block<3, 3>(0, 0) = Mat3::Identity();
      H.block<3, 3>(3, 6) = Mat3::Identity();
      const UpdateResult res = update(r, H, Rm, opt);
      abs_nis.push_back(res.nis);
      if (!res.accepted)
      {
         ++abs_rejected;
      }
      return res;
   }

   void Eskf::relocalise(const Mat4& A, double pos_var, double rot_var, double vel_var)
   {
      p_ = A.topRightCorner<3, 1>();
      R_ = A.topLeftCorner<3, 3>();
      MatN P = MatN::Zero();
      P.block<6, 6>(9, 9) = P_.block<6, 6>(9, 9);
      P.block<3, 3>(0, 0) = pos_var * Mat3::Identity();
      P.block<3, 3>(3, 3) = vel_var * Mat3::Identity();
      P.block<3, 3>(6, 6) = rot_var * Mat3::Identity();
      P_ = P;
      clone(clone_id_);
   }

   void Eskf::reopenBlock(int first, double var)
   {
      Vec3 d;
      for (int k = 0; k < 3; ++k)
      {
         d(k) = std::max(P_(first + k, first + k), var);
      }
      P_.middleRows<3>(first).setZero();
      P_.middleCols<3>(first).setZero();
      P_.block<3, 3>(first, first) = d.asDiagonal();
   }

   void Eskf::reopenBias(double sigma_ba, double sigma_bg)
   {
      reopenBlock(9, sigma_ba * sigma_ba);
      reopenBlock(12, sigma_bg * sigma_bg);
   }

   void Eskf::reopenMotion(double pos_var, double vel_var)
   {
      reopenBlock(0, pos_var);
      reopenBlock(3, vel_var);
   }

   Mat6 Eskf::poseCov() const
   {
      Mat6 C;
      const int idx[6] = { 0, 1, 2, 6, 7, 8 };
      for (int i = 0; i < 6; ++i)
      {
         for (int j = 0; j < 6; ++j)
         {
            C(i, j) = P_(idx[i], idx[j]);
         }
      }
      return C;
   }

   double Eskf::nees(const Mat4& T_gt) const
   {
      Vec6 e;
      e << T_gt.topRightCorner<3, 1>() - p_, so3Log(R_.transpose() * T_gt.topLeftCorner<3, 3>());
      return e.dot(poseCov().ldlt().solve(e));
   }
}
