#include "sf/fixed_lag_smoother.hpp"

#include <array>

namespace sf
{
   namespace
   {
      const Vec3 kG(0.0, 0.0, -kGravity);
   }

   // ------------------------------------------------------------------------------------------- Node
   Node Node::plus(const Vec15& d) const
   {
      Node n = *this;
      n.p  += d.segment<3>(0);
      n.v  += d.segment<3>(3);
      n.R   = R * so3Exp(d.segment<3>(6));
      n.ba += d.segment<3>(9);
      n.bg += d.segment<3>(12);
      return n;
   }

   Vec15 Node::minus(const Node& o) const
   {
      Vec15 d;
      d << p - o.p, v - o.v, so3Log(o.R.transpose() * R), ba - o.ba, bg - o.bg;
      return d;
   }

   // ------------------------------------------------------------------------------------------- Preintegration
   Preintegration::Preintegration(const Vec3& ba, const Vec3& bg, double sigma_a, double sigma_g) :
      ba0(ba), bg0(bg), sa2_(sigma_a * sigma_a), sg2_(sigma_g * sigma_g)
   {
   }

   void Preintegration::add(const Vec3& f, const Vec3& w, double h)
   {
      if (h <= 0.0)
      {
         return;
      }
      const Vec3 a   = f - ba0;
      const Mat3 dRk = so3Exp((w - bg0) * h);
      const Mat3 Ra  = dR;

      Eigen::Matrix<double, 9, 9> A = Eigen::Matrix<double, 9, 9>::Identity();
      A.block<3, 3>(0, 0) = dRk.transpose();
      A.block<3, 3>(3, 0) = -Ra * skew(a) * h;
      A.block<3, 3>(6, 0) = -0.5 * Ra * skew(a) * h * h;
      A.block<3, 3>(6, 3) = Mat3::Identity() * h;
      Eigen::Matrix<double, 9, 3> Bg = Eigen::Matrix<double, 9, 3>::Zero();
      Eigen::Matrix<double, 9, 3> Ba = Eigen::Matrix<double, 9, 3>::Zero();
      Bg.block<3, 3>(0, 0) = Mat3::Identity() * h;
      Ba.block<3, 3>(3, 0) = Ra * h;
      Ba.block<3, 3>(6, 0) = 0.5 * Ra * h * h;
      Sig = A * Sig * A.transpose() + Bg * Bg.transpose() * (sg2_ / h) + Ba * Ba.transpose() * (sa2_ / h);

      // bias Jacobians (quantities before this step)
      dp_dba = dp_dba + dv_dba * h - 0.5 * Ra * h * h;
      dp_dbg = dp_dbg + dv_dbg * h - 0.5 * Ra * skew(a) * dR_dbg * h * h;
      dv_dba = dv_dba - Ra * h;
      dv_dbg = dv_dbg - Ra * skew(a) * dR_dbg * h;
      dR_dbg = dRk.transpose() * dR_dbg - Mat3::Identity() * h;

      dp += dv * h + 0.5 * Ra * a * h * h;
      dv += Ra * a * h;
      dR  = Ra * dRk;
      dt += h;
   }

   void Preintegration::predict(const Node& n, Vec3& p, Vec3& v, Mat3& R) const
   {
      p = n.p + n.v * dt + 0.5 * kG * dt * dt + n.R * dp;
      v = n.v + kG * dt + n.R * dv;
      R = n.R * dR;
   }

   // ------------------------------------------------------------------------------------------- factors
   ImuFactor::ImuFactor(long i, long j, const Preintegration& p) : pre(p)
   {
      nodes = { i, j };
      kind  = FactorKind::Imu;
      info  = (pre.Sig + 1e-12 * Eigen::Matrix<double, 9, 9>::Identity()).inverse();
   }

   Eigen::VectorXd ImuFactor::residual(const std::vector<const Node*>& x) const
   {
      const Node& a   = *x[0];
      const Node& b   = *x[1];
      const Vec3  dbg = a.bg - pre.bg0;
      const Vec3  dba = a.ba - pre.ba0;
      const Mat3  dR  = pre.dR * so3Exp(pre.dR_dbg * dbg);
      const Vec3  dv  = pre.dv + pre.dv_dba * dba + pre.dv_dbg * dbg;
      const Vec3  dp  = pre.dp + pre.dp_dba * dba + pre.dp_dbg * dbg;
      const double T  = pre.dt;
      Eigen::VectorXd r(9);
      r << so3Log(dR.transpose() * a.R.transpose() * b.R),
         a.R.transpose() * (b.v - a.v - kG * T) - dv,
         a.R.transpose() * (b.p - a.p - a.v * T - 0.5 * kG * T * T) - dp;
      return r;
   }

   Eigen::MatrixXd ImuFactor::jacobian(const std::vector<const Node*>& x) const
   {
      const Node&  a     = *x[0];
      const Node&  b     = *x[1];
      const double T     = pre.dt;
      const Vec3   phi_b = pre.dR_dbg * (a.bg - pre.bg0);
      const Mat3   dR    = pre.dR * so3Exp(phi_b);
      const Vec3   rR    = so3Log(dR.transpose() * a.R.transpose() * b.R);
      const Mat3   Ji    = jrInv(rR);
      const Vec3   xv    = a.R.transpose() * (b.v - a.v - kG * T);
      const Vec3   xp    = a.R.transpose() * (b.p - a.p - a.v * T - 0.5 * kG * T * T);
      // rows 0:3 rR, 3:6 rv, 6:9 rp ; cols node a: p0 v3 th6 ba9 bg12 ; node b: +15
      Eigen::MatrixXd J = Eigen::MatrixXd::Zero(9, 30);
      J.block<3, 3>(0, 6)  = -Ji * b.R.transpose() * a.R;
      J.block<3, 3>(0, 21) = Ji;
      J.block<3, 3>(0, 12) = -Ji * so3Exp(rR).transpose() * jr(phi_b) * pre.dR_dbg;
      J.block<3, 3>(3, 6)  = skew(xv);
      J.block<3, 3>(3, 3)  = -a.R.transpose();
      J.block<3, 3>(3, 18) = a.R.transpose();
      J.block<3, 3>(3, 9)  = -pre.dv_dba;
      J.block<3, 3>(3, 12) = -pre.dv_dbg;
      J.block<3, 3>(6, 6)  = skew(xp);
      J.block<3, 3>(6, 0)  = -a.R.transpose();
      J.block<3, 3>(6, 15) = a.R.transpose();
      J.block<3, 3>(6, 3)  = -a.R.transpose() * T;
      J.block<3, 3>(6, 9)  = -pre.dp_dba;
      J.block<3, 3>(6, 12) = -pre.dp_dbg;
      return J;
   }

   BiasFactor::BiasFactor(long i, long j, double dt, double sba, double sbg)
   {
      nodes = { i, j };
      kind  = FactorKind::Bias;
      Vec6 d;
      d << Vec3::Constant(1.0 / (sba * sba * dt)), Vec3::Constant(1.0 / (sbg * sbg * dt));
      info = d.asDiagonal();
   }

   Eigen::VectorXd BiasFactor::residual(const std::vector<const Node*>& x) const
   {
      Eigen::VectorXd r(6);
      r << x[1]->ba - x[0]->ba, x[1]->bg - x[0]->bg;
      return r;
   }

   Eigen::MatrixXd BiasFactor::jacobian(const std::vector<const Node*>&) const
   {
      Eigen::MatrixXd J = Eigen::MatrixXd::Zero(6, 30);
      J.block<3, 3>(0, 9)  = -Mat3::Identity();
      J.block<3, 3>(3, 12) = -Mat3::Identity();
      J.block<3, 3>(0, 24) = Mat3::Identity();
      J.block<3, 3>(3, 27) = Mat3::Identity();
      return J;
   }

   RelPoseFactor::RelPoseFactor(long i, long j, const Mat4& D_, const Mat6& cov, double huber_k) : D(D_)
   {
      nodes    = { i, j };
      kind     = FactorKind::RelPose;
      info     = cov.inverse();
      robust_k = huber_k;
   }

   Eigen::VectorXd RelPoseFactor::residual(const std::vector<const Node*>& x) const
   {
      const Node& a = *x[0];
      const Node& b = *x[1];
      Eigen::VectorXd r(6);
      r << D.topRightCorner<3, 1>() - a.R.transpose() * (b.p - a.p),
         so3Log(D.topLeftCorner<3, 3>().transpose() * a.R.transpose() * b.R);
      return r;
   }

   Eigen::MatrixXd RelPoseFactor::jacobian(const std::vector<const Node*>& x) const
   {
      const Node& a   = *x[0];
      const Node& b   = *x[1];
      const Vec3  u   = a.R.transpose() * (b.p - a.p);
      const Vec3  rth = so3Log(D.topLeftCorner<3, 3>().transpose() * a.R.transpose() * b.R);
      const Mat3  Ji  = jrInv(rth);
      Eigen::MatrixXd J = Eigen::MatrixXd::Zero(6, 30);
      J.block<3, 3>(0, 0)  = a.R.transpose();
      J.block<3, 3>(0, 6)  = -skew(u);
      J.block<3, 3>(0, 15) = -a.R.transpose();
      J.block<3, 3>(3, 6)  = -Ji * b.R.transpose() * a.R;
      J.block<3, 3>(3, 21) = Ji;
      return J;
   }

   AbsPoseFactor::AbsPoseFactor(long i, const Mat4& A_, const Mat6& cov, double huber_k) : A(A_)
   {
      nodes    = { i };
      kind     = FactorKind::AbsPose;
      info     = cov.inverse();
      robust_k = huber_k;
   }

   Eigen::VectorXd AbsPoseFactor::residual(const std::vector<const Node*>& x) const
   {
      const Node& a = *x[0];
      Eigen::VectorXd r(6);
      r << A.topRightCorner<3, 1>() - a.p, so3Log(a.R.transpose() * A.topLeftCorner<3, 3>());
      return r;
   }

   Eigen::MatrixXd AbsPoseFactor::jacobian(const std::vector<const Node*>& x) const
   {
      const Mat3 E = x[0]->R.transpose() * A.topLeftCorner<3, 3>();
      Eigen::MatrixXd J = Eigen::MatrixXd::Zero(6, 15);
      J.block<3, 3>(0, 0) = -Mat3::Identity();
      J.block<3, 3>(3, 6) = -jrInv(so3Log(E)) * E.transpose();
      return J;
   }

   Eigen::MatrixXd numericJacobian(const Factor& f, const std::vector<const Node*>& x, double eps)
   {
      const Eigen::VectorXd r0 = f.residual(x);
      Eigen::MatrixXd       J(r0.size(), 15 * static_cast<int>(x.size()));
      for (size_t a = 0; a < x.size(); ++a)
      {
         for (int k = 0; k < 15; ++k)
         {
            Vec15 d = Vec15::Zero();
            d(k) = eps;
            const Node              np = x[a]->plus(d), nm = x[a]->plus(-d);
            std::vector<const Node*> xp = x, xm = x;
            xp[a] = &np;
            xm[a] = &nm;
            J.col(15 * static_cast<int>(a) + k) = (f.residual(xp) - f.residual(xm)) / (2.0 * eps);
         }
      }
      return J;
   }

   // ------------------------------------------------------------------------------------------- smoother
   FixedLagSmoother::FixedLagSmoother(const Node& node0, const std::array<double, 5>& prior_var,
                                      const SmootherOptions& opt) :
      opt_(opt), prior_lin_(node0), pre_(node0.ba, node0.bg, opt.sigma_a, opt.sigma_g)
   {
      win_.push_back(node0);
      prior_H_.setZero();
      for (int k = 0; k < 5; ++k)
      {
         prior_H_.block<3, 3>(3 * k, 3 * k) = (1.0 / prior_var[k]) * Mat3::Identity();
      }
   }

   const Node& FixedLagSmoother::addNode(double t, long fid)
   {
      const Node& last = win_.back();
      Node        n;
      n.t   = t;
      n.fid = fid;
      pre_.predict(last, n.p, n.v, n.R);
      n.ba = last.ba;
      n.bg = last.bg;
      factors_.push_back(std::make_unique<ImuFactor>(last.fid, fid, pre_));
      factors_.push_back(std::make_unique<BiasFactor>(last.fid, fid, std::max(pre_.dt, 1e-3), opt_.sigma_ba, opt_.sigma_bg));
      win_.push_back(n);
      pre_ = Preintegration(n.ba, n.bg, opt_.sigma_a, opt_.sigma_g);
      return win_.back();
   }

   void FixedLagSmoother::addRelPose(long fid_i, long fid_j, const Mat4& D, const Mat6& cov)
   {
      factors_.push_back(std::make_unique<RelPoseFactor>(fid_i, fid_j, D, cov));
   }

   bool FixedLagSmoother::addAbsPose(long fid, const Mat4& A, const Mat6& cov)
   {
      if (slotOf(fid) < 0)
      {
         return false;
      }
      factors_.push_back(std::make_unique<AbsPoseFactor>(fid, A, cov));
      return true;
   }

   int FixedLagSmoother::slotOf(long fid) const
   {
      for (size_t k = 0; k < win_.size(); ++k)
      {
         if (win_[k].fid == fid)
         {
            return static_cast<int>(k);
         }
      }
      return -1;
   }

   FixedLagSmoother::Lin FixedLagSmoother::linearize(const Factor& f, const std::vector<const Node*>& x) const
   {
      Lin L;
      L.r    = f.residual(x);
      L.J    = f.jacobian(x);
      L.W    = f.info;
      L.chi2 = L.r.dot(L.W * L.r);
      if (opt_.robust && f.robust_k > 0.0)
      {
         const double d = std::sqrt(L.chi2);
         if (d > f.robust_k)
         {
            L.W *= f.robust_k / d;   // Huber IRLS weight
         }
      }
      return L;
   }

   void FixedLagSmoother::accumulate(const Factor& f, const std::vector<const Node*>& x, const std::vector<int>& slot,
                                     Eigen::MatrixXd& H, Eigen::VectorXd& g, double* chi2_out) const
   {
      const Lin             L  = linearize(f, x);
      const Eigen::MatrixXd JW = L.J.transpose() * L.W;
      for (size_t a = 0; a < slot.size(); ++a)
      {
         g.segment<15>(15 * slot[a]) += JW.middleRows(15 * a, 15) * L.r;
         for (size_t b = 0; b < slot.size(); ++b)
         {
            H.block<15, 15>(15 * slot[a], 15 * slot[b]) += JW.middleRows(15 * a, 15) * L.J.middleCols(15 * b, 15);
         }
      }
      if (chi2_out)
      {
         *chi2_out = L.chi2;
      }
   }

   void FixedLagSmoother::optimize()
   {
      const int n = 15 * static_cast<int>(win_.size());
      for (int it = 0; it < opt_.iters; ++it)
      {
         Eigen::MatrixXd H = Eigen::MatrixXd::Zero(n, n);
         Eigen::VectorXd g = Eigen::VectorXd::Zero(n);
         H.topLeftCorner<15, 15>() += prior_H_;
         g.head<15>()              += prior_g_ + prior_H_ * win_[0].minus(prior_lin_);
         for (const auto& f : factors_)
         {
            std::vector<const Node*> x;
            std::vector<int>         slot;
            for (long fid : f->nodes)
            {
               slot.push_back(slotOf(fid));
               x.push_back(&win_[slot.back()]);
            }
            accumulate(*f, x, slot, H, g);
         }
         H.diagonal().array() += 1e-9;
         const Eigen::VectorXd dx = -H.ldlt().solve(g);
         for (size_t k = 0; k < win_.size(); ++k)
         {
            win_[k] = win_[k].plus(dx.segment<15>(15 * k));
         }
         if (dx.norm() < 1e-6)
         {
            break;
         }
      }
      if (static_cast<int>(win_.size()) > opt_.window)
      {
         marginalize();
      }
   }

   void FixedLagSmoother::marginalize()
   {
      const Node&     n0 = win_[0];
      const Node&     n1 = win_[1];
      Eigen::MatrixXd H  = Eigen::MatrixXd::Zero(30, 30);
      Eigen::VectorXd g  = Eigen::VectorXd::Zero(30);
      H.topLeftCorner<15, 15>() += prior_H_;
      g.head<15>()              += prior_g_ + prior_H_ * n0.minus(prior_lin_);
      std::vector<std::unique_ptr<Factor>> keep;
      for (auto& f : factors_)
      {
         bool touches = false;
         for (long fid : f->nodes)
         {
            touches = touches || fid == n0.fid;
         }
         if (!touches)
         {
            keep.push_back(std::move(f));
            continue;
         }
         std::vector<const Node*> x;
         std::vector<int>         slot;
         for (long fid : f->nodes)
         {
            slot.push_back(fid == n0.fid ? 0 : 1);
            x.push_back(fid == n0.fid ? &n0 : &n1);
         }
         double chi2 = 0.0;
         accumulate(*f, x, slot, H, g, &chi2);
         if (f->kind == FactorKind::RelPose)
         {
            vo_chi2.push_back(chi2);
         }
         else if (f->kind == FactorKind::AbsPose)
         {
            abs_chi2.push_back(chi2);
         }
      }
      // Schur complement: prior on n1
      const Mat15 H00 = H.topLeftCorner<15, 15>() + 1e-9 * Mat15::Identity();
      const Mat15 K   = H.bottomLeftCorner<15, 15>() * H00.inverse();
      prior_H_  = H.bottomRightCorner<15, 15>() - K * H.topRightCorner<15, 15>();
      prior_H_  = 0.5 * (prior_H_ + prior_H_.transpose()).eval();
      prior_g_  = g.tail<15>() - K * g.head<15>();
      prior_lin_ = n1;
      marg_.push_back({ n0.fid, n0.t, n0.T() });
      factors_ = std::move(keep);
      win_.erase(win_.begin());
   }
}
