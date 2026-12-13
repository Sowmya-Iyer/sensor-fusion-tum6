#pragma once
/// Fixed-lag factor-graph smoother (sliding-window Gauss-Newton) for IMU + VO + absolute pose fixes.
///
///  Node state : p, v (world, z-up), R (body -> world), ba, bg   error ordering [dp, dv, dtheta, dba, dbg]
///  Factors    : marginalisation prior on the oldest node
///               IMU preintegration (Forster et al., first-order bias correction)   9-dof, consecutive nodes
///               bias random walk                                                    6-dof, consecutive nodes
///               relative pose (VO)                                                  6-dof, Huber
///               absolute pose                                                       6-dof, Huber; any node in
///                                                                                   the window -> delayed fixes
///  Solver     : Gauss-Newton on the window with analytic Jacobians; the node leaving the window is
///               marginalised with a Schur complement and its linearisation is frozen in the prior.

#include "sf/geometry.hpp"

#include <array>
#include <memory>
#include <vector>

namespace sf
{
   struct Node
   {
      double t   = 0.0;
      long   fid = 0;
      Vec3   p   = Vec3::Zero();
      Vec3   v   = Vec3::Zero();
      Mat3   R   = Mat3::Identity();
      Vec3   ba  = Vec3::Zero();
      Vec3   bg  = Vec3::Zero();

      Node  plus(const Vec15& d) const;
      Vec15 minus(const Node& o) const;   ///< this (-) o in the tangent space of o
      Mat4  T() const { return makePose(R, p); }
   };

   class Preintegration
   {
   public:
      Preintegration(const Vec3& ba, const Vec3& bg, double sigma_a, double sigma_g);
      void add(const Vec3& f, const Vec3& w, double dt);
      /// Initial guess (p, v, R) for the next node, propagated from node n.
      void predict(const Node& n, Vec3& p, Vec3& v, Mat3& R) const;

      Vec3                          ba0, bg0;
      Mat3                          dR = Mat3::Identity();
      Vec3                          dv = Vec3::Zero(), dp = Vec3::Zero();
      double                        dt = 0.0;
      Eigen::Matrix<double, 9, 9>   Sig = Eigen::Matrix<double, 9, 9>::Zero();   ///< [theta, v, p]
      Mat3                          dR_dbg = Mat3::Zero();
      Mat3                          dv_dba = Mat3::Zero(), dv_dbg = Mat3::Zero();
      Mat3                          dp_dba = Mat3::Zero(), dp_dbg = Mat3::Zero();

   private:
      double sa2_, sg2_;
   };

   enum class FactorKind { Imu, Bias, RelPose, AbsPose };

   struct Factor
   {
      virtual ~Factor() = default;
      std::vector<long> nodes;       ///< node fids
      Eigen::MatrixXd   info;
      double            robust_k = -1.0;   ///< Huber threshold on the whitened norm (<= 0: none)
      FactorKind        kind;
      virtual Eigen::VectorXd residual(const std::vector<const Node*>& x) const = 0;
      virtual Eigen::MatrixXd jacobian(const std::vector<const Node*>& x) const = 0;
   };

   struct ImuFactor : Factor
   {
      ImuFactor(long i, long j, const Preintegration& pre);
      Eigen::VectorXd residual(const std::vector<const Node*>& x) const override;
      Eigen::MatrixXd jacobian(const std::vector<const Node*>& x) const override;
      Preintegration pre;
   };

   struct BiasFactor : Factor
   {
      BiasFactor(long i, long j, double dt, double sigma_ba, double sigma_bg);
      Eigen::VectorXd residual(const std::vector<const Node*>& x) const override;
      Eigen::MatrixXd jacobian(const std::vector<const Node*>& x) const override;
   };

   struct RelPoseFactor : Factor
   {
      RelPoseFactor(long i, long j, const Mat4& D, const Mat6& cov, double huber_k = 3.0);
      Eigen::VectorXd residual(const std::vector<const Node*>& x) const override;
      Eigen::MatrixXd jacobian(const std::vector<const Node*>& x) const override;
      Mat4 D;
   };

   struct AbsPoseFactor : Factor
   {
      AbsPoseFactor(long i, const Mat4& A, const Mat6& cov, double huber_k = 3.0);
      Eigen::VectorXd residual(const std::vector<const Node*>& x) const override;
      Eigen::MatrixXd jacobian(const std::vector<const Node*>& x) const override;
      Mat4 A;
   };

   /// Central-difference Jacobian on the manifold (for tests).
   Eigen::MatrixXd numericJacobian(const Factor& f, const std::vector<const Node*>& x, double eps = 1e-6);

   struct SmootherOptions
   {
      int    window   = 10;
      int    iters    = 3;
      bool   robust   = true;
      double sigma_a  = 0.0028, sigma_g = 0.00016, sigma_ba = 0.00086, sigma_bg = 0.000022;
   };

   struct MarginalisedPose
   {
      long   fid;
      double t;
      Mat4   T;
   };

   class FixedLagSmoother
   {
   public:
      FixedLagSmoother(const Node& node0, const std::array<double, 5>& prior_var, const SmootherOptions& opt = {});

      void        addImu(const Vec3& f, const Vec3& w, double dt) { pre_.add(f, w, dt); }
      const Node& addNode(double t, long fid);
      void        addRelPose(long fid_i, long fid_j, const Mat4& D, const Mat6& cov);
      bool        addAbsPose(long fid, const Mat4& A, const Mat6& cov);   ///< false if fid left the window
      void        optimize();

      const Node&                          latest() const { return win_.back(); }
      const std::vector<Node>&             window() const { return win_; }
      const std::vector<MarginalisedPose>& marginalised() const { return marg_; }
      std::vector<double>                  vo_chi2, abs_chi2;

   private:
      struct Lin
      {
         Eigen::VectorXd r;
         Eigen::MatrixXd J, W;
         double          chi2;
      };
      Lin  linearize(const Factor& f, const std::vector<const Node*>& x) const;
      void accumulate(const Factor& f, const std::vector<const Node*>& x, const std::vector<int>& slot,
                      Eigen::MatrixXd& H, Eigen::VectorXd& g, double* chi2_out = nullptr) const;
      int  slotOf(long fid) const;
      void marginalize();

      SmootherOptions                      opt_;
      std::vector<Node>                    win_;
      std::vector<std::unique_ptr<Factor>> factors_;
      Mat15                                prior_H_;
      Vec15                                prior_g_ = Vec15::Zero();
      Node                                 prior_lin_;
      Preintegration                       pre_;
      std::vector<MarginalisedPose>        marg_;
   };
}
