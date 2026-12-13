/// Checks every analytic factor Jacobian against central differences on the manifold, and the ESKF
/// VO / absolute measurement Jacobians against numeric ones. Exit code 0 = pass.

#include "sf/eskf.hpp"
#include "sf/fixed_lag_smoother.hpp"

#include <cstdio>
#include <random>

using namespace sf;

namespace
{
   std::mt19937_64                  gen(0);
   std::normal_distribution<double> nd(0.0, 1.0);

   Vec3 rv(double s = 1.0) { return Vec3(nd(gen), nd(gen), nd(gen)) * s; }

   Node randomNode(long fid)
   {
      Node n;
      n.fid = fid;
      n.p   = rv();
      n.v   = rv();
      n.R   = so3Exp(rv());
      n.ba  = rv(0.1);
      n.bg  = rv(0.01);
      return n;
   }
}

int main()
{
   double worst = 0.0;
   auto   check = [&](const char* name, const Factor& f, const std::vector<const Node*>& x) {
      const double err = (f.jacobian(x) - numericJacobian(f, x)).cwiseAbs().maxCoeff();
      worst            = std::max(worst, err);
      std::printf("%-14s max |analytic - numeric| = %.2e\n", name, err);
   };

   const Node a = randomNode(0), b = randomNode(1);
   const Mat4 D = makePose(so3Exp(rv()), rv());
   Preintegration pre(a.ba + rv(0.01), a.bg + rv(0.001), 0.01, 0.001);
   for (int k = 0; k < 40; ++k)
   {
      pre.add(rv() + Vec3(0, 0, 9.8), rv(0.5), 0.005);
   }
   check("RelPoseFactor", RelPoseFactor(0, 1, D, Mat6::Identity()), { &a, &b });
   check("AbsPoseFactor", AbsPoseFactor(0, D, Mat6::Identity()), { &a });
   check("BiasFactor", BiasFactor(0, 1, 0.1, 0.01, 0.001), { &a, &b });
   check("ImuFactor", ImuFactor(0, 1, pre), { &a, &b });

   // ESKF: a tiny-noise update must move the state onto the measurement (H, residual sign, injection).
   ImuNoise n;
   Eskf     f(rv(), so3Exp(rv()), rv(), Vec3::Zero(), Vec3::Zero(), n, { 1.0, 1.0, 1.0, 1e-6, 1e-6 });
   const Mat4 target = makePose(so3Exp(rv(0.05)) * f.R(), f.p() + rv(0.05));
   f.updateAbs(target, Mat6::Identity() * 1e-12);
   const double abs_err = (f.pose() - target).cwiseAbs().maxCoeff();
   std::printf("%-14s pose error after near-exact fix = %.2e\n", "Eskf::updateAbs", abs_err);

   // ESKF relative update: a measurement equal to the predicted displacement must give zero NIS and leave
   // the pose untouched (checks residual definition, clone bookkeeping and injection).
   Eskf g(rv(), so3Exp(rv()), rv(), Vec3::Zero(), Vec3::Zero(), n, { 1e-8, 1.0, 1e-8, 1e-6, 1e-6 });
   g.clone(0);
   g.propagate(Vec3(0.3, -0.2, 9.9), Vec3(0.1, 0.2, -0.3), 0.05);
   const Mat4   Dpred  = g.clonePose().inverse() * g.pose();
   const Mat4   before = g.pose();
   const double nis0   = g.updateVo(Dpred, Mat6::Identity() * 1e-6).nis;
   const double moved  = (g.pose() - before).cwiseAbs().maxCoeff();
   std::printf("%-14s NIS of the predicted displacement = %.2e, pose change %.2e\n", "Eskf::updateVo", nis0, moved);
   const bool vo_ok = nis0 < 1e-12 && moved < 1e-12;

   const bool ok = worst < 1e-6 && abs_err < 1e-6 && vo_ok;
   std::printf("%s\n", ok ? "PASS" : "FAIL");
   return ok ? 0 : 1;
}
