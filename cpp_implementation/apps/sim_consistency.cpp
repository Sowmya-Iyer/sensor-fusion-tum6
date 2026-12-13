/// Monte-Carlo consistency check on a simulated indoor ground vehicle (C++ counterpart of simulate.py).
/// Truth is generated with the same discrete IMU integrator as the filter, so with correct Jacobians and
/// noise models the ESKF pose NEES should average ~6 and the VO / absolute NIS ~6.
///
/// usage: sim_consistency [runs=10] [seconds=60]

#include "sf/eskf.hpp"
#include "sf/fixed_lag_smoother.hpp"
#include "sf/metrics.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <random>
#include <vector>

using namespace sf;

namespace
{
   constexpr int    kImuHz = 200, kCamHz = 20;
   constexpr double kAbsPeriod = 2.0;
   constexpr double SA = 0.02, SG = 0.002, SBA = 0.001, SBG = 1e-4;
   const double     VO_ST = 0.01, VO_SR = 0.5 * kPi / 180.0, ABS_ST = 0.05, ABS_SR = 2.0 * kPi / 180.0;
   const Vec3       kG(0, 0, -kGravity);

   struct Truth
   {
      double t;
      Vec3   p, v;
      Mat3   R;
   };
   struct Imu
   {
      Vec3 f, w;
   };

   struct Rng
   {
      std::mt19937_64                  gen;
      std::normal_distribution<double> n{ 0.0, 1.0 };
      explicit Rng(unsigned s) : gen(s) {}
      Vec3 vec(double s) { return Vec3(n(gen), n(gen), n(gen)) * s; }
   };

   void simulate(double seconds, Rng& rng, std::vector<Truth>& T, std::vector<Imu>& M)
   {
      const double dt = 1.0 / kImuHz;
      const int    n  = static_cast<int>(seconds * kImuHz);
      Vec3 p = Vec3::Zero(), v = Vec3::Zero(), ba = rng.vec(0.05), bg = rng.vec(0.005);
      Mat3 R = Mat3::Identity();
      for (int k = 0; k < n; ++k)
      {
         const double t   = k * dt;
         const double acc = 0.6 * std::sin(0.25 * t) + 0.3 * std::sin(0.9 * t);
         const double yaw = 0.35 * std::sin(0.15 * t) +
                            0.2 * (std::sin(0.05 * t) > 0 ? 1.0 : -1.0) * (std::sin(0.4 * t) > 0.6 ? 1.0 : 0.0);
         const Vec3 w_b(0.03 * std::sin(2.1 * t), 0.03 * std::cos(1.7 * t), yaw);
         Vec3       a_w = R * (Vec3(acc, 0, 0) - 0.5 * (R.transpose() * v));   // forward accel + drag
         a_w.z()        = -0.5 * v.z();                                       // stay near the floor
         const Vec3 f   = R.transpose() * (a_w - kG);
         T.push_back({ t, p, v, R });
         M.push_back({ f + ba + rng.vec(SA / std::sqrt(dt)), w_b + bg + rng.vec(SG / std::sqrt(dt)) });
         p  = p + v * dt + 0.5 * a_w * dt * dt;
         v  = v + a_w * dt;
         R  = R * so3Exp(w_b * dt);
         ba += rng.vec(SBA * std::sqrt(dt));
         bg += rng.vec(SBG * std::sqrt(dt));
      }
   }

   Mat6 diag6(double st, double sr)
   {
      Vec6 d;
      d << Vec3::Constant(st * st), Vec3::Constant(sr * sr);
      return d.asDiagonal();
   }

   /// Wilson-Hilferty approximation of the chi-square quantile.
   double chi2Quantile(double z, double k)
   {
      const double h = 2.0 / (9.0 * k);
      return k * std::pow(1.0 - h + z * std::sqrt(h), 3);
   }
}

int main(int argc, char** argv)
{
   const int    runs    = argc > 1 ? std::atoi(argv[1]) : 10;
   const double seconds = argc > 2 ? std::atof(argv[2]) : 60.0;
   const int    step    = kImuHz / kCamHz;
   const Mat6   Rvo = diag6(VO_ST, VO_SR), Rab = diag6(ABS_ST, ABS_SR);
   const std::array<double, 5> prior = { 1e-6, 1e-4, 1e-6, 0.05 * 0.05, 0.005 * 0.005 };
   ImuNoise noise{ SA, SG, SBA, SBG };

   // ---------------------------------------------------------------- ESKF NEES / NIS Monte Carlo
   Rng rng(1);
   for (bool use_abs : { false, true })
   {
      std::vector<double> anees, vo_nis, abs_nis;
      for (int r = 0; r < runs; ++r)
      {
         std::vector<Truth> T;
         std::vector<Imu>   M;
         simulate(seconds, rng, T, M);
         Eskf f(T[0].p, T[0].R, T[0].v, Vec3::Zero(), Vec3::Zero(), noise, prior);
         f.clone(0);
         Truth  prev     = T[0];
         double last_abs = 0.0;
         int    ci       = 0;
         for (size_t k = 0; k < M.size(); ++k)
         {
            f.propagate(M[k].f, M[k].w, 1.0 / kImuHz);
            if ((k + 1) % step || k + 1 >= T.size())
            {
               continue;
            }
            const Truth& x = T[k + 1];
            const Mat4   D = makePose((prev.R.transpose() * x.R) * so3Exp(rng.vec(VO_SR)),
                                      prev.R.transpose() * (x.p - prev.p) + rng.vec(VO_ST));
            f.updateVo(D, Rvo);
            if (use_abs && x.t - last_abs >= kAbsPeriod)
            {
               f.updateAbs(makePose(x.R * so3Exp(rng.vec(ABS_SR)), x.p + rng.vec(ABS_ST)), Rab);
               last_abs = x.t;
            }
            f.clone(static_cast<long>(k + 1));
            prev = x;
            const double e = f.nees(makePose(x.R, x.p));
            if (static_cast<int>(anees.size()) <= ci)
            {
               anees.push_back(0.0);
            }
            anees[ci++] += e / runs;
         }
         if (std::getenv("SF_DEBUG"))
         {
            double mv = 0.0, mx = 0.0;
            size_t imax = 0;
            for (size_t q = 0; q < f.vo_nis.size(); ++q)
            {
               mv += f.vo_nis[q] / f.vo_nis.size();
               if (f.vo_nis[q] > mx) { mx = f.vo_nis[q]; imax = q; }
            }
            std::printf("  run %d abs=%d: VO NIS mean %.2f max %.1f at frame %zu, last NEES %.1f, |v| %.2f, |ba| %.3f |bg| %.4f\n",
                        r, use_abs, mv, mx, imax, f.nees(makePose(T.back().R, T.back().p)), f.v().norm(), f.ba().norm(), f.bg().norm());
         }
         vo_nis.insert(vo_nis.end(), f.vo_nis.begin(), f.vo_nis.end());
         abs_nis.insert(abs_nis.end(), f.abs_nis.begin(), f.abs_nis.end());
      }
      const double lo = chi2Quantile(-1.959964, 6.0 * runs) / runs, hi = chi2Quantile(1.959964, 6.0 * runs) / runs;
      double       m = 0.0, inside = 0.0;
      for (double a : anees)
      {
         m += a / anees.size();
         inside += (a > lo && a < hi) ? 100.0 / anees.size() : 0.0;
      }
      double vn = 0.0, an = 0.0;
      for (double x : vo_nis) vn += x / vo_nis.size();
      for (double x : abs_nis) an += x / abs_nis.size();
      std::printf("ESKF abs=%s runs=%d x %.0fs  ANEES %.2f (expect 6, band [%.2f, %.2f], %.0f%% of steps inside)  "
                  "VO NIS %.2f",
                  use_abs ? "on " : "off", runs, seconds, m, lo, hi, inside, vn);
      if (!abs_nis.empty())
      {
         std::printf("  abs NIS %.2f", an);
      }
      std::printf("\n");
   }

   // ---------------------------------------------------------------- ESKF vs fixed-lag smoother
   Rng rng2(3);
   const int fgo_runs = std::min(runs, 3);
   for (int r = 0; r < fgo_runs; ++r)
   {
      std::vector<Truth> T;
      std::vector<Imu>   M;
      simulate(seconds, rng2, T, M);
      Node n0;
      n0.p = T[0].p;
      n0.v = T[0].v;
      n0.R = T[0].R;
      SmootherOptions so;
      so.sigma_a = SA; so.sigma_g = SG; so.sigma_ba = SBA; so.sigma_bg = SBG;
      FixedLagSmoother sm(n0, prior, so);
      Eskf             ek(T[0].p, T[0].R, T[0].v, Vec3::Zero(), Vec3::Zero(), noise, prior);
      ek.clone(0);
      Truth  prev = T[0];
      Mat4   Dc   = Mat4::Identity();
      int    nvo = 0, cam = 0;
      long   last_kf  = 0;
      double last_abs = 0.0, ms = 0.0;
      std::vector<double> tt;
      std::vector<Mat4>   ef, ee, eg;
      std::vector<long>   kf;
      for (size_t k = 0; k < M.size(); ++k)
      {
         sm.addImu(M[k].f, M[k].w, 1.0 / kImuHz);
         ek.propagate(M[k].f, M[k].w, 1.0 / kImuHz);
         if ((k + 1) % step || k + 1 >= T.size())
         {
            continue;
         }
         ++cam;
         const Truth& x = T[k + 1];
         const Mat4   D = makePose((prev.R.transpose() * x.R) * so3Exp(rng2.vec(VO_SR)),
                                   prev.R.transpose() * (x.p - prev.p) + rng2.vec(VO_ST));
         prev = x;
         ek.updateVo(D, Rvo);
         Dc = Dc * D;
         ++nvo;
         std::optional<Mat4> A;
         if (x.t - last_abs >= kAbsPeriod && cam % 4 == 0)
         {
            A = makePose(x.R * so3Exp(rng2.vec(ABS_SR)), x.p + rng2.vec(ABS_ST));
            ek.updateAbs(*A, Rab);
            last_abs = x.t;
         }
         ek.clone(cam);
         if (cam % 4)
         {
            continue;
         }
         const auto c0 = std::chrono::steady_clock::now();
         sm.addNode(x.t, cam);
         sm.addRelPose(last_kf, cam, Dc, Rvo * static_cast<double>(nvo));
         if (A)
         {
            sm.addAbsPose(cam, *A, Rab);
         }
         sm.optimize();
         ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
         Dc      = Mat4::Identity();
         nvo     = 0;
         last_kf = cam;
         tt.push_back(x.t);
         ef.push_back(sm.latest().T());
         ee.push_back(ek.pose());
         eg.push_back(makePose(x.R, x.p));
         kf.push_back(cam);
      }
      std::map<long, Mat4> smoothed;
      for (const auto& m : sm.marginalised()) smoothed[m.fid] = m.T;
      for (const auto& n : sm.window()) smoothed[n.fid] = n.T();
      std::vector<Mat4> es;
      for (long f : kf) es.push_back(smoothed.at(f));
      const auto a_e = evaluate(tt, ee, eg, false), a_f = evaluate(tt, ef, eg, false), a_s = evaluate(tt, es, eg, false);
      double chi = 0.0;
      for (double c : sm.vo_chi2) chi += c / sm.vo_chi2.size();
      std::printf("sim run %d: unaligned ATE  ESKF %.3f m / %.2f deg | FGO online %.3f / %.2f | FGO smoothed %.3f / %.2f"
                  " | FGO step %.2f ms  VO chi2 mean %.1f/6\n",
                  r, a_e.ate_rmse, a_e.rot_rmse_deg, a_f.ate_rmse, a_f.rot_rmse_deg, a_s.ate_rmse, a_s.rot_rmse_deg,
                  ms / kf.size(), chi);
   }
   return 0;
}
