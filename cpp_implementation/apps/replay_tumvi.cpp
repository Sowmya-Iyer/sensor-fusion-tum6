/// Replay TUM-VI IMU + exported ICP-VO (+ seeded synthetic absolute fixes) through the ESKF and the
/// fixed-lag smoother. C++ counterpart of python_implementation/replay.py; the inputs are bit-identical
/// to the Python run because the VO and the fixes come from the CSVs written by export_vo_csv.py.
///
/// usage: replay_tumvi <dataset_root> <export_dir> [eskf|fgo]

#include "sf/eskf.hpp"
#include "sf/fixed_lag_smoother.hpp"
#include "sf/metrics.hpp"
#include "sf/tumvi.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <numeric>
#include <optional>
#include <string>

using namespace sf;

namespace
{
   const std::array<double, 5> kP0 = { 1e-4, 0.25, 1e-4, 0.04, 1e-4 };
   const ImuNoise              kImu{};   // TUM-VI imu_config defaults

   Mat6 diag6(double st, double sr)
   {
      Vec6 d;
      d << Vec3::Constant(st * st), Vec3::Constant(sr * sr);
      return d.asDiagonal();
   }

   const Mat6 kRvo = diag6(0.01, 0.5 * kPi / 180.0);
   const Mat6 kRab = diag6(0.05, 2.0 * kPi / 180.0);

   double nowMs()
   {
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
   }

   double mean(const std::vector<double>& x)
   {
      return x.empty() ? 0.0 : std::accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(x.size());
   }

   struct Inputs
   {
      const TumVi&                   ds;
      const std::vector<VoRow>&      vo;
      std::map<int, std::vector<FixRow>> fixes;   // period [s] -> fix stream
   };

   struct EskfConfig
   {
      std::string name;
      int         abs_period = 0;      // 0 = VO only
      double      latency    = 0.0;
      bool        rollback   = true;
      bool        huber      = false;
      bool        adaptive   = false;
   };

   struct RunOutput
   {
      std::vector<double> t;
      std::vector<Mat4>   est, gt;
      std::vector<double> nees, step_ms, vo_nis, abs_nis;
      std::vector<long>   frame;
   };

   void initBias(const TumVi& ds, const Mat3& R0, Vec3& ba, Vec3& bg)
   {
      ba.setZero();
      bg.setZero();
      for (int k = 0; k < 10; ++k)
      {
         ba += ds.imu[k].accel / 10.0;
         bg += ds.imu[k].gyro / 10.0;
      }
      ba -= R0.transpose() * Vec3(0, 0, kGravity);
   }

   long imuIndexAt(const TumVi& ds, double t)   // searchsorted(imu_t, t, 'right') - 1
   {
      return static_cast<long>(std::upper_bound(ds.imu.begin(), ds.imu.end(), t,
                                                [](double x, const ImuSample& s) { return x < s.t; }) - ds.imu.begin()) - 1;
   }

   // ------------------------------------------------------------------------------------------ ESKF
   RunOutput runEskf(const Inputs& in, const EskfConfig& c)
   {
      struct State
      {
         std::optional<Eskf> f;
         double              t_cur = 0.0;
         long                k     = 0;
         double              scale = 1.0;
      };
      struct Pending
      {
         double avail;
         long   frame;
         Mat4   A;
      };
      const auto&       ds = in.ds;
      const auto&       vo = in.vo;
      State             st;
      std::map<long, std::optional<State>> snaps;
      std::vector<Pending> pending;
      std::map<long, Mat4> fix_at;
      if (c.abs_period > 0)
      {
         for (const auto& fx : in.fixes.at(c.abs_period))
         {
            fix_at[fx.frame] = fx.A;
         }
      }
      UpdateOptions uopt;
      if (c.huber)
      {
         uopt.huber_k = 3.0;
      }
      RunOutput out;

      auto propagateTo = [&](double t) {
         Eskf& f = *st.f;
         while (st.k + 1 < static_cast<long>(ds.imu.size()) && ds.imu[st.k + 1].t <= t)
         {
            const auto& s = ds.imu[std::max(st.k, 0L)];
            f.propagate(s.accel, s.gyro, ds.imu[st.k + 1].t - st.t_cur);
            st.t_cur = ds.imu[st.k + 1].t;
            ++st.k;
         }
         const auto& s = ds.imu[std::max(st.k, 0L)];
         f.propagate(s.accel, s.gyro, t - st.t_cur);
         st.t_cur = t;
      };
      auto voStep = [&](long i) {
         Eskf& f = *st.f;
         if (vo[i].ok && vo[i].src == f.cloneId())
         {
            const auto r = f.updateVo(vo[i].D, kRvo * st.scale, uopt);
            if (c.adaptive)
            {
               // covariance matching: nudge the VO noise scale so that E[NIS] -> 6
               st.scale = std::clamp(st.scale * std::pow(r.nis / 6.0, 0.05), 0.02, 50.0);
            }
         }
      };
      auto cloneStep = [&](long i) {
         if (vo[i].ok || vo[i].reset)
         {
            st.f->clone(i);
         }
      };

      for (long i = 0; i < static_cast<long>(vo.size()); ++i)
      {
         const double t = vo[i].t;
         const auto   G = ds.gtPoseAt(t);
         if (!st.f)
         {
            if (!G)
            {
               continue;
            }
            const Mat3 R0 = G->topLeftCorner<3, 3>();
            Vec3       ba, bg;
            initBias(ds, R0, ba, bg);
            st.f.emplace(G->topRightCorner<3, 1>(), R0, Vec3::Zero(), ba, bg, kImu, kP0);
            st.f->clone(i);
            st.t_cur = t;
            st.k     = imuIndexAt(ds, t);
            snaps[i] = st;
         }
         else
         {
            const double c0 = nowMs();
            propagateTo(t);
            voStep(i);
            if (auto it = fix_at.find(i); it != fix_at.end())
            {
               pending.push_back({ t + c.latency, i, it->second });
            }
            std::vector<Pending> ready, wait;
            for (auto& p : pending)
            {
               (p.avail <= t + 1e-9 ? ready : wait).push_back(p);
            }
            pending.swap(wait);
            long replay_from = -1;
            for (const auto& p : ready)
            {
               if (p.frame == i || !c.rollback)
               {
                  st.f->updateAbs(p.A, kRab, uopt);
               }
               else if (auto s = snaps.find(p.frame); s != snaps.end() && s->second)
               {
                  st = *s->second;                 // snapshot is pre-clone at the capture frame
                  st.f->updateAbs(p.A, kRab, uopt);
                  replay_from = p.frame;
               }
            }
            if (replay_from >= 0)
            {
               cloneStep(replay_from);
               for (long j = replay_from + 1; j <= i; ++j)
               {
                  propagateTo(vo[j].t);
                  voStep(j);
                  if (j < i)
                  {
                     snaps[j] = st;
                     cloneStep(j);
                  }
               }
            }
            snaps[i] = c.latency > 0 ? std::optional<State>(st) : std::nullopt;
            cloneStep(i);
            for (auto s = snaps.begin(); s != snaps.end();)
            {
               s = (vo[s->first].t < t - 2 * c.latency - 1e-6) ? snaps.erase(s) : std::next(s);
            }
            out.step_ms.push_back(nowMs() - c0);
         }
         if (G)
         {
            out.t.push_back(t);
            out.est.push_back(st.f->pose());
            out.gt.push_back(*G);
            out.nees.push_back(st.f->nees(*G));
            out.frame.push_back(i);
         }
      }
      out.vo_nis  = st.f->vo_nis;
      out.abs_nis = st.f->abs_nis;
      return out;
   }

   // ------------------------------------------------------------------------------------------ factor graph
   struct FgoOutput
   {
      RunOutput online, smoothed;
      double    vo_chi2_mean = 0.0;
   };

   FgoOutput runFgo(const Inputs& in, int abs_period, double latency, int kf_step = 4)
   {
      const auto& ds = in.ds;
      const auto& vo = in.vo;
      std::map<long, Mat4> fix_at;
      if (abs_period > 0)
      {
         for (const auto& fx : in.fixes.at(abs_period))
         {
            fix_at[fx.frame] = fx.A;
         }
      }
      struct Pending
      {
         double avail;
         long   frame;
         Mat4   A;
      };
      std::vector<Pending>             pending;
      std::optional<FixedLagSmoother>  sm;
      SmootherOptions                  so;   // TUM-VI noise defaults, window 10, 3 iterations
      double t_cur = 0.0;
      long   k = 0, last_kf = 0, chain_end = 0, nvo = 0;
      bool   chain_ok = true;
      Mat4   Dc = Mat4::Identity();
      FgoOutput out;
      std::map<long, Mat4> gt_of;

      for (long i = 0; i < static_cast<long>(vo.size()); ++i)
      {
         const double t = vo[i].t;
         const auto   G = ds.gtPoseAt(t);
         if (!sm)
         {
            if (!G)
            {
               continue;
            }
            Node n0;
            n0.t   = t;
            n0.fid = i;
            n0.p   = G->topRightCorner<3, 1>();
            n0.R   = G->topLeftCorner<3, 3>();
            initBias(ds, n0.R, n0.ba, n0.bg);
            sm.emplace(n0, kP0, so);
            t_cur   = t;
            k       = imuIndexAt(ds, t);
            last_kf = chain_end = i;
            out.online.t.push_back(t);
            out.online.est.push_back(sm->latest().T());
            out.online.gt.push_back(*G);
            out.online.frame.push_back(i);
            continue;
         }
         while (k + 1 < static_cast<long>(ds.imu.size()) && ds.imu[k + 1].t <= t)
         {
            const auto& s = ds.imu[std::max(k, 0L)];
            sm->addImu(s.accel, s.gyro, ds.imu[k + 1].t - t_cur);
            t_cur = ds.imu[k + 1].t;
            ++k;
         }
         const auto& s = ds.imu[std::max(k, 0L)];
         sm->addImu(s.accel, s.gyro, t - t_cur);
         t_cur = t;
         if (vo[i].ok)
         {
            if (chain_ok && vo[i].src == chain_end)
            {
               Dc = Dc * vo[i].D;
               ++nvo;
            }
            else
            {
               chain_ok = false;
            }
            chain_end = i;
         }
         else if (vo[i].reset)
         {
            chain_ok  = false;
            chain_end = i;
         }
         const bool fix_due = fix_at.count(i) > 0;
         if (i - last_kf < kf_step && !fix_due)
         {
            continue;
         }
         const double c0 = nowMs();
         sm->addNode(t, i);
         if (chain_ok && chain_end == i && nvo > 0)
         {
            sm->addRelPose(last_kf, i, Dc, kRvo * static_cast<double>(nvo));
         }
         if (fix_due)
         {
            pending.push_back({ t + latency, i, fix_at[i] });
         }
         std::vector<Pending> wait;
         for (const auto& p : pending)
         {
            if (p.avail <= t + 1e-9)
            {
               sm->addAbsPose(p.frame, p.A, kRab);   // attaches to the capture keyframe if still in the window
            }
            else
            {
               wait.push_back(p);
            }
         }
         pending.swap(wait);
         sm->optimize();
         out.online.step_ms.push_back(nowMs() - c0);
         if (G)
         {
            out.online.t.push_back(t);
            out.online.est.push_back(sm->latest().T());
            out.online.gt.push_back(*G);
            out.online.frame.push_back(i);
         }
         last_kf = chain_end = i;
         chain_ok = true;
         Dc  = Mat4::Identity();
         nvo = 0;
      }
      std::map<long, Mat4> smoothed;
      for (const auto& m : sm->marginalised())
      {
         smoothed[m.fid] = m.T;
      }
      for (const auto& n : sm->window())
      {
         smoothed[n.fid] = n.T();
      }
      out.smoothed       = out.online;
      for (size_t j = 0; j < out.smoothed.frame.size(); ++j)
      {
         out.smoothed.est[j] = smoothed.at(out.smoothed.frame[j]);
      }
      out.vo_chi2_mean = mean(sm->vo_chi2);
      return out;
   }

   RunOutput subset(const RunOutput& r, const std::vector<long>& frames)
   {
      std::map<long, size_t> pos;
      for (size_t j = 0; j < r.frame.size(); ++j)
      {
         pos[r.frame[j]] = j;
      }
      RunOutput o;
      for (long f : frames)
      {
         if (auto it = pos.find(f); it != pos.end())
         {
            o.t.push_back(r.t[it->second]);
            o.est.push_back(r.est[it->second]);
            o.gt.push_back(r.gt[it->second]);
         }
      }
      return o;
   }

   void show(const std::string& name, const RunOutput& r, const std::string& extra = "")
   {
      const auto a = evaluate(r.t, r.est, r.gt, true);
      const auto u = evaluate(r.t, r.est, r.gt, false);
      std::printf("%-46s ATE %6.3f rot %5.1f  RPE1s %.3f/%4.1f | uATE %6.3f urot %5.1f final %5.2f %s\n", name.c_str(),
                  a.ate_rmse, a.rot_rmse_deg, a.rpe_t_rmse, a.rpe_r_rmse, u.ate_rmse, u.rot_rmse_deg, u.final_err,
                  extra.c_str());
      std::fflush(stdout);
   }
}

int main(int argc, char** argv)
{
   if (argc < 3)
   {
      std::fprintf(stderr, "usage: %s <dataset_root> <export_dir> [eskf|fgo]\n", argv[0]);
      return 2;
   }
   const std::string mode = argc > 3 ? argv[3] : "eskf";
   const TumVi       ds(argv[1]);
   const auto        vo = loadVo(std::string(argv[2]) + "/vo_body.csv");
   Inputs            in{ ds, vo, {} };
   for (int p : { 2, 5, 10 })
   {
      in.fixes[p] = loadFixes(std::string(argv[2]) + "/fixes_" + std::to_string(p) + "s.csv");
   }
   std::printf("imu %zu  mocap %zu  frames %zu\n", ds.imu.size(), ds.gt.size(), vo.size());

   if (mode == "eskf")
   {
      const std::vector<EskfConfig> cfgs = {
         { "ESKF, VO only" },
         { "ESKF, abs 2s", 2 },
         { "ESKF, abs 5s", 5 },
         { "ESKF, abs 10s", 10 },
         { "ESKF+Huber, VO only", 0, 0.0, true, true },
         { "ESKF+Huber, abs 5s", 5, 0.0, true, true },
         { "ESKF+Huber+adaptive R, VO only", 0, 0.0, true, true, true },
         { "ESKF+Huber+adaptive R, abs 2s", 2, 0.0, true, true, true },
         { "ESKF+Huber+adaptive R, abs 5s", 5, 0.0, true, true, true },
         { "ESKF+H+A, abs 5s, 0.3s latency, naive", 5, 0.3, false, true, true },
         { "ESKF+H+A, abs 5s, 0.3s latency, rollback", 5, 0.3, true, true, true },
         { "ESKF+H+A, abs 5s, 1.0s latency, naive", 5, 1.0, false, true, true },
         { "ESKF+H+A, abs 5s, 1.0s latency, rollback", 5, 1.0, true, true, true },
      };
      for (const auto& c : cfgs)
      {
         const auto r = runEskf(in, c);
         char       extra[160];
         std::snprintf(extra, sizeof(extra), "| VO NIS %5.1f NEES %6.1f | %.3f ms/frame", mean(r.vo_nis), mean(r.nees),
                       mean(r.step_ms));
         show(c.name, r, extra);
      }
   }
   else if (mode == "fgo")
   {
      struct C
      {
         const char* name;
         int         period;
         double      latency;
      };
      for (const C c : { C{ "VO only", 0, 0.0 }, C{ "abs 2s", 2, 0.0 }, C{ "abs 5s", 5, 0.0 }, C{ "abs 10s", 10, 0.0 },
                         C{ "abs 5s, 1.0s latency", 5, 1.0 } })
      {
         const auto f = runFgo(in, c.period, c.latency);
         EskfConfig ec{ "", c.period, c.latency, true, true };
         const auto e = runEskf(in, ec);
         char       x1[96], x2[96], x3[96];
         std::snprintf(x1, sizeof(x1), "| %.3f ms/frame", mean(e.step_ms));
         std::snprintf(x2, sizeof(x2), "| %.2f ms/keyframe, %zu kf", mean(f.online.step_ms), f.online.t.size());
         std::snprintf(x3, sizeof(x3), "| VO chi2 mean %.1f", f.vo_chi2_mean);
         show(std::string("ESKF+Huber   | ") + c.name, subset(e, f.online.frame), x1);
         show(std::string("FGO online   | ") + c.name, f.online, x2);
         show(std::string("FGO smoothed | ") + c.name, f.smoothed, x3);
      }
   }
   else
   {
      std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
      return 2;
   }
   return 0;
}
