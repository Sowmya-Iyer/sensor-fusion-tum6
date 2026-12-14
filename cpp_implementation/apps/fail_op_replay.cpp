/// Fault-injection validation of the fail-operational pose on the recorded TUM-VI run (port of
/// python_implementation/fail_op_replay.py).
///
/// usage: fail_op_replay <failop_streams dir> [out.csv] [--log]
///   <failop_streams dir> is written by `python fail_op_replay.py <ds> <cache> export`: the nominal IMU / VO / fix
///   streams, the initial state and the 20 Hz output ticks with ground truth. Faults are injected here, with the
///   same deterministic rules as faults.py, so the table can be compared row by row with the Python one.

#include "sf/eskf.hpp"
#include "sf/fail_operational.hpp"
#include "sf/faults.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using namespace sf;

namespace
{
   constexpr double kNaN     = std::numeric_limits<double>::quiet_NaN();
   constexpr double kInf     = std::numeric_limits<double>::infinity();
   constexpr double kSnapKeep = 8.0;
   const Vec3       kAbsSigma(0.05, 2.0 * kPi / 180.0, 0.0);
   const Vec3       kVoSigma(0.01, 0.5 * kPi / 180.0, 0.0);
   const std::array<double, 5> kP0 = { 1e-4, 0.25, 1e-4, 0.04, 1e-4 };

   std::vector<std::vector<double>> readCsv(const std::string& path)
   {
      std::ifstream in(path);
      if (!in)
      {
         throw std::runtime_error("cannot open " + path);
      }
      std::vector<std::vector<double>> rows;
      std::string                      line;
      while (std::getline(in, line))
      {
         if (line.empty() || line[0] == '#')
         {
            continue;
         }
         std::vector<double> row;
         std::stringstream   ss(line);
         std::string         cell;
         while (std::getline(ss, cell, ','))
         {
            row.push_back(std::strtod(cell.c_str(), nullptr));
         }
         rows.push_back(std::move(row));
      }
      return rows;
   }

   Mat4 top34(const std::vector<double>& v, std::size_t off)
   {
      Mat4 T = Mat4::Identity();
      for (int r = 0; r < 3; ++r)
      {
         for (int c = 0; c < 4; ++c)
         {
            T(r, c) = v[off + 4 * r + c];
         }
      }
      return T;
   }

   Eigen::VectorXd flat(const Mat4& T)
   {
      return Eigen::Map<const Eigen::VectorXd>(T.data(), 16);
   }

   struct Init
   {
      double t;
      Vec3   acc, gyr, ba, bg;
      Mat4   G;
   };
   struct Tick
   {
      double t;
      bool   has_gt;
      Mat4   G;
   };
   struct Data
   {
      Init                init;
      ImuStream           imu;
      std::vector<VoMsg>  vo;
      std::vector<AbsMsg> abs;
      std::vector<Tick>   ticks;
   };

   Data load(const std::string& dir)
   {
      Data d;
      for (const auto& r : readCsv(dir + "/imu.csv"))
      {
         d.imu.t_rx.push_back(r[0]);
         d.imu.stamp.push_back(r[1]);
         d.imu.acc.emplace_back(r[2], r[3], r[4]);
         d.imu.gyr.emplace_back(r[5], r[6], r[7]);
      }
      for (const auto& r : readCsv(dir + "/vo.csv"))
      {
         VoMsg m{ r[0], r[1], std::nullopt, top34(r, 3) };
         if (!std::isnan(r[2]))
         {
            m.src_stamp = r[2];
         }
         d.vo.push_back(m);
      }
      for (const auto& r : readCsv(dir + "/abs.csv"))
      {
         d.abs.push_back({ r[0], r[1], top34(r, 2) });
      }
      const auto i = readCsv(dir + "/init.csv").at(0);
      d.init       = { i[0], Vec3(i[1], i[2], i[3]), Vec3(i[4], i[5], i[6]), Vec3(i[19], i[20], i[21]),
                       Vec3(i[22], i[23], i[24]), top34(i, 7) };
      for (const auto& r : readCsv(dir + "/ticks.csv"))
      {
         d.ticks.push_back({ r[0], r[1] != 0.0, top34(r, 2) });
      }
      return d;
   }

   // ------------------------------------------------------------------------------------------ replay
   enum Kind
   {
      kImu  = 0,
      kVo   = 1,
      kAbs  = 2,
      kTick = 3
   };
   struct Event
   {
      double t;
      int    kind;
      int    k;
   };
   struct Row
   {
      double t;
      int    mode;
      double ep, er, sig;
   };
   struct State
   {
      Eskf   f;
      double t_f;
      Vec3   acc, gyr;
      double clone;
   };
   struct RunResult
   {
      std::vector<Row>                             rows;
      std::vector<std::pair<double, std::string>>  log;
      int                                          rollbacks = 0;
      double                                       ms_per_event = 0.0;
   };

   RunResult run(const Data& d, const ImuStream& imu, const std::vector<VoMsg>& vo, const std::vector<AbsMsg>& abs,
                 bool supervised, const FailOpConfig& cfg)
   {
      const Mat6 Rvo = (Vec6() << Vec3::Constant(kVoSigma(0) * kVoSigma(0)), Vec3::Constant(kVoSigma(1) * kVoSigma(1)))
                          .finished().asDiagonal();
      const Mat6 Rab = (Vec6() << Vec3::Constant(kAbsSigma(0) * kAbsSigma(0)), Vec3::Constant(kAbsSigma(1) * kAbsSigma(1)))
                          .finished().asDiagonal();
      const UpdateOptions gate_vo{ cfg.gate_vo, cfg.huber_k }, gate_abs{ cfg.gate_abs, cfg.huber_k }, huber{ std::nullopt, cfg.huber_k };

      State st{ Eskf(d.init.G.topRightCorner<3, 1>(), d.init.G.topLeftCorner<3, 3>(), Vec3::Zero(), d.init.ba, d.init.bg,
                     ImuNoise{}, kP0),
                d.init.t, d.init.acc, d.init.gyr, d.init.t };
      st.f.clone(0);
      HealthMonitor mon(cfg, d.init.t);

      std::vector<Event> ev;
      ev.reserve(imu.t_rx.size() + vo.size() + abs.size() + d.ticks.size());
      for (std::size_t k = 0; k < imu.t_rx.size(); ++k) ev.push_back({ imu.t_rx[k], kImu, int(k) });
      for (std::size_t k = 0; k < vo.size(); ++k) ev.push_back({ vo[k].t_rx, kVo, int(k) });
      for (std::size_t k = 0; k < abs.size(); ++k) ev.push_back({ abs[k].t_rx, kAbs, int(k) });
      for (std::size_t k = 0; k < d.ticks.size(); ++k) ev.push_back({ d.ticks[k].t, kTick, int(k) });
      std::stable_sort(ev.begin(), ev.end(),
                       [](const Event& a, const Event& b) { return a.t < b.t || (a.t == b.t && a.kind < b.kind); });

      std::vector<char> imu_used(imu.t_rx.size(), 0), vo_used(vo.size(), 0), abs_used(abs.size(), 0);
      std::deque<std::tuple<double, int, State>> snaps;
      bool                                        replay_vo = false;
      RunResult                                   res;

      const auto propagateTo = [&](double t)
      {
         if (t > st.t_f)
         {
            st.f.propagate(st.acc, st.gyr, t - st.t_f);
            st.t_f = t;
         }
      };
      const auto cloneAt = [&](double stamp)
      {
         st.f.clone(-1);
         st.clone = stamp;
      };
      const auto srcMatches = [&](const VoMsg& m) { return m.src_stamp && std::abs(*m.src_stamp - st.clone) < 1e-9; };

      std::function<void(int, bool)> handle;

      // restore the newest snapshot at or before t_back, replay up to i_now (exclusive) under one hypothesis,
      // apply the referee fix
      const auto replayHypothesis = [&](int i_now, double t_back, bool with_vo, const AbsMsg& fix, double& nis, bool& ok,
                                        double& t_s)
      {
         std::size_t j = 0;
         for (std::size_t q = 0; q < snaps.size(); ++q)
         {
            if (std::get<0>(snaps[q]) <= t_back)
            {
               j = q;
            }
         }
         t_s           = std::get<0>(snaps[j]);
         const int i_s = std::get<1>(snaps[j]);
         st            = std::get<2>(snaps[j]);
         if (with_vo)
         {
            st.f.reopenBias(cfg.reopen_sigma_ba, cfg.reopen_sigma_bg);
         }
         replay_vo = with_vo;
         for (int q = i_s + 1; q < i_now; ++q)
         {
            handle(q, true);
         }
         propagateTo(fix.stamp);
         const UpdateResult u = st.f.updateAbs(fix.A, Rab, gate_abs);
         nis                  = u.nis;
         ok                   = u.accepted;
         return st;
      };

      handle = [&](int i, bool replay)
      {
         const auto [t_rx, kind, k] = ev[i];
         if (kind == kImu)
         {
            const double s = imu.stamp[k];
            if (supervised && !replay)
            {
               Eigen::VectorXd sample(6);
               sample << imu.acc[k], imu.gyr[k];
               if (mon.imu.inputGate(s, t_rx, cfg.imu_max_age, cfg.future_tol, &sample, cfg.imu_frozen_n))
               {
                  return;
               }
               imu_used[k]       = 1;
               const bool was_ok = mon.imuOk(t_rx);
               mon.imu.acceptWithoutUpdate(t_rx);
               if (!was_ok)
               {
                  propagateTo(s);
                  st.f.reopenMotion(1.0, 1.0);
                  mon.log(t_rx, "IMU back: position / velocity uncertainty re-opened");
               }
            }
            else if (replay && !imu_used[k])
            {
               return;
            }
            propagateTo(s);   // unsupervised: a stamp in the future propagates ahead of time
            st.acc = imu.acc[k];
            st.gyr = imu.gyr[k];
         }
         else if (kind == kVo)
         {
            const VoMsg& m = vo[k];
            if (!supervised)
            {
               propagateTo(t_rx);
               st.f.updateVo(m.D, Rvo, huber);   // trusts the message: relative to the last clone
               cloneAt(m.stamp);
               return;
            }
            if (replay)
            {
               if (replay_vo && vo_used[k])
               {
                  propagateTo(m.stamp);
                  if (srcMatches(m))
                  {
                     st.f.updateVo(m.D, Rvo, gate_vo);
                  }
                  cloneAt(m.stamp);
               }
               return;
            }
            const Eigen::VectorXd val = flat(m.D);
            if (mon.vo.inputGate(m.stamp, t_rx, cfg.vo_max_age, cfg.future_tol, &val, cfg.vo_frozen_n))
            {
               return;
            }
            const int use = mon.voUsable(t_rx);
            if (!mon.imuOk(t_rx) || use == 0)
            {
               cloneAt(m.stamp);
               return;
            }
            propagateTo(m.stamp);
            if (use == 2)
            {
               if (srcMatches(m))
               {
                  const auto [r, S] = st.f.voInnovation(m.D, Rvo);
                  mon.vo.shadow(r, S);
                  mon.afterVoShadow(t_rx);
               }
               cloneAt(m.stamp);
               return;
            }
            vo_used[k] = 1;
            if (srcMatches(m))
            {
               const UpdateResult u = st.f.updateVo(m.D, Rvo, gate_vo);
               mon.vo.record(t_rx, u.accepted, &st.f.lastInnovation(), &st.f.lastInnovationCov());
               if (mon.afterVoUpdate(t_rx))
               {
                  const double c = mon.contamination();
                  st.f.reopenBias(cfg.reopen_sigma_ba, cfg.reopen_sigma_bg);
                  st.f.reopenMotion((c / 3) * (c / 3), (c / 6) * (c / 6));   // summed innovation as a 3-sigma bound
                  mon.bias_hist.clear();
               }
            }
            cloneAt(m.stamp);
            mon.checkBiasJump(t_rx, st.f);
         }
         else if (kind == kAbs)
         {
            const AbsMsg& m = abs[k];
            if (!supervised)
            {
               propagateTo(t_rx);
               st.f.updateAbs(m.A, Rab, huber);
               return;
            }
            if (replay)
            {
               if (abs_used[k])
               {
                  propagateTo(m.stamp);
                  st.f.updateAbs(m.A, Rab, gate_abs);
               }
               return;
            }
            const Eigen::VectorXd val = flat(m.A);
            if (mon.abs.inputGate(m.stamp, t_rx, cfg.abs_max_age, cfg.future_tol, &val, cfg.abs_frozen_n))
            {
               return;
            }
            if (mon.abs_latched || !mon.imuOk(t_rx))
            {
               return;
            }
            abs_used[k] = 1;
            propagateTo(m.stamp);
            if (mon.need_reloc && mon.s_imu != Health::Failed)
            {
               st.f.relocalise(m.A, kAbsSigma(0) * kAbsSigma(0), kAbsSigma(1) * kAbsSigma(1));
               mon.abs.record(t_rx, true);
               mon.relocalised(t_rx);
               return;
            }
            const UpdateResult u  = st.f.updateAbs(m.A, Rab, gate_abs);
            bool               ok = u.accepted;
            mon.abs.record(t_rx, ok, &st.f.lastInnovation(), &st.f.lastInnovationCov());
            if (mon.refereeDue(t_rx) && !snaps.empty())
            {
               const State  live  = st;
               const double onset = *mon.conflict_since;
               double       n_imu, n_vo, t_s, t_s2;
               bool         ok_imu, ok_vo;
               abs_used[k]         = 0;   // the fix is applied by each hypothesis replay itself
               const State s_imu   = replayHypothesis(i, onset - cfg.rollback_s, true, m, n_imu, ok_imu, t_s);
               const State s_vo    = replayHypothesis(i, onset - cfg.rollback_s, false, m, n_vo, ok_vo, t_s2);
               abs_used[k]         = 1;
               const std::string v = mon.referee(t_rx, n_imu, n_vo);
               if (v.empty())
               {
                  st = live;   // inconclusive: keep the filter as it was
               }
               else
               {
                  st = v == "imu_bias" ? s_imu : s_vo;
                  ok = v == "imu_bias" ? ok_imu : ok_vo;
                  while (!snaps.empty() && std::get<0>(snaps.back()) > t_s)
                  {
                     snaps.pop_back();
                  }
                  ++res.rollbacks;
                  mon.bias_hist.clear();
                  mon.abs.results.back() = { t_rx, ok };
                  if (ok)
                  {
                     mon.abs.consec_reject = 0;
                     mon.abs.last_good_t   = t_rx;
                  }
               }
            }
            else if (!ok)
            {
               if (mon.absRejected(t_rx, m.A, st.f) == "relocalise")
               {
                  st.f.relocalise(m.A, kAbsSigma(0) * kAbsSigma(0), kAbsSigma(1) * kAbsSigma(1));
                  mon.abs.record(t_rx, true);
                  mon.relocalised(t_rx);
               }
            }
            mon.checkBiasJump(t_rx, st.f);
         }
         else   // output tick
         {
            if (supervised && !replay && !mon.imuOk(t_rx))
            {
               st.t_f = std::max(st.t_f, t_rx);   // IMU failed: freeze, never integrate stale samples
            }
            else
            {
               propagateTo(t_rx);
            }
            if (replay)
            {
               return;
            }
            const Mode mode = supervised ? mon.updateMode(t_rx, st.f) : Mode::Full;
            if (supervised)
            {
               snaps.emplace_back(t_rx, i, st);
               while (!snaps.empty() && std::get<0>(snaps.front()) < t_rx - kSnapKeep)
               {
                  snaps.pop_front();
               }
            }
            const Tick&  tk  = d.ticks[k];
            const double sig = std::sqrt(std::max(
               Eigen::SelfAdjointEigenSolver<Mat3>(st.f.P().topLeftCorner<3, 3>()).eigenvalues().maxCoeff(), 0.0));
            double ep = kNaN, er = kNaN;
            if (tk.has_gt && st.f.p().allFinite())
            {
               ep = (st.f.p() - tk.G.topRightCorner<3, 1>()).norm();
               er = so3Log(st.f.R().transpose() * tk.G.topLeftCorner<3, 3>()).norm() * 180.0 / kPi;
            }
            res.rows.push_back({ t_rx, static_cast<int>(mode), ep, er, sig });
         }
      };

      const auto c0 = std::chrono::steady_clock::now();
      for (int i = 0; i < static_cast<int>(ev.size()); ++i)
      {
         handle(i, false);
      }
      res.ms_per_event = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count() / ev.size();
      res.log          = mon.reasons;
      return res;
   }

   // ------------------------------------------------------------------------------------------ scoring
   struct Score
   {
      int    worst = 0;
      double t_detect = kNaN, t_recover = kNaN, max_err_live = kNaN, max_err_fault = kNaN, max_rot_fault = kNaN;
      int    viol_window = 0, viol_pre = 0, viol_post = 0;
   };

   Score score(const std::vector<Row>& rows, double t_start, const std::vector<Fault>& faults, double kappa)
   {
      double a = faults.empty() ? 0.0 : kInf, b = faults.empty() ? kInf : -kInf;
      for (const Fault& f : faults)
      {
         a = std::min(a, f.t0);
         b = std::max(b, f.t1);
      }
      Score s;
      for (const Row& r : rows)
      {
         const double rel = r.t - t_start;
         if (rel >= a && rel < b + 5.0)
         {
            s.worst = std::max(s.worst, r.mode);
            if (!faults.empty() && std::isnan(s.t_detect) && r.mode > 0)
            {
               s.t_detect = rel - a;
            }
         }
      }
      if (!faults.empty())
      {
         const double ref = std::isfinite(b) ? b : (std::isnan(s.t_detect) ? kInf : a + s.t_detect);
         for (const Row& r : rows)
         {
            if (r.t - t_start >= ref && r.mode == 0)
            {
               s.t_recover = r.t - t_start - ref;
               break;
            }
         }
      }
      const double t_alert = a + (std::isnan(s.t_detect) ? kInf : s.t_detect);
      for (const Row& r : rows)
      {
         const double rel  = r.t - t_start;
         const bool   win  = rel >= a && rel < b + 5.0;
         const bool   live = r.mode < 3 && !std::isnan(r.ep);
         if (win && !std::isnan(r.ep))
         {
            s.max_err_fault = std::isnan(s.max_err_fault) ? r.ep : std::max(s.max_err_fault, r.ep);
            s.max_rot_fault = std::isnan(s.max_rot_fault) ? r.er : std::max(s.max_rot_fault, r.er);
            if (live)
            {
               s.max_err_live = std::isnan(s.max_err_live) ? r.ep : std::max(s.max_err_live, r.ep);
            }
         }
         if (win && live && r.ep > 3.0 * kappa * r.sig)
         {
            ++s.viol_window;
            (rel < t_alert ? s.viol_pre : s.viol_post) += 1;
         }
      }
      return s;
   }

   std::string fmtOpt(double v, const char* f)
   {
      if (std::isnan(v))
      {
         return "-";
      }
      char buf[32];
      std::snprintf(buf, sizeof(buf), f, v);
      return buf;
   }
}

int main(int argc, char** argv)
{
   if (argc < 2)
   {
      std::cerr << "usage: fail_op_replay <failop_streams dir> [out.csv] [--log]\n";
      return 1;
   }
   bool        print_log = false;
   std::string out_csv;
   for (int i = 2; i < argc; ++i)
   {
      std::string a = argv[i];
      if (a == "--log")
      {
         print_log = true;
      }
      else
      {
         out_csv = a;
      }
   }
   const Data         d = load(argv[1]);
   const FailOpConfig cfg;
   std::printf("loaded %zu imu, %zu vo, %zu fixes, %zu ticks\n", d.imu.t_rx.size(), d.vo.size(), d.abs.size(),
               d.ticks.size());
   std::printf("%-44s %-16s %-3s %7s %8s %8s %22s | %s\n", "scenario", "worst mode", "ok", "detect", "recover", "max err",
               "PL viol pre/post alert", "unsupervised: max err, PL viol");
   std::ofstream csv;
   if (!out_csv.empty())
   {
      csv.open(out_csv);
      csv.precision(10);
      csv << "scenario,worst,passed,t_detect,t_recover,max_err_live,viol_pre,viol_post,unsup_max_err,unsup_viol,"
             "rollbacks,us_per_event\n";
   }
   int n_pass = 0;
   const auto all = scenarios();
   for (const Scenario& sc : all)
   {
      ImuStream           imu = d.imu;
      std::vector<VoMsg>  vo  = d.vo;
      std::vector<AbsMsg> abs = d.abs;
      inject(imu, vo, abs, sc.faults, d.init.t);
      const RunResult rs = run(d, imu, vo, abs, true, cfg);
      const RunResult rn = run(d, imu, vo, abs, false, cfg);
      const Score     s  = score(rs.rows, d.init.t, sc.faults, cfg.kappa);
      const Score     u  = score(rn.rows, d.init.t, sc.faults, cfg.kappa);
      const std::string worst = modeName(static_cast<Mode>(s.worst));
      const bool passed = std::find(sc.expected_worst.begin(), sc.expected_worst.end(), worst) != sc.expected_worst.end() &&
                          (!sc.must_recover || !std::isnan(s.t_recover));
      n_pass += passed;
      std::printf("%-44s %-16s %-3s %7s %8s %7.2fm %10d /%4d      | %7.2fm %6.1fdeg %6d\n", sc.name.c_str(), worst.c_str(),
                  passed ? "yes" : "NO", fmtOpt(s.t_detect, "%.2fs").c_str(), fmtOpt(s.t_recover, "%.1fs").c_str(),
                  s.max_err_live, s.viol_pre, s.viol_post, u.max_err_fault, u.max_rot_fault, u.viol_window);
      if (print_log)
      {
         for (const auto& [t, r] : rs.log)
         {
            if (t - d.init.t >= (sc.faults.empty() ? -1.0 : sc.faults[0].t0 - 0.01) && r.find("vo ->") != 0)
            {
               std::printf("        %7.2f %s\n", t - d.init.t, r.c_str());
            }
         }
      }
      if (csv)
      {
         csv << '"' << sc.name << "\"," << worst << ',' << passed << ',' << s.t_detect << ',' << s.t_recover << ','
             << s.max_err_live << ',' << s.viol_pre << ',' << s.viol_post << ',' << u.max_err_fault << ','
             << u.viol_window << ',' << rs.rollbacks << ',' << rs.ms_per_event * 1e3 << '\n';
      }
      std::fflush(stdout);
   }
   std::printf("%d / %zu scenarios reach the expected worst mode and recover as specified\n", n_pass, all.size());
   return n_pass == static_cast<int>(all.size()) ? 0 : 2;
}
