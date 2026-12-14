#include "sf/fail_operational.hpp"

#include <Eigen/Eigenvalues>

#include <cmath>
#include <cstdio>
#include <limits>

namespace sf
{
   namespace
   {
      constexpr double kInf = std::numeric_limits<double>::infinity();

      std::string fmt(const char* f, double a, double b = 0.0)
      {
         char buf[256];
         std::snprintf(buf, sizeof(buf), f, a, b);
         return buf;
      }

      const char* healthName(Health h)
      {
         static const char* n[] = { "OK", "SUSPECT", "FAILED" };
         return n[static_cast<int>(h)];
      }
   }

   const char* modeName(Mode m)
   {
      static const char* n[] = { "FULL", "DEGRADED", "DEAD_RECKONING", "CONTROLLED_STOP" };
      return n[static_cast<int>(m)];
   }

   // ============================================================================================ Channel
   const char* Channel::inputGate(double stamp, double t_rx, double max_age, double future_tol,
                                  const Eigen::VectorXd* value, int frozen_n)
   {
      if (last_stamp && stamp <= *last_stamp)
      {
         ++nonmonotonic;
         return "nonmonotonic";
      }
      if (stamp > t_rx + future_tol)
      {
         ++future;
         return "future";
      }
      if (stamp < t_rx - max_age)
      {
         ++stale;
         return "stale";
      }
      last_stamp = stamp;
      if (value && frozen_n > 0)
      {
         if (prev_value.size() == value->size() && prev_value == *value)
         {
            ++frozen_count;
         }
         else
         {
            frozen_count = 0;
            frozen       = false;
         }
         prev_value = *value;
         if (frozen_count + 1 >= frozen_n)
         {
            frozen = true;
            ++frozen_msgs;
            return "frozen";
         }
      }
      prev_msg_t = last_msg_t;
      last_msg_t = t_rx;
      return nullptr;
   }

   void Channel::record(double t, bool ok, const Vec6* rr, const Mat6* S)
   {
      results.push_back({ t, ok });
      if (results.size() > 64)
      {
         results.pop_front();
      }
      if (ok)
      {
         consec_reject = 0;
         last_good_t   = t;
         ++accepted;
         if (rr && S)
         {
            shadow(*rr, *S);
         }
      }
      else
      {
         ++consec_reject;
         ++gated;
      }
   }

   void Channel::shadow(const Vec6& rr, const Mat6& S)
   {
      z.push_back(S.llt().matrixL().solve(rr));
      r.push_back(rr);
      if (z.size() > 200)
      {
         z.pop_front();
      }
      if (r.size() > 200)
      {
         r.pop_front();
      }
   }

   void Channel::acceptWithoutUpdate(double t)
   {
      last_good_t = t;
      ++accepted;
   }

   double Channel::biasStat(int n) const
   {
      if (static_cast<int>(z.size()) < n)
      {
         return 0.0;
      }
      Vec3 m = Vec3::Zero();
      for (auto it = z.end() - n; it != z.end(); ++it)
      {
         m += it->head<3>();
      }
      return (std::sqrt(static_cast<double>(n)) * m / n).cwiseAbs().maxCoeff();
   }

   double Channel::rejectFraction(int n) const
   {
      const int m = std::min<int>(n, static_cast<int>(results.size()));
      if (m == 0)
      {
         return 0.0;
      }
      int bad = 0;
      for (auto it = results.end() - m; it != results.end(); ++it)
      {
         bad += it->accepted ? 0 : 1;
      }
      return static_cast<double>(bad) / m;
   }

   // ============================================================================================ HealthMonitor
   HealthMonitor::HealthMonitor(const FailOpConfig& c, double t0, bool use_abs) :
      cfg(c), imu("imu", c.imu_timeout), vo("vo", c.vo_timeout), abs("abs", c.abs_timeout), t0_(t0),
      use_abs_(use_abs), candidate_since_(t0), imu_suspect_until_(-kInf), vo_excluded_until_(-kInf),
      last_non_full_t_(t0 - 1e9)
   {
      imu.last_good_t = t0;
      abs.last_good_t = t0;
      vo.last_msg_t   = t0;
   }

   int HealthMonitor::voUsable(double t) const
   {
      if (t < vo_excluded_until_)
      {
         return 0;
      }
      return vo_probation_ ? 2 : 1;
   }

   std::pair<Health, std::string> HealthMonitor::imuState(double t, const Eskf& f) const
   {
      if (imu.frozen)
      {
         return { Health::Failed, "frozen" };
      }
      if (imu.timedOut(t))
      {
         return { Health::Failed, "timeout" };
      }
      for (int k = 0; k < 3; ++k)
      {
         const double sa = std::sqrt(std::max(f.P()(9 + k, 9 + k), 0.0));
         const double sg = std::sqrt(std::max(f.P()(12 + k, 12 + k), 0.0));
         if (std::abs(f.bg()(k)) - 3 * sg > cfg.gyro_bias_max || std::abs(f.ba()(k)) - 3 * sa > cfg.accel_bias_max)
         {
            return { Health::Failed, "bias beyond spec (3 sigma)" };
         }
      }
      if (t < imu_suspect_until_ || conflict_since)
      {
         return { Health::Suspect, "bias shift suspected" };
      }
      if (imu_settling_)
      {
         return { Health::Suspect, "bias re-estimate settling" };
      }
      return { Health::Ok, "" };
   }

   std::pair<Health, std::string> HealthMonitor::voState(double t) const
   {
      if (t < vo_excluded_until_)
      {
         return { Health::Failed, "excluded (condemned by bias test)" };
      }
      if (vo_probation_)
      {
         return { Health::Failed, "probation (shadow innovation test)" };
      }
      if (vo.frozen)
      {
         return { Health::Failed, "frozen" };
      }
      if (!vo.last_msg_t || t - *vo.last_msg_t > cfg.vo_timeout)
      {
         return { Health::Failed, "timeout" };
      }
      if (static_cast<int>(vo.results.size()) >= cfg.vo_reject_window &&
          vo.rejectFraction(cfg.vo_reject_window) >= cfg.vo_reject_frac)
      {
         return { Health::Failed, "chi2 rejections" };
      }
      if (conflict_since)
      {
         return { Health::Suspect, "translation innovation biased" };
      }
      return { Health::Ok, "" };
   }

   std::pair<Health, std::string> HealthMonitor::absState(double t) const
   {
      if (!use_abs_)
      {
         return { Health::Failed, "disabled" };
      }
      if (abs_latched)
      {
         return { Health::Failed, "latched (step / offset)" };
      }
      if (abs.frozen)
      {
         return { Health::Failed, "frozen" };
      }
      if (abs.timedOut(t))
      {
         return { Health::Failed, "timeout" };
      }
      if (abs.consec_reject >= cfg.abs_reject_consec)
      {
         return { Health::Failed, "chi2 rejections" };
      }
      return { Health::Ok, "" };
   }

   void HealthMonitor::checkBiasJump(double t, const Eskf& f)
   {
      bias_hist.emplace_back(t, f.bg(), f.ba());
      while (!bias_hist.empty() && t - std::get<0>(bias_hist.front()) > cfg.bias_window_s)
      {
         bias_hist.pop_front();
      }
      if (t - t0_ < cfg.warmup_s || conflict_since)
      {
         return;
      }
      const auto& [t_old, bg_old, ba_old] = bias_hist.front();
      const double dbg = (f.bg() - bg_old).cwiseAbs().maxCoeff();
      const double dba = (f.ba() - ba_old).cwiseAbs().maxCoeff();
      if (imu_settling_ && t >= imu_suspect_until_ && t - t_old > 0.9 * cfg.bias_window_s)
      {
         if (dbg < cfg.settle_frac * cfg.gyro_bias_jump && dba < cfg.settle_frac * cfg.accel_bias_jump)
         {
            imu_settling_ = false;
            log(t, fmt("IMU bias re-estimate settled (moved %.3f rad/s, %.2f m/s^2 in 2 s)", dbg, dba));
         }
         return;
      }
      if (bias_hist.size() > 1 && t - t_old > 0.5 * cfg.bias_window_s)
      {
         std::string why;
         if (dbg > cfg.gyro_bias_jump)
         {
            why = fmt("gyro bias estimate moved %.3f rad/s", dbg);
         }
         else if (dba > cfg.accel_bias_jump)
         {
            why = fmt("accel bias estimate moved %.2f m/s^2", dba);
         }
         if (!why.empty())
         {
            if (t >= imu_suspect_until_)
            {
               log(t, "IMU suspect: " + why);
            }
            imu_suspect_until_ = t + cfg.imu_suspect_s;
         }
      }
   }

   double HealthMonitor::contamination() const
   {
      const int n = cfg.bias_test_n;
      if (static_cast<int>(vo.r.size()) < n)
      {
         return 0.0;
      }
      Vec3 s = Vec3::Zero();
      for (auto it = vo.r.end() - n; it != vo.r.end(); ++it)
      {
         s += it->head<3>();
      }
      return s.norm();
   }

   void HealthMonitor::afterVoShadow(double t)
   {
      if (static_cast<int>(vo.z.size()) < cfg.bias_test_n)
      {
         return;
      }
      last_bias = vo.biasStat(cfg.bias_test_n);
      vo.z.clear();
      vo.r.clear();
      if (last_bias > cfg.vo_trans_bias)
      {
         log(t, fmt("VO probation failed (innovation mean %.1f sigma) -> excluded again", last_bias));
         vo_excluded_until_ = t + cfg.vo_exclude_s;
         return;
      }
      log(t, fmt("VO probation passed (innovation mean %.1f sigma) -> VO re-admitted", last_bias));
      vo_probation_ = false;
      vo.results.clear();
   }

   bool HealthMonitor::afterVoUpdate(double t)
   {
      last_bias = vo.biasStat(cfg.bias_test_n);
      if (!conflict_since && last_bias > cfg.vo_trans_bias)
      {
         conflict_since = t;
         log(t, fmt("VO/IMU conflict: VO translation innovation mean %.1f sigma -> suspect VO and IMU bias, "
                    "re-open bias covariance, wait for a referee fix", last_bias));
         return true;
      }
      return false;
   }

   bool HealthMonitor::refereeDue(double t) const
   {
      return conflict_since && t - *conflict_since >= cfg.conflict_referee_delay;
   }

   std::string HealthMonitor::referee(double t, double nis_imu, double nis_vo)
   {
      if (std::min(nis_imu, nis_vo) > cfg.gate_abs)
      {
         log(t, fmt("referee inconclusive (fix NIS %.0f with VO, %.0f without)", nis_imu, nis_vo));
         return "";
      }
      conflict_since.reset();
      vo.z.clear();
      if (nis_imu <= nis_vo)
      {
         log(t, fmt("referee: IMU bias shift (fix NIS %.1f with VO + re-learned bias vs %.1f without VO) -> VO kept",
                    nis_imu, nis_vo));
         imu_suspect_until_ = t + cfg.imu_suspect_s;
         imu_settling_      = true;
         return "imu_bias";
      }
      log(t, fmt("referee: VO fault (fix NIS %.1f without VO vs %.1f with VO) -> VO excluded", nis_vo, nis_imu));
      vo_excluded_until_ = t + cfg.vo_exclude_s;
      vo_probation_      = true;
      vo.results.clear();
      vo.r.clear();
      return "condemn_vo";
   }

   std::string HealthMonitor::absRejected(double t, const Mat4& A, const Eskf& f)
   {
      if (abs.consec_reject == 1)
      {
         const bool gap          = !abs.prev_msg_t || t - *abs.prev_msg_t > cfg.abs_timeout;
         const bool recent_fault = t - last_non_full_t_ < cfg.trust_hold_s;
         reacquiring_            = gap || need_reloc || recent_fault;
         rejected_fixes_.clear();
      }
      rejected_fixes_.emplace_back(t, A.topRightCorner<3, 1>(), f.p());
      if (rejected_fixes_.size() > 8)
      {
         rejected_fixes_.pop_front();
      }
      const int n = cfg.abs_reject_consec;
      if (abs.consec_reject < n)
      {
         return "";
      }
      bool moves_with_filter = true;
      for (std::size_t k = rejected_fixes_.size() - n + 1; k < rejected_fixes_.size(); ++k)
      {
         const Vec3 d_fix = std::get<1>(rejected_fixes_[k]) - std::get<1>(rejected_fixes_[k - 1]);
         const Vec3 d_flt = std::get<2>(rejected_fixes_[k]) - std::get<2>(rejected_fixes_[k - 1]);
         moves_with_filter &= (d_fix - d_flt).norm() < cfg.step_consistency;
      }
      if (!moves_with_filter)
      {
         return "";   // scattered outliers: keep rejecting, recover when they stop
      }
      if (reacquiring_)
      {
         return (s_vo == Health::Ok && s_imu == Health::Ok) ? "relocalise" : "";
      }
      if (!abs_latched)
      {
         abs_latched = true;
         log(t, "ABS latched: live source stepped to a self-consistent offset");
      }
      return "latch";
   }

   void HealthMonitor::relocalised(double t)
   {
      need_reloc        = false;
      abs.consec_reject = 0;
      rejected_fixes_.clear();
      log(t, "re-localised from absolute fix");
   }

   Mode HealthMonitor::updateMode(double t, const Eskf& f)
   {
      const auto [si, ri] = imuState(t, f);
      const auto [sv, rv] = voState(t);
      const auto [sa, ra] = absState(t);
      const auto note = [&](const char* name, Health& cur, Health s, const std::string& r)
      {
         if (s != cur)
         {
            log(t, std::string(name) + " -> " + healthName(s) + (r.empty() ? "" : " " + r));
         }
         cur = s;
      };
      note("imu", s_imu, si, ri);
      note("vo", s_vo, sv, rv);
      note("abs", s_abs, sa, ra);
      if (conflict_since && t - *conflict_since > cfg.conflict_max_s && !unisolated_)
      {
         unisolated_ = true;
         log(t, "VO/IMU conflict not isolated in time");
      }
      if (!conflict_since)
      {
         unisolated_ = false;
      }
      const double sig    = cfg.kappa * std::sqrt(std::max(
                               Eigen::SelfAdjointEigenSolver<Mat3>(f.P().topLeftCorner<3, 3>()).eigenvalues().maxCoeff(), 0.0));
      const bool   finite = f.p().allFinite() && f.P().allFinite();
      const int    aiding = (sv == Health::Ok) + (sa == Health::Ok);
      std::string  why;
      Mode         target;
      if (si == Health::Failed || !finite || unisolated_)
      {
         target = Mode::ControlledStop;
         why    = si == Health::Failed ? "imu " + ri : finite ? "conflict not isolated" : "non-finite state";
      }
      else if (aiding == 0 && sv != Health::Suspect)
      {
         target = Mode::DeadReckoning;
      }
      else if (aiding == 2 && si == Health::Ok)
      {
         target = Mode::Full;
      }
      else
      {
         target = Mode::Degraded;
      }
      if (target == Mode::DeadReckoning)
      {
         if (!dr_since_)
         {
            dr_since_ = t;
         }
         if (t - *dr_since_ > cfg.dr_max_s)
         {
            target = Mode::ControlledStop;
            why    = "dead-reckoning budget spent";
         }
      }
      else
      {
         dr_since_.reset();
      }
      if (target < Mode::ControlledStop && sig > cfg.sigma_pos_stop)
      {
         target = Mode::ControlledStop;
         why    = fmt("position bound %.2f m", sig);
      }
      if (mode == Mode::ControlledStop && need_reloc && target < Mode::ControlledStop)
      {
         target = Mode::ControlledStop;   // stay stopped until an absolute fix re-localises
         why.clear();
      }

      if (mode != Mode::Full || target != Mode::Full)
      {
         last_non_full_t_ = t;
      }
      if (target > mode)   // downgrade: immediate
      {
         if (why.empty())
         {
            using Item = std::tuple<const char*, Health, std::string>;
            for (const auto& [n, s, r] : std::initializer_list<Item>{ { "imu", si, ri }, { "vo", sv, rv }, { "abs", sa, ra } })
            {
               if (s != Health::Ok)
               {
                  why += (why.empty() ? "" : "; ") + std::string(n) + " " + r;
               }
            }
         }
         setMode(t, target, why);
         candidate_       = target;
         candidate_since_ = t;
      }
      else if (target < mode)   // upgrade: only after the hold time
      {
         if (candidate_ != target)
         {
            candidate_       = target;
            candidate_since_ = t;
         }
         if (t - candidate_since_ >= cfg.recover_hold_s)
         {
            setMode(t, target, "recovered");
         }
      }
      else
      {
         candidate_       = target;
         candidate_since_ = t;
      }
      return mode;
   }

   void HealthMonitor::setMode(double t, Mode m, const std::string& why)
   {
      if (m >= Mode::DeadReckoning)
      {
         need_reloc = true;
      }
      log(t, std::string("mode ") + modeName(mode) + " -> " + modeName(m) + " (" + why + ")");
      mode = m;
   }
}
