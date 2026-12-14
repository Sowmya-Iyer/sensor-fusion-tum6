#pragma once
/// Fail-operational supervision of the fused pose: input checks, sensor health, fault isolation, mode ladder.
/// Port of python_implementation/fail_operational.py (see that file for the full design notes).
///
///   FULL ............ IMU + VO + absolute fixes all healthy
///   DEGRADED ........ one aiding source lost, or a fault suspected but not yet isolated
///   DEAD_RECKONING .. no aiding source left; IMU only, for at most dr_max_s
///   CONTROLLED_STOP . IMU failed, dead-reckoning budget spent, position bound too large, or a fault that
///                     cannot be isolated. Left only after an absolute fix has re-localised the filter.
///
/// Downgrades are immediate; upgrades need recover_hold_s of continuous justification.

#include "sf/eskf.hpp"

#include <deque>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace sf
{
   enum class Mode
   {
      Full           = 0,
      Degraded       = 1,
      DeadReckoning  = 2,
      ControlledStop = 3
   };
   enum class Health
   {
      Ok      = 0,
      Suspect = 1,
      Failed  = 2
   };
   const char* modeName(Mode m);

   struct FailOpConfig
   {
      // input gate
      double imu_timeout  = 0.05;   ///< s without an accepted IMU sample (10 samples at 200 Hz)
      double vo_timeout   = 0.30;   ///< s without a VO message (6 frames at 20 Hz)
      double abs_timeout  = 5.0;    ///< s without an accepted absolute fix (nominal period 2 s)
      double future_tol   = 0.02;   ///< s a stamp may lead the receive clock
      double imu_max_age  = 0.05;   ///< s a stamp may lag the receive clock
      double vo_max_age   = 0.10;
      double abs_max_age  = 0.50;
      int    imu_frozen_n = 5;      ///< identical consecutive raw 6-axis samples
      int    vo_frozen_n  = 2;
      int    abs_frozen_n = 2;
      // innovation gate
      double gate_vo           = 22.46;   ///< chi2(6) 99.9 %
      double gate_abs          = 22.46;
      double huber_k           = 3.0;
      int    vo_reject_window  = 10;
      double vo_reject_frac    = 0.5;
      int    abs_reject_consec = 2;
      double step_consistency  = 0.30;   ///< m
      double trust_hold_s      = 10.0;
      // VO / IMU bias test
      int    bias_test_n            = 40;    ///< VO updates (2 s)
      double vo_trans_bias          = 9.0;   ///< fault-free max 7.6
      double conflict_referee_delay = 1.0;
      double conflict_max_s         = 5.0;
      double vo_exclude_s           = 5.0;
      double reopen_sigma_bg        = 0.05;  ///< rad/s
      double reopen_sigma_ba        = 0.5;   ///< m/s^2
      double rollback_s             = 2.5;
      // IMU
      double warmup_s        = 5.0;
      double bias_window_s   = 2.0;
      double gyro_bias_jump  = 0.06;   ///< rad/s in bias_window_s (fault-free max 0.021)
      double accel_bias_jump = 0.45;   ///< m/s^2 (fault-free max 0.22)
      double gyro_bias_max   = 0.20;   ///< rad/s, sensor spec
      double accel_bias_max  = 1.00;   ///< m/s^2
      double imu_suspect_s   = 3.0;
      double settle_frac     = 0.75;
      // mode ladder
      double recover_hold_s = 1.0;
      double dr_max_s       = 2.0;
      double sigma_pos_stop = 0.5;   ///< m, kappa * 1-sigma position bound that forces a stop
      double kappa          = 1.2;   ///< covariance over-bounding factor (fault-free p99.9 err/sigma = 3.31)
   };

   /// Health bookkeeping for one sensor stream.
   class Channel
   {
   public:
      struct Result
      {
         double t;
         bool   accepted;
      };

      Channel(std::string name, double timeout) : name_(std::move(name)), timeout_(timeout) {}

      /// nullptr if the message passes, else the reason it was dropped.
      const char* inputGate(double stamp, double t_rx, double max_age, double future_tol,
                            const Eigen::VectorXd* value = nullptr, int frozen_n = 0);
      void        record(double t, bool accepted, const Vec6* r = nullptr, const Mat6* S = nullptr);
      void        shadow(const Vec6& r, const Mat6& S);
      void        acceptWithoutUpdate(double t);
      double      biasStat(int n) const;   ///< sqrt(n) * |mean| of the last n whitened translation innovations
      double      rejectFraction(int n) const;
      bool        timedOut(double t) const { return !last_good_t || t - *last_good_t > timeout_; }

      std::optional<double> last_stamp, last_msg_t, prev_msg_t, last_good_t;
      bool                  frozen        = false;
      int                   frozen_count  = 0;
      int                   consec_reject = 0;
      std::deque<Result>    results;   ///< max 64
      std::deque<Vec6>      z, r;      ///< whitened / raw innovations, max 200
      Eigen::VectorXd       prev_value;
      int nonmonotonic = 0, future = 0, stale = 0, frozen_msgs = 0, gated = 0, accepted = 0;

   private:
      std::string name_;
      double      timeout_;
   };

   class HealthMonitor
   {
   public:
      HealthMonitor(const FailOpConfig& cfg, double t0, bool use_abs = true);

      bool        imuOk(double t) const { return !imu.frozen && !imu.timedOut(t); }
      /// 0 = excluded, 1 = fuse, 2 = shadow (probation: innovations tested, not fused)
      int         voUsable(double t) const;
      void        checkBiasJump(double t, const Eskf& f);
      double      contamination() const;
      bool        afterVoUpdate(double t);           ///< true when a VO/IMU conflict opens
      void        afterVoShadow(double t);
      bool        refereeDue(double t) const;
      std::string referee(double t, double nis_imu_hyp, double nis_vo_hyp);   ///< "imu_bias", "condemn_vo", ""
      std::string absRejected(double t, const Mat4& A, const Eskf& f);         ///< "relocalise", "latch", ""
      void        relocalised(double t);
      Mode        updateMode(double t, const Eskf& f);
      void        log(double t, const std::string& s) { reasons.emplace_back(t, s); }

      FailOpConfig                                 cfg;
      Channel                                      imu, vo, abs;
      Mode                                         mode = Mode::Full;
      Health                                       s_imu = Health::Ok, s_vo = Health::Ok, s_abs = Health::Ok;
      bool                                         need_reloc   = false;
      bool                                         abs_latched  = false;
      std::optional<double>                        conflict_since;
      std::deque<std::tuple<double, Vec3, Vec3>>   bias_hist;   ///< (t, bg, ba)
      std::vector<std::pair<double, std::string>>  reasons;
      double                                       last_bias = 0.0;

   private:
      std::pair<Health, std::string> imuState(double t, const Eskf& f) const;
      std::pair<Health, std::string> voState(double t) const;
      std::pair<Health, std::string> absState(double t) const;
      void                           setMode(double t, Mode m, const std::string& why);

      double                                    t0_;
      bool                                      use_abs_;
      Mode                                      candidate_ = Mode::Full;
      double                                    candidate_since_;
      std::optional<double>                     dr_since_;
      double                                    imu_suspect_until_;
      std::deque<std::tuple<double, Vec3, Vec3>> rejected_fixes_;   ///< (t, fix position, filter position)
      bool                                      reacquiring_   = false;
      double                                    vo_excluded_until_;
      bool                                      vo_probation_  = false;
      bool                                      unisolated_    = false;
      double                                    last_non_full_t_;
      bool                                      imu_settling_  = false;
   };
}
