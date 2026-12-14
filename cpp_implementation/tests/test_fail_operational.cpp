/// Unit tests for the fail-operational layer that need no dataset: input gate, mode ladder (downgrade immediately,
/// upgrade after the hold time, stay stopped until re-localised) and fault injection.

#include "sf/fail_operational.hpp"
#include "sf/faults.hpp"

#include <cmath>
#include <cstdio>
#include <string>

using namespace sf;

namespace
{
   int failures = 0;

   void check(bool ok, const std::string& what)
   {
      std::printf("%s  %s\n", ok ? "pass" : "FAIL", what.c_str());
      failures += ok ? 0 : 1;
   }

   void testInputGate()
   {
      Channel c("x", 0.1);
      check(c.inputGate(1.00, 1.00, 0.05, 0.02) == nullptr, "fresh message passes");
      check(std::string(c.inputGate(0.99, 1.01, 0.05, 0.02)) == "nonmonotonic", "older stamp rejected");
      check(std::string(c.inputGate(1.10, 1.02, 0.05, 0.02)) == "future", "stamp from the future rejected");
      check(std::string(c.inputGate(1.01, 1.20, 0.05, 0.02)) == "stale", "stale stamp rejected");
      Eigen::VectorXd v = Eigen::VectorXd::Ones(6);
      Channel         f("y", 0.1);
      int             frozen_at = -1;
      for (int k = 0; k < 8 && frozen_at < 0; ++k)
      {
         if (f.inputGate(0.005 * k, 0.005 * k, 0.05, 0.02, &v, 5))
         {
            frozen_at = k;
         }
      }
      check(frozen_at == 4 && f.frozen, "5 identical samples -> frozen");
      v(0) = 2.0;
      check(f.inputGate(0.1, 0.1, 0.05, 0.02, &v, 5) == nullptr && !f.frozen, "changing value clears frozen");
   }

   void testModeLadder()
   {
      FailOpConfig cfg;
      Eskf         f(Vec3::Zero(), Mat3::Identity(), Vec3::Zero(), Vec3::Zero(), Vec3::Zero(), ImuNoise{},
                     { 1e-4, 1e-4, 1e-4, 1e-4, 1e-6 });
      HealthMonitor m(cfg, 0.0);
      const auto feed = [&](double t0, double t1, bool imu, bool vo, bool abs)
      {
         for (double t = t0; t < t1 - 1e-9; t += 0.005)
         {
            if (imu)
            {
               m.imu.inputGate(t, t, 0.05, 0.02);
               m.imu.acceptWithoutUpdate(t);
            }
            const bool frame = std::abs(std::fmod(t + 1e-9, 0.05)) < 0.005 - 1e-9;
            if (vo && frame)
            {
               m.vo.inputGate(t, t, 0.1, 0.02);
               m.vo.record(t, true);
            }
            if (abs && std::abs(std::fmod(t + 1e-9, 2.0)) < 0.005 - 1e-9)
            {
               m.abs.inputGate(t, t, 0.5, 0.02);
               m.abs.record(t, true);
            }
            if (frame)
            {
               m.updateMode(t, f);
            }
         }
      };
      feed(0.0, 3.0, true, true, true);
      check(m.mode == Mode::Full, "all healthy -> FULL");
      feed(3.0, 3.5, true, false, true);
      check(m.mode == Mode::Degraded, "VO silent 0.5 s -> DEGRADED");
      feed(3.5, 4.2, true, true, true);
      check(m.mode == Mode::Degraded, "VO back 0.7 s -> still DEGRADED (hold time)");
      feed(4.2, 5.0, true, true, true);
      check(m.mode == Mode::Full, "VO back > 1 s -> FULL");
      feed(5.0, 5.2, false, true, true);
      check(m.mode == Mode::ControlledStop && m.need_reloc, "IMU silent -> CONTROLLED_STOP, re-localisation needed");
      feed(5.2, 7.0, true, true, true);
      check(m.mode == Mode::ControlledStop, "IMU back but not re-localised -> still CONTROLLED_STOP");
      m.relocalised(7.0);
      feed(7.0, 8.5, true, true, true);
      check(m.mode == Mode::Full, "re-localised and healthy for the hold time -> FULL");
      feed(8.5, 16.0, true, false, false);   // ABS times out 5 s after its last fix (8.0 s)
      bool dr = false;
      for (const auto& [t, r] : m.reasons)
      {
         dr |= r.find("-> DEAD_RECKONING") != std::string::npos;
      }
      check(dr && m.mode == Mode::ControlledStop, "VO + ABS lost -> DEAD_RECKONING, then CONTROLLED_STOP after 2 s");
   }

   void testInjection()
   {
      ImuStream imu;
      for (int k = 0; k < 400; ++k)
      {
         imu.t_rx.push_back(0.005 * k);
         imu.stamp.push_back(0.005 * k);
         imu.acc.emplace_back(k, 0, 0);
         imu.gyr.emplace_back(0, k, 0);
      }
      std::vector<VoMsg>  vo;
      std::vector<AbsMsg> abs;
      Fault frozen{ "imu", "frozen", 0.5, 1.0 };
      Fault back{ "imu", "stamp_backward", 1.0, 1.5, 0.008 };
      ImuStream a = imu;
      inject(a, vo, abs, { frozen, back }, 0.0);
      check(a.acc[100] == imu.acc[99] && a.acc[199] == imu.acc[99] && a.acc[200] == imu.acc[200],
            "frozen IMU repeats the last good sample inside the window only");
      check(a.stamp[200] < a.stamp[199] && a.stamp[201] == imu.stamp[201] && a.stamp[210] < a.stamp[209],
            "stamp_backward moves every 10th stamp before its predecessor");
      ImuStream b = imu;
      inject(b, vo, abs, { Fault{ "imu", "dropout", 0.5, 1.0 } }, 0.0);
      check(b.t_rx.size() == 300, "dropout removes the samples inside the window");
   }
}

int main()
{
   testInputGate();
   testModeLadder();
   testInjection();
   std::printf("%d failure(s)\n", failures);
   return failures == 0 ? 0 : 1;
}
