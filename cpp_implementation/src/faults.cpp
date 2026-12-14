#include "sf/faults.hpp"

#include <stdexcept>

namespace sf
{
   namespace
   {
      void injectImu(ImuStream& s, const Fault& f, double a, double b)
      {
         const auto in = [&](std::size_t k) { return s.t_rx[k] >= a && s.t_rx[k] < b; };
         if (f.kind == "dropout")
         {
            ImuStream o;
            for (std::size_t k = 0; k < s.t_rx.size(); ++k)
            {
               if (!in(k))
               {
                  o.t_rx.push_back(s.t_rx[k]);
                  o.stamp.push_back(s.stamp[k]);
                  o.acc.push_back(s.acc[k]);
                  o.gyr.push_back(s.gyr[k]);
               }
            }
            s = std::move(o);
            return;
         }
         std::vector<std::size_t> idx;
         for (std::size_t k = 0; k < s.t_rx.size(); ++k)
         {
            if (in(k))
            {
               idx.push_back(k);
            }
         }
         if (f.kind == "frozen")
         {
            if (!idx.empty() && idx[0] > 0)
            {
               const Vec3 a0 = s.acc[idx[0] - 1], g0 = s.gyr[idx[0] - 1];
               for (auto k : idx)
               {
                  s.acc[k] = a0;
                  s.gyr[k] = g0;
               }
            }
         }
         else if (f.kind == "bias")
         {
            for (auto k : idx)
            {
               s.acc[k] += f.vec;
               s.gyr[k] += f.vec2;
            }
         }
         else if (f.kind == "stamp_backward")
         {
            for (std::size_t j = 0; j < idx.size(); j += f.every)
            {
               s.stamp[idx[j]] -= f.value;
            }
         }
         else if (f.kind == "stamp_jump")
         {
            for (auto k : idx)
            {
               s.stamp[k] += f.value;
            }
         }
         else
         {
            throw std::runtime_error("imu fault " + f.kind);
         }
      }

      void injectVo(std::vector<VoMsg>& vo, const Fault& f, double a, double b)
      {
         std::vector<VoMsg>  out;
         std::optional<Mat4> last_D;
         for (VoMsg m : vo)
         {
            if (!(m.t_rx >= a && m.t_rx < b))
            {
               last_D = m.D;
               out.push_back(m);
               continue;
            }
            if (f.kind == "dropout")
            {
               continue;
            }
            if (f.kind == "frozen")
            {
               if (last_D)
               {
                  m.D = *last_D;
               }
            }
            else if (f.kind == "scale")
            {
               m.D.topRightCorner<3, 1>() *= f.value;
            }
            else if (f.kind == "stamp_delay")
            {
               m.stamp -= f.value;
               if (m.src_stamp)
               {
                  *m.src_stamp -= f.value;
               }
            }
            else
            {
               throw std::runtime_error("vo fault " + f.kind);
            }
            out.push_back(m);
         }
         vo = std::move(out);
      }

      void injectAbs(std::vector<AbsMsg>& abs, const Fault& f, double a, double b)
      {
         std::vector<AbsMsg> out;
         std::optional<Mat4> last_A;
         int                 k = 0;
         for (AbsMsg m : abs)
         {
            if (!(m.t_rx >= a && m.t_rx < b))
            {
               last_A = m.A;
               out.push_back(m);
               continue;
            }
            if (f.kind == "dropout")
            {
               continue;
            }
            if (f.kind == "frozen")
            {
               if (last_A)
               {
                  m.A = *last_A;
               }
            }
            else if (f.kind == "outlier")
            {
               m.A(0, 3) += f.value * (k % 2 == 0 ? 1.0 : -1.0);
               ++k;
            }
            else if (f.kind == "stale")
            {
               m.stamp -= f.value;
            }
            else if (f.kind == "offset")
            {
               m.A.topRightCorner<3, 1>() += f.vec;
            }
            else
            {
               throw std::runtime_error("abs fault " + f.kind);
            }
            out.push_back(m);
         }
         abs = std::move(out);
      }
   }

   void inject(ImuStream& imu, std::vector<VoMsg>& vo, std::vector<AbsMsg>& abs, const std::vector<Fault>& faults,
               double t_start)
   {
      for (const Fault& f : faults)
      {
         const double a = t_start + f.t0, b = t_start + f.t1;
         if (f.sensor == "imu")
         {
            injectImu(imu, f, a, b);
         }
         else if (f.sensor == "vo")
         {
            injectVo(vo, f, a, b);
         }
         else if (f.sensor == "abs")
         {
            injectAbs(abs, f, a, b);
         }
         else
         {
            throw std::runtime_error("sensor " + f.sensor);
         }
      }
   }

   std::vector<Scenario> scenarios()
   {
      constexpr double T0  = 40.0;   // every fault starts 40 s into the run, after the filter has converged
      const double     inf = std::numeric_limits<double>::infinity();
      const auto       F   = [](const char* s, const char* k, double t0, double t1, double v = 0.0)
      {
         Fault f;
         f.sensor = s;
         f.kind   = k;
         f.t0     = t0;
         f.t1     = t1;
         f.value  = v;
         return f;
      };
      const std::vector<std::string> D{ "DEGRADED" }, DR{ "DEAD_RECKONING" }, CS{ "CONTROLLED_STOP" };

      Fault gyro = F("imu", "bias", T0, inf);
      gyro.vec2  = Vec3(0, 0, 0.05);
      Fault acc  = F("imu", "bias", T0, inf);
      acc.vec    = Vec3(0.5, 0, 0);
      Fault back = F("imu", "stamp_backward", T0, T0 + 10, 0.008);
      back.every = 10;
      Fault off  = F("abs", "offset", T0, inf);
      off.vec    = Vec3(1.0, 0, 0);

      return {
         { "nominal (no fault)", {}, { "FULL", "DEGRADED" }, false },
         { "VO dropout 5 s", { F("vo", "dropout", T0, T0 + 5) }, D, true },
         { "VO frozen output 5 s", { F("vo", "frozen", T0, T0 + 5) }, D, true },
         { "VO scale error x1.5, 10 s", { F("vo", "scale", T0, T0 + 10, 1.5) }, D, true },
         { "VO stamps 0.2 s late, 5 s", { F("vo", "stamp_delay", T0, T0 + 5, 0.2) }, D, true },
         { "ABS dropout 20 s", { F("abs", "dropout", T0, T0 + 20) }, D, true },
         { "ABS outliers +-2 m, 20 s", { F("abs", "outlier", T0, T0 + 20, 2.0) }, D, true },
         { "ABS frozen 20 s", { F("abs", "frozen", T0, T0 + 20) }, D, true },
         { "ABS stamps 3 s stale, 20 s", { F("abs", "stale", T0, T0 + 20, 3.0) }, D, true },
         { "ABS step to 1 m offset (persistent)", { off }, { "DEGRADED", "CONTROLLED_STOP" }, false },
         { "VO + ABS dropout 5 s", { F("vo", "dropout", T0, T0 + 5), F("abs", "dropout", T0, T0 + 5) }, DR, true },
         { "VO + ABS dropout 15 s", { F("vo", "dropout", T0, T0 + 15), F("abs", "dropout", T0, T0 + 15) }, CS, true },
         { "IMU dropout 0.5 s", { F("imu", "dropout", T0, T0 + 0.5) }, CS, true },
         { "IMU frozen output 2 s", { F("imu", "frozen", T0, T0 + 2) }, CS, true },
         { "IMU gyro bias step 0.05 rad/s (persistent)", { gyro }, D, true },
         { "IMU accel bias step 0.5 m/s^2 (persistent)", { acc }, D, true },
         { "IMU stamps: every 10th 8 ms backwards, 10 s", { back }, { "FULL" }, true },
         { "IMU clock jump +0.5 s for 1 s", { F("imu", "stamp_jump", T0, T0 + 1, 0.5) }, CS, true },
      };
   }
}
