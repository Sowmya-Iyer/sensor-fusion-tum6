#pragma once
/// Deterministic fault injection into recorded sensor streams. Port of python_implementation/faults.py: no
/// random numbers, so both implementations inject bit-identical faults.
///
///   imu : dropout | frozen | bias (acc, gyr) | stamp_backward (every, delta) | stamp_jump (offset)
///   vo  : dropout | frozen | scale (s) | stamp_delay (delta)
///   abs : dropout | frozen | outlier (offset, alternating sign on x) | stale (delta) | offset (xyz)

#include "sf/geometry.hpp"

#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace sf
{
   struct ImuStream
   {
      std::vector<double> t_rx, stamp;   ///< receive time, header stamp
      std::vector<Vec3>   acc, gyr;
   };
   struct VoMsg
   {
      double                t_rx, stamp;
      std::optional<double> src_stamp;   ///< stamp of the frame D is relative to
      Mat4                  D;
   };
   struct AbsMsg
   {
      double t_rx, stamp;
      Mat4   A;
   };

   struct Fault
   {
      std::string sensor, kind;
      double      t0, t1 = std::numeric_limits<double>::infinity();
      double      value  = 0.0;          ///< s, delta, offset (kind dependent)
      int         every  = 10;
      Vec3        vec    = Vec3::Zero(); ///< acc / gyr bias or xyz offset
      Vec3        vec2   = Vec3::Zero(); ///< gyr bias when vec is the accel bias
   };

   struct Scenario
   {
      std::string              name;
      std::vector<Fault>       faults;
      std::vector<std::string> expected_worst;
      bool                     must_recover;
   };

   void                  inject(ImuStream& imu, std::vector<VoMsg>& vo, std::vector<AbsMsg>& abs,
                                const std::vector<Fault>& faults, double t_start);
   std::vector<Scenario> scenarios();   ///< identical to faults.SCENARIOS
}
