#pragma once
/// TUM-VI (EuRoC layout) readers plus the VO / fix CSVs exported by python_implementation/export_vo_csv.py.

#include "sf/geometry.hpp"

#include <optional>
#include <string>
#include <vector>

namespace sf
{
   struct ImuSample
   {
      double t;      ///< seconds
      Vec3   gyro;   ///< rad/s
      Vec3   accel;  ///< m/s^2
   };

   struct GtSample
   {
      double t;
      Vec3   p;
      double qw, qx, qy, qz;
   };

   struct VoRow
   {
      double t;
      bool   ok;
      long   src;     ///< row index D is relative to, -1 if none
      bool   reset;   ///< VO re-seeded at this row
      Mat4   D;       ///< body-frame displacement src -> this row
   };

   struct FixRow
   {
      long   frame;   ///< row index the fix was captured at
      double t;
      Mat4   A;       ///< absolute world pose of the body
   };

   class TumVi
   {
   public:
      /// root = .../dataset-room1_512_16 (contains mav0/)
      explicit TumVi(const std::string& root);

      /// Nearest mocap pose (T_world_imu) within 10 ms.
      std::optional<Mat4> gtPoseAt(double t) const;

      std::vector<ImuSample> imu;
      std::vector<GtSample>  gt;
   };

   std::vector<VoRow>  loadVo(const std::string& path);
   std::vector<FixRow> loadFixes(const std::string& path);
}
