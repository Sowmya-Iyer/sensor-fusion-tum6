#include "sf/tumvi.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace sf
{
   namespace
   {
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
            std::vector<double> r;
            std::stringstream   ss(line);
            std::string         cell;
            while (std::getline(ss, cell, ','))
            {
               r.push_back(std::stod(cell));
            }
            rows.push_back(std::move(r));
         }
         return rows;
      }

      Mat4 pose12(const std::vector<double>& r, size_t off)
      {
         Mat4 T = Mat4::Identity();
         for (int i = 0; i < 3; ++i)
         {
            for (int j = 0; j < 4; ++j)
            {
               T(i, j) = r[off + 4 * i + j];
            }
         }
         return T;
      }
   }

   TumVi::TumVi(const std::string& root)
   {
      for (const auto& r : readCsv(root + "/mav0/imu0/data.csv"))
      {
         imu.push_back({ r[0] * 1e-9, Vec3(r[1], r[2], r[3]), Vec3(r[4], r[5], r[6]) });
      }
      for (const auto& r : readCsv(root + "/mav0/mocap0/data.csv"))
      {
         gt.push_back({ r[0] * 1e-9, Vec3(r[1], r[2], r[3]), r[4], r[5], r[6], r[7] });
      }
   }

   std::optional<Mat4> TumVi::gtPoseAt(double t) const
   {
      const auto it = std::lower_bound(gt.begin(), gt.end(), t, [](const GtSample& g, double x) { return g.t < x; });
      const long i  = static_cast<long>(it - gt.begin());
      long       best = -1;
      for (long j : { i - 1, i })
      {
         if (j >= 0 && j < static_cast<long>(gt.size()) && std::abs(gt[j].t - t) < 0.01)
         {
            if (best < 0 || std::abs(gt[j].t - t) < std::abs(gt[best].t - t))
            {
               best = j;
            }
         }
      }
      if (best < 0)
      {
         return std::nullopt;
      }
      const auto& g = gt[best];
      return makePose(quatToR(g.qw, g.qx, g.qy, g.qz), g.p);
   }

   std::vector<VoRow> loadVo(const std::string& path)
   {
      std::vector<VoRow> out;
      for (const auto& r : readCsv(path))
      {
         out.push_back({ r[0] * 1e-9, r[1] != 0.0, static_cast<long>(r[2]), r[3] != 0.0, pose12(r, 4) });
      }
      return out;
   }

   std::vector<FixRow> loadFixes(const std::string& path)
   {
      std::vector<FixRow> out;
      for (const auto& r : readCsv(path))
      {
         out.push_back({ static_cast<long>(r[0]), r[1] * 1e-9, pose12(r, 2) });
      }
      return out;
   }
}
