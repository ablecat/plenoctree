#pragma once

#include <array>
#include <vector>

#include "bg/bg_field.h"

namespace math {

inline float3 mul(const bg::Transform& T, const float3& p) {
  float3 out;
  out.x = T.M[0] * p.x + T.M[1] * p.y + T.M[2] * p.z + T.t[0];
  out.y = T.M[3] * p.x + T.M[4] * p.y + T.M[5] * p.z + T.t[1];
  out.z = T.M[6] * p.x + T.M[7] * p.y + T.M[8] * p.z + T.t[2];
  return out;
}

inline float3 mul_point(const bg::Transform& T, const float3& p) {
  return mul(T, p);
}

inline std::vector<float3> transform_corners(const bg::Transform& T,
                                             const bg::AABB& box) {
  std::vector<float3> corners;
  corners.reserve(8);
  for (int mask = 0; mask < 8; ++mask) {
    float3 p{
        mask & 1 ? box.mx.x : box.mn.x,
        mask & 2 ? box.mx.y : box.mn.y,
        mask & 4 ? box.mx.z : box.mn.z,
    };
    corners.push_back(mul(T, p));
  }
  return corners;
}

}  // namespace math

