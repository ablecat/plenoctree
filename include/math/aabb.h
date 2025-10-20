#pragma once

#include <cmath>
#include <algorithm>
#include <limits>

#include "bg/bg_field.h"

namespace math {

inline bool nearly_zero(float v, float eps = 1e-8f) {
  return std::abs(v) < eps;
}

inline bool intersect_aabb(const bg::Ray& ray, const bg::AABB& box, float& t0,
                           float& t1) {
  t0 = 0.0f;
  t1 = std::numeric_limits<float>::max();
  for (int axis = 0; axis < 3; ++axis) {
    const float origin = axis == 0 ? ray.o.x : (axis == 1 ? ray.o.y : ray.o.z);
    const float dir = axis == 0 ? ray.d.x : (axis == 1 ? ray.d.y : ray.d.z);
    const float inv_dir = 1.0f / dir;
    float t_near = ((axis == 0 ? box.mn.x : (axis == 1 ? box.mn.y : box.mn.z)) -
                    origin) *
                   inv_dir;
    float t_far = ((axis == 0 ? box.mx.x : (axis == 1 ? box.mx.y : box.mx.z)) -
                   origin) *
                  inv_dir;
    if (t_near > t_far) std::swap(t_near, t_far);
    t0 = t_near > t0 ? t_near : t0;
    t1 = t_far < t1 ? t_far : t1;
    if (t0 > t1) return false;
  }
  return true;
}

}  // namespace math

