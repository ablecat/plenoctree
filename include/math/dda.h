#pragma once

#include <algorithm>
#include <cmath>

#include "bg/bg_field.h"

namespace math {

struct DDAStep {
  float t_exit;
  int axis;
};

inline DDAStep advance_dda(const bg::Ray& ray, const bg::AABB& cell,
                           float t_current) {
  float tx = (ray.d.x > 0 ? (cell.mx.x - ray.o.x) : (cell.mn.x - ray.o.x)) /
             ray.d.x;
  float ty = (ray.d.y > 0 ? (cell.mx.y - ray.o.y) : (cell.mn.y - ray.o.y)) /
             ray.d.y;
  float tz = (ray.d.z > 0 ? (cell.mx.z - ray.o.z) : (cell.mn.z - ray.o.z)) /
             ray.d.z;
  DDAStep out;
  out.t_exit = std::min({tx, ty, tz});
  if (out.t_exit == tx) {
    out.axis = 0;
  } else if (out.t_exit == ty) {
    out.axis = 1;
  } else {
    out.axis = 2;
  }
  if (!std::isfinite(out.t_exit)) {
    out.t_exit = t_current + 1e3f;
    out.axis = 0;
  }
  return out;
}

}  // namespace math

