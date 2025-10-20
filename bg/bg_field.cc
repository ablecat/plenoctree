#include "bg/bg_field.h"

#include <algorithm>
#include <limits>

namespace bg {

bool AABB::hit(const Ray& ray, float& t0, float& t1) const {
  t0 = 0.0f;
  t1 = std::numeric_limits<float>::max();
  for (int axis = 0; axis < 3; ++axis) {
    float o = axis == 0 ? ray.o.x : (axis == 1 ? ray.o.y : ray.o.z);
    float d = axis == 0 ? ray.d.x : (axis == 1 ? ray.d.y : ray.d.z);
    float inv = 1.0f / d;
    float mn_v = axis == 0 ? mn.x : (axis == 1 ? mn.y : mn.z);
    float mx_v = axis == 0 ? mx.x : (axis == 1 ? mx.y : mx.z);
    float t_near = (mn_v - o) * inv;
    float t_far = (mx_v - o) * inv;
    if (t_near > t_far) std::swap(t_near, t_far);
    t0 = std::max(t0, t_near);
    t1 = std::min(t1, t_far);
    if (t0 > t1) return false;
  }
  return t1 >= 0.0f;
}

}  // namespace bg

