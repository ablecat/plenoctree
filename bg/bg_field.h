#pragma once

#include <memory>
#include <string>

struct float3 {
  float x;
  float y;
  float z;
};

struct Ray {
  float3 o;
  float3 d;
};

namespace bg {

struct AABB {
  float3 mn;
  float3 mx;
  bool hit(const Ray& ray, float& t0, float& t1) const;
};

struct SampleOpt {
  float t_near_bias = 1e-3f;
  float t_far_max = 1e4f;
  int max_steps = 16;
  float tau_min = 1e-3f;
  int lod = -1;
  bool linear_rgb = true;
};

struct Transform {
  float M[9];
  float t[3];
};

class IBgField {
public:
  virtual ~IBgField() = default;
  virtual AABB aabb_world() const = 0;
  virtual bool is_ready() const = 0;
  virtual void sample_rgb(const Ray& ray_world,
                          const SampleOpt& opt,
                          float out_rgb[3]) const = 0;
};

std::unique_ptr<IBgField> MakePlenOctreeField(const std::string& asset_dir,
                                              const Transform& world_to_field);

}  // namespace bg

