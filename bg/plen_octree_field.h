#pragma once

#include <memory>
#include <vector>

#include "bg/bg_field.h"
#include "bg/io/octree_io.h"

namespace bg {

class PlenOctreeField : public IBgField {
public:
  PlenOctreeField(io::OctreeAsset asset, const Transform& world_to_field);

  AABB aabb_world() const override;
  bool is_ready() const override;
  void sample_rgb(const Ray& ray_world, const SampleOpt& opt,
                  float out_rgb[3]) const override;

private:
  io::OctreeAsset asset_;
  Transform world_to_field_;
  Transform field_to_world_;
  AABB aabb_world_;
  std::vector<int> leaf_lookup_;

  void BuildLeafLookup();
};

std::unique_ptr<IBgField> MakePlenOctreeField(const std::string& asset_dir,
                                              const Transform& world_to_field);

}  // namespace bg

