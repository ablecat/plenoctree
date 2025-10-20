#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "bg/bg_field.h"

namespace bg {
namespace io {

struct OctreeNode {
  uint8_t child_mask = 0;
  int32_t first_child = -1;
  uint8_t level = 0;
  float center[3] = {0, 0, 0};
  float half_size = 0.0f;
};

struct OctreeLeaf {
  int32_t leaf_id = -1;
  uint8_t level = 0;
  int32_t sigma_index = -1;
  int32_t sh_index = -1;
};

struct OctreeMeta {
  bg::AABB aabb;
  bg::Transform world_to_field;
  bg::Transform field_to_world;
  int sh_deg = 9;
  int num_levels = 0;
};

struct OctreeAsset {
  OctreeMeta meta;
  std::vector<OctreeNode> nodes;
  std::vector<OctreeLeaf> leaves;
  std::vector<float> sigma;
  std::vector<float> sh;  // packed RGB sequential
};

OctreeAsset LoadOctreeAsset(const std::string& asset_dir);
void SaveOctreeAsset(const OctreeAsset& asset, const std::string& asset_dir);

}  // namespace io
}  // namespace bg

