#pragma once

#include <string>

#include "bg/io/octree_io.h"

namespace bg {

io::OctreeAsset LoadPlenOctreeAsset(const std::string& asset_dir);
void SavePlenOctreeAsset(const io::OctreeAsset& asset,
                         const std::string& asset_dir);

}  // namespace bg

