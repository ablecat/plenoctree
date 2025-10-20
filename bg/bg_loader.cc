#include "bg/bg_loader.h"

namespace bg {

io::OctreeAsset LoadPlenOctreeAsset(const std::string& asset_dir) {
  return io::LoadOctreeAsset(asset_dir);
}

void SavePlenOctreeAsset(const io::OctreeAsset& asset,
                         const std::string& asset_dir) {
  io::SaveOctreeAsset(asset, asset_dir);
}

}  // namespace bg

