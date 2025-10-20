#include "bg/io/octree_io.h"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace bg {
namespace io {
namespace {

bg::Transform IdentityTransform() {
  bg::Transform T{};
  T.M[0] = T.M[4] = T.M[8] = 1.0f;
  T.M[1] = T.M[2] = T.M[3] = T.M[5] = T.M[6] = T.M[7] = 0.0f;
  T.t[0] = T.t[1] = T.t[2] = 0.0f;
  return T;
}

std::string ReadTextFile(const std::filesystem::path& path) {
  std::ifstream ifs(path);
  if (!ifs) {
    throw std::runtime_error("Failed to open file: " + path.string());
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

void WriteBinary(const std::filesystem::path& path, const void* data,
                 size_t bytes) {
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) {
    throw std::runtime_error("Failed to open file for writing: " +
                             path.string());
  }
  ofs.write(reinterpret_cast<const char*>(data), bytes);
}

std::string ExtractArray(const std::string& text, const std::string& key) {
  const std::string pattern = "\"" + key + "\"";
  auto pos = text.find(pattern);
  if (pos == std::string::npos) {
    throw std::runtime_error("Missing key in meta.json: " + key);
  }
  auto bracket = text.find('[', pos);
  auto end = text.find(']', bracket);
  if (bracket == std::string::npos || end == std::string::npos) {
    throw std::runtime_error("Malformed array for key: " + key);
  }
  return text.substr(bracket + 1, end - bracket - 1);
}

float ParseFloat(const std::string& token) {
  return std::stof(token);
}

void ParseFloatArray(const std::string& array_text, std::vector<float>& out) {
  std::stringstream ss(array_text);
  std::string token;
  while (std::getline(ss, token, ',')) {
    if (token.empty()) continue;
    out.push_back(ParseFloat(token));
  }
}

bg::Transform ParseTransform(const std::string& text, const std::string& key) {
  bg::Transform T{};
  std::string m_arr = ExtractArray(text, key + ".M");
  std::vector<float> values;
  ParseFloatArray(m_arr, values);
  if (values.size() != 9) {
    throw std::runtime_error("Transform matrix must have 9 values");
  }
  for (int i = 0; i < 9; ++i) T.M[i] = values[i];
  values.clear();
  std::string t_arr = ExtractArray(text, key + ".t");
  ParseFloatArray(t_arr, values);
  if (values.size() != 3) {
    throw std::runtime_error("Transform translation must have 3 values");
  }
  for (int i = 0; i < 3; ++i) T.t[i] = values[i];
  return T;
}

bg::AABB ParseAabb(const std::string& text) {
  std::string mn_arr = ExtractArray(text, "aabb.min");
  std::vector<float> vals;
  ParseFloatArray(mn_arr, vals);
  if (vals.size() != 3) {
    throw std::runtime_error("aabb.min must have 3 values");
  }
  bg::AABB out;
  out.mn = {vals[0], vals[1], vals[2]};
  vals.clear();
  std::string mx_arr = ExtractArray(text, "aabb.max");
  ParseFloatArray(mx_arr, vals);
  if (vals.size() != 3) {
    throw std::runtime_error("aabb.max must have 3 values");
  }
  out.mx = {vals[0], vals[1], vals[2]};
  return out;
}

int ParseInt(const std::string& text, const std::string& key, int fallback) {
  const std::string pattern = "\"" + key + "\"";
  auto pos = text.find(pattern);
  if (pos == std::string::npos) return fallback;
  auto colon = text.find(':', pos);
  if (colon == std::string::npos) return fallback;
  std::stringstream ss(text.substr(colon + 1));
  int value;
  ss >> value;
  return value;
}

struct NodeDisk {
  uint8_t child_mask;
  uint8_t level;
  uint16_t reserved;
  int32_t first_child;
  float center[3];
  float half_size;
};

struct LeafDisk {
  int32_t leaf_id;
  uint8_t level;
  uint8_t reserved[3];
  int32_t sigma_index;
  int32_t sh_index;
};

}  // namespace

OctreeAsset LoadOctreeAsset(const std::string& asset_dir) {
  OctreeAsset asset;
  std::filesystem::path dir(asset_dir);
  asset.meta.world_to_field = IdentityTransform();
  asset.meta.field_to_world = IdentityTransform();
  auto meta_text = ReadTextFile(dir / "meta.json");
  asset.meta.aabb = ParseAabb(meta_text);
  asset.meta.world_to_field = ParseTransform(meta_text, "world_to_field");
  try {
    asset.meta.field_to_world = ParseTransform(meta_text, "field_to_world");
  } catch (const std::exception&) {
    // optional, leave identity
  }
  asset.meta.sh_deg = ParseInt(meta_text, "sh_deg", 9);
  asset.meta.num_levels = ParseInt(meta_text, "levels", 0);

  auto nodes_path = dir / "nodes.bin";
  if (std::filesystem::exists(nodes_path)) {
    std::ifstream ifs(nodes_path, std::ios::binary);
    NodeDisk disk;
    while (ifs.read(reinterpret_cast<char*>(&disk), sizeof(disk))) {
      OctreeNode node;
      node.child_mask = disk.child_mask;
      node.level = disk.level;
      node.first_child = disk.first_child;
      for (int i = 0; i < 3; ++i) node.center[i] = disk.center[i];
      node.half_size = disk.half_size;
      asset.nodes.push_back(node);
    }
  }

  auto leaves_path = dir / "leaves.bin";
  if (std::filesystem::exists(leaves_path)) {
    std::ifstream ifs(leaves_path, std::ios::binary);
    LeafDisk disk;
    while (ifs.read(reinterpret_cast<char*>(&disk), sizeof(disk))) {
      OctreeLeaf leaf;
      leaf.leaf_id = disk.leaf_id;
      leaf.level = disk.level;
      leaf.sigma_index = disk.sigma_index;
      leaf.sh_index = disk.sh_index;
      asset.leaves.push_back(leaf);
    }
  }

  auto sigma_path = dir / "sigma.bin";
  if (std::filesystem::exists(sigma_path)) {
    std::ifstream ifs(sigma_path, std::ios::binary);
    ifs.seekg(0, std::ios::end);
    size_t size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    asset.sigma.resize(size / sizeof(float));
    ifs.read(reinterpret_cast<char*>(asset.sigma.data()), size);
  }

  auto sh_path = dir / "sh.bin";
  if (std::filesystem::exists(sh_path)) {
    std::ifstream ifs(sh_path, std::ios::binary);
    ifs.seekg(0, std::ios::end);
    size_t size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    asset.sh.resize(size / sizeof(float));
    ifs.read(reinterpret_cast<char*>(asset.sh.data()), size);
  }
  return asset;
}

void SaveOctreeAsset(const OctreeAsset& asset, const std::string& asset_dir) {
  std::filesystem::path dir(asset_dir);
  std::filesystem::create_directories(dir);
  std::ofstream meta_file(dir / "meta.json");
  if (!meta_file) {
    throw std::runtime_error("Failed to open meta.json for writing");
  }
  meta_file << "{\n";
  meta_file << "  \"aabb.min\": [" << asset.meta.aabb.mn.x << ", "
            << asset.meta.aabb.mn.y << ", " << asset.meta.aabb.mn.z << "],\n";
  meta_file << "  \"aabb.max\": [" << asset.meta.aabb.mx.x << ", "
            << asset.meta.aabb.mx.y << ", " << asset.meta.aabb.mx.z << "],\n";
  meta_file << "  \"sh_deg\": " << asset.meta.sh_deg << ",\n";
  meta_file << "  \"levels\": " << asset.meta.num_levels << ",\n";
  meta_file << "  \"world_to_field.M\": [";
  for (int i = 0; i < 9; ++i) {
    meta_file << asset.meta.world_to_field.M[i];
    if (i != 8) meta_file << ", ";
  }
  meta_file << "],\n  \"world_to_field.t\": [";
  for (int i = 0; i < 3; ++i) {
    meta_file << asset.meta.world_to_field.t[i];
    if (i != 2) meta_file << ", ";
  }
  meta_file << "]\n}";

  auto nodes_path = dir / "nodes.bin";
  std::ofstream nodes_ofs(nodes_path, std::ios::binary);
  for (const auto& node : asset.nodes) {
    NodeDisk disk{};
    disk.child_mask = node.child_mask;
    disk.level = node.level;
    disk.first_child = node.first_child;
    for (int i = 0; i < 3; ++i) disk.center[i] = node.center[i];
    disk.half_size = node.half_size;
    nodes_ofs.write(reinterpret_cast<const char*>(&disk), sizeof(disk));
  }

  auto leaves_path = dir / "leaves.bin";
  std::ofstream leaves_ofs(leaves_path, std::ios::binary);
  for (const auto& leaf : asset.leaves) {
    LeafDisk disk{};
    disk.leaf_id = leaf.leaf_id;
    disk.level = leaf.level;
    disk.sigma_index = leaf.sigma_index;
    disk.sh_index = leaf.sh_index;
    leaves_ofs.write(reinterpret_cast<const char*>(&disk), sizeof(disk));
  }

  if (!asset.sigma.empty()) {
    WriteBinary(dir / "sigma.bin", asset.sigma.data(),
                asset.sigma.size() * sizeof(float));
  }
  if (!asset.sh.empty()) {
    WriteBinary(dir / "sh.bin", asset.sh.data(),
                asset.sh.size() * sizeof(float));
  }
}

}  // namespace io
}  // namespace bg

