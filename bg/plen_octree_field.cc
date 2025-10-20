#include "bg/plen_octree_field.h"

#include <algorithm>
#include <cmath>
#include <vector>
#include <stack>
#include <stdexcept>

#include "include/math/aabb.h"
#include "include/math/dda.h"
#include "include/math/sh.h"
#include "include/math/transform.h"

namespace bg {
namespace {

float3 TransformPoint(const Transform& T, const float3& p) {
  float3 out;
  out.x = T.M[0] * p.x + T.M[1] * p.y + T.M[2] * p.z + T.t[0];
  out.y = T.M[3] * p.x + T.M[4] * p.y + T.M[5] * p.z + T.t[1];
  out.z = T.M[6] * p.x + T.M[7] * p.y + T.M[8] * p.z + T.t[2];
  return out;
}

float3 TransformVector(const Transform& T, const float3& v) {
  float3 out;
  out.x = T.M[0] * v.x + T.M[1] * v.y + T.M[2] * v.z;
  out.y = T.M[3] * v.x + T.M[4] * v.y + T.M[5] * v.z;
  out.z = T.M[6] * v.x + T.M[7] * v.y + T.M[8] * v.z;
  return out;
}

bool InvertTransform(const Transform& in, Transform& out) {
  float det = in.M[0] * (in.M[4] * in.M[8] - in.M[5] * in.M[7]) -
              in.M[1] * (in.M[3] * in.M[8] - in.M[5] * in.M[6]) +
              in.M[2] * (in.M[3] * in.M[7] - in.M[4] * in.M[6]);
  if (std::fabs(det) < 1e-8f) {
    return false;
  }
  float inv_det = 1.0f / det;
  out.M[0] = (in.M[4] * in.M[8] - in.M[5] * in.M[7]) * inv_det;
  out.M[1] = (in.M[2] * in.M[7] - in.M[1] * in.M[8]) * inv_det;
  out.M[2] = (in.M[1] * in.M[5] - in.M[2] * in.M[4]) * inv_det;
  out.M[3] = (in.M[5] * in.M[6] - in.M[3] * in.M[8]) * inv_det;
  out.M[4] = (in.M[0] * in.M[8] - in.M[2] * in.M[6]) * inv_det;
  out.M[5] = (in.M[2] * in.M[3] - in.M[0] * in.M[5]) * inv_det;
  out.M[6] = (in.M[3] * in.M[7] - in.M[4] * in.M[6]) * inv_det;
  out.M[7] = (in.M[1] * in.M[6] - in.M[0] * in.M[7]) * inv_det;
  out.M[8] = (in.M[0] * in.M[4] - in.M[1] * in.M[3]) * inv_det;
  float3 t = {-in.t[0], -in.t[1], -in.t[2]};
  float3 trans = TransformVector(out, t);
  out.t[0] = trans.x;
  out.t[1] = trans.y;
  out.t[2] = trans.z;
  return true;
}

struct StackEntry {
  int node_idx;
  float t0;
  float t1;
};

AABB BuildChildAabb(const io::OctreeNode& node, int child) {
  float half = node.half_size * 0.5f;
  float3 center;
  center.x = node.center[0] + half * ((child & 1) ? 1.0f : -1.0f);
  center.y = node.center[1] + half * ((child & 2) ? 1.0f : -1.0f);
  center.z = node.center[2] + half * ((child & 4) ? 1.0f : -1.0f);
  AABB box;
  box.mn = {center.x - half, center.y - half, center.z - half};
  box.mx = {center.x + half, center.y + half, center.z + half};
  return box;
}

}  // namespace

PlenOctreeField::PlenOctreeField(io::OctreeAsset asset,
                                 const Transform& world_to_field)
    : asset_(std::move(asset)), world_to_field_(world_to_field) {
  if (!InvertTransform(world_to_field_, field_to_world_)) {
    field_to_world_ = Transform{};
  }
  BuildLeafLookup();
  auto corners = math::transform_corners(field_to_world_, asset_.meta.aabb);
  AABB box;
  box.mn = box.mx = corners[0];
  for (const auto& c : corners) {
    box.mn.x = std::min(box.mn.x, c.x);
    box.mn.y = std::min(box.mn.y, c.y);
    box.mn.z = std::min(box.mn.z, c.z);
    box.mx.x = std::max(box.mx.x, c.x);
    box.mx.y = std::max(box.mx.y, c.y);
    box.mx.z = std::max(box.mx.z, c.z);
  }
  aabb_world_ = box;
}

void PlenOctreeField::BuildLeafLookup() {
  leaf_lookup_.assign(asset_.nodes.size(), -1);
  for (size_t i = 0; i < asset_.leaves.size(); ++i) {
    int id = asset_.leaves[i].leaf_id;
    if (id >= 0 && static_cast<size_t>(id) < leaf_lookup_.size()) {
      leaf_lookup_[id] = static_cast<int>(i);
    }
  }
}

AABB PlenOctreeField::aabb_world() const { return aabb_world_; }

bool PlenOctreeField::is_ready() const { return !asset_.nodes.empty(); }

void PlenOctreeField::sample_rgb(const Ray& ray_world, const SampleOpt& opt,
                                 float out_rgb[3]) const {
  out_rgb[0] = out_rgb[1] = out_rgb[2] = 0.0f;
  if (asset_.nodes.empty()) {
    return;
  }
  Ray ray_field;
  ray_field.o = TransformPoint(world_to_field_, ray_world.o);
  ray_field.d = TransformVector(world_to_field_, ray_world.d);
  float inv_len = 1.0f /
                  std::sqrt(ray_field.d.x * ray_field.d.x +
                            ray_field.d.y * ray_field.d.y +
                            ray_field.d.z * ray_field.d.z);
  ray_field.d.x *= inv_len;
  ray_field.d.y *= inv_len;
  ray_field.d.z *= inv_len;

  float t0, t1;
  if (!asset_.meta.aabb.hit(ray_field, t0, t1)) {
    return;
  }
  t0 = std::max(t0 + opt.t_near_bias, 0.0f);
  t1 = std::min(t1, opt.t_far_max);
  if (t0 >= t1) {
    return;
  }

  const int deg = asset_.meta.sh_deg;
  std::vector<float> basis(deg);
  math::eval_sh_basis(deg, ray_world.d, basis.data());

  std::vector<StackEntry> stack;
  stack.reserve(64);
  stack.push_back({0, t0, t1});

  float transmittance = 1.0f;
  int steps = 0;
  while (!stack.empty() && steps < opt.max_steps && transmittance > opt.tau_min) {
    StackEntry entry = stack.back();
    stack.pop_back();
    if (entry.t0 > t1 || entry.t1 < t0) {
      continue;
    }
    const io::OctreeNode& node = asset_.nodes[entry.node_idx];
    if (node.child_mask == 0) {
      int leaf_idx = (entry.node_idx < static_cast<int>(leaf_lookup_.size()))
                         ? leaf_lookup_[entry.node_idx]
                         : -1;
      if (leaf_idx < 0) continue;
      const io::OctreeLeaf& leaf = asset_.leaves[leaf_idx];
      if (leaf.sigma_index < 0 || leaf.sigma_index >= asset_.sigma.size()) {
        continue;
      }
      float sigma = asset_.sigma[leaf.sigma_index];
      if (sigma <= 0.0f) continue;
      const float dt = std::max(0.0f, entry.t1 - entry.t0);
      if (dt <= 0.0f) continue;
      const float alpha = 1.0f - std::exp(-sigma * dt);
      if (leaf.sh_index >= 0 &&
          leaf.sh_index + deg * 3 <= static_cast<int>(asset_.sh.size())) {
        const float* coeff = asset_.sh.data() + leaf.sh_index;
        float rgb[3];
        math::apply_sh_rgb(coeff, deg, basis.data(), rgb);
        out_rgb[0] += transmittance * alpha * rgb[0];
        out_rgb[1] += transmittance * alpha * rgb[1];
        out_rgb[2] += transmittance * alpha * rgb[2];
      }
      transmittance *= (1.0f - alpha);
      ++steps;
      continue;
    }

    float child_half = node.half_size * 0.5f;
    std::vector<StackEntry> children;
    children.reserve(8);
    int first_child = node.first_child;
    for (int child = 0; child < 8; ++child) {
      if (!(node.child_mask & (1 << child))) continue;
      int child_idx = first_child + child;
      if (child_idx < 0 || child_idx >= static_cast<int>(asset_.nodes.size()))
        continue;
      AABB child_box = BuildChildAabb(node, child);
      float c0, c1;
      if (!child_box.hit(ray_field, c0, c1)) continue;
      c0 = std::max(c0, entry.t0);
      c1 = std::min(c1, entry.t1);
      if (c0 >= c1) continue;
      children.push_back({child_idx, c0, c1});
    }
    std::sort(children.begin(), children.end(),
              [](const StackEntry& a, const StackEntry& b) {
                return a.t0 > b.t0;
              });
    for (const auto& child : children) {
      stack.push_back(child);
    }
  }
}

std::unique_ptr<IBgField> MakePlenOctreeField(const std::string& asset_dir,
                                              const Transform& world_to_field) {
  io::OctreeAsset asset = io::LoadOctreeAsset(asset_dir);
  return std::make_unique<PlenOctreeField>(std::move(asset), world_to_field);
}

}  // namespace bg

