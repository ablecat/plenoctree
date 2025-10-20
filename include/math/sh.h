#pragma once

#include <array>
#include <cmath>
#include <stdexcept>

#include "bg/bg_field.h"

namespace math {

inline void normalize_dir(float3& v) {
  float len = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
  if (len > 0.0f) {
    v.x /= len;
    v.y /= len;
    v.z /= len;
  }
}

inline int sh_order_from_deg(int deg) {
  switch (deg) {
    case 9:
      return 3;
    case 16:
      return 4;
    case 25:
      return 5;
    default:
      throw std::runtime_error("Unsupported SH degree");
  }
}

inline void eval_sh_basis(int deg, const float3& dir_in, float* basis) {
  float3 dir = dir_in;
  normalize_dir(dir);
  const float x = dir.x;
  const float y = dir.y;
  const float z = dir.z;
  basis[0] = 0.28209479177387814f;
  basis[1] = -0.4886025119029199f * y;
  basis[2] = 0.4886025119029199f * z;
  basis[3] = -0.4886025119029199f * x;
  basis[4] = 1.0925484305920792f * x * y;
  basis[5] = -1.0925484305920792f * y * z;
  basis[6] = 0.31539156525252005f * (3.0f * z * z - 1.0f);
  basis[7] = -1.0925484305920792f * x * z;
  basis[8] = 0.5462742152960396f * (x * x - y * y);
  if (deg == 9) return;
  const float xx = x * x;
  const float yy = y * y;
  const float zz = z * z;
  const float xy = x * y;
  const float yz = y * z;
  const float xz = x * z;
  basis[9] = 0.5900435899266435f * y * (3.0f * xx - yy);
  basis[10] = 2.890611442640554f * xy * z;
  basis[11] = 0.4570457994644658f * y * (5.0f * zz - 1.0f);
  basis[12] = 0.3731763325901154f * z * (5.0f * zz - 3.0f);
  basis[13] = 0.4570457994644658f * x * (5.0f * zz - 1.0f);
  basis[14] = 1.445305721320277f * z * (xx - yy);
  basis[15] = 0.5900435899266435f * x * (xx - 3.0f * yy);
  if (deg == 16) return;
  const float xxx = xx * x;
  const float yyy = yy * y;
  const float zzz = zz * z;
  basis[16] = 2.5033429417967046f * xy * (xx - yy);
  basis[17] = -1.7701307697799304f * yz * (3.0f * xx - yy);
  basis[18] = 0.9461746957575601f * xy * (7.0f * zz - 1.0f);
  basis[19] = -0.6690465435572892f * yz * (7.0f * zz - 3.0f);
  basis[20] = 0.10578554691520431f * (35.0f * zzz * z - 30.0f * zz + 3.0f);
  basis[21] = -0.6690465435572892f * xz * (7.0f * zz - 3.0f);
  basis[22] = 0.47308734787878004f * (xx - yy) * (7.0f * zz - 1.0f);
  basis[23] = -1.7701307697799304f * xz * (xx - 3.0f * yy);
  basis[24] = 0.6258357354491761f * (xx * (xx - 3.0f * yy) - yy * (3.0f * xx - yy));
}

inline void apply_sh_rgb(const float* coeff_rgb, int deg, const float* basis,
                         float* out_rgb) {
  const int k = deg;
  out_rgb[0] = 0.0f;
  out_rgb[1] = 0.0f;
  out_rgb[2] = 0.0f;
  for (int i = 0; i < k; ++i) {
    out_rgb[0] += coeff_rgb[i * 3 + 0] * basis[i];
    out_rgb[1] += coeff_rgb[i * 3 + 1] * basis[i];
    out_rgb[2] += coeff_rgb[i * 3 + 2] * basis[i];
  }
}

}  // namespace math

