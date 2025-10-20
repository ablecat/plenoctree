#pragma once

#include "bg_field.h"

namespace bg {

inline void sample(const IBgField& field,
                   const float3& x_world,
                   const float3& dir_world,
                   const SampleOpt& opt,
                   float out_rgb[3]) {
  Ray r{x_world, dir_world};
  field.sample_rgb(r, opt, out_rgb);
}

}  // namespace bg

