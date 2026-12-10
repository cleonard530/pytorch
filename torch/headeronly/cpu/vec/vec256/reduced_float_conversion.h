#pragma once

#include <torch/headeronly/cpu/vec/vec_convert.h>

namespace at::vec {

template <>
inline std::tuple<Vectorized<float>, Vectorized<float>> convert_to_float<
    torch::headeronly::BFloat16>(const Vectorized<torch::headeronly::BFloat16>& a) {
  return convert_bfloat16_float(a);
}

template <>
inline std::tuple<Vectorized<float>, Vectorized<float>> convert_to_float<torch::headeronly::Half>(
    const Vectorized<torch::headeronly::Half>& a) {
  return convert_half_float(a);
}

template <>
inline Vectorized<torch::headeronly::BFloat16> convert_from_float<torch::headeronly::BFloat16>(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return convert_float_bfloat16(a, b);
}

template <>
inline Vectorized<torch::headeronly::Half> convert_from_float<torch::headeronly::Half>(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return convert_float_half(a, b);
}

} // namespace at::vec
