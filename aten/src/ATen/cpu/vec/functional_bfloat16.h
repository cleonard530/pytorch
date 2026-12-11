#pragma once

#include <ATen/cpu/vec/vec.h>
#include <torch/headeronly/cpu/vec/functional_bfloat16.h>

#if defined(CPU_CAPABILITY_AVX512)
namespace at::vec {

template <>
inline std::tuple<Vectorized<float>, Vectorized<float>> convert_to_float<
    BFloat16>(const Vectorized<BFloat16>& a) {
  return convert_bfloat16_float(a);
}

template <>
inline std::tuple<Vectorized<float>, Vectorized<float>> convert_to_float<Half>(
    const Vectorized<Half>& a) {
  return convert_half_float(a);
}

template <>
inline Vectorized<BFloat16> convert_from_float<BFloat16>(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return convert_float_bfloat16(a, b);
}

template <>
inline Vectorized<Half> convert_from_float<Half>(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return convert_float_half(a, b);
}

template <>
inline void load_to_float<BFloat16>(
    const BFloat16* data,
    Vectorized<float>& out1,
    Vectorized<float>& out2) {
  load_fp32_from_bf16(data, out1, out2);
}

template <>
inline void load_to_float<Half>(
    const Half* data,
    Vectorized<float>& out1,
    Vectorized<float>& out2) {
  load_fp32_from_fp16(data, out1, out2);
}

template <>
inline void load_to_float<BFloat16>(
    const BFloat16* data,
    Vectorized<float>& out) {
  load_fp32_from_bf16(data, out);
}

template <>
inline void load_to_float<Half>(const Half* data, Vectorized<float>& out) {
  load_fp32_from_fp16(data, out);
}

} // namespace at::vec
#endif
