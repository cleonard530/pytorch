#pragma once

#include <ATen/cpu/vec/vec128/vec128_float_neon.h>
#include <ATen/cpu/vec/vec128/vec128_reduced_precision_common_neon.h>
#include <ATen/cpu/vec/vec_base.h>
#include <c10/util/BFloat16.h>
#include <torch/headeronly/cpu/vec/vec128/vec128_bfloat16_neon.h>

#if !defined(C10_MOBILE) && defined(__aarch64__)

namespace at::vec {
inline namespace CPU_CAPABILITY {

using torch::headeronly::vec::detail::at_bfloat16_t;
using torch::headeronly::vec::detail::at_bfloat16x4_t;
using torch::headeronly::vec::detail::at_bfloat16x8_t;
using torch::headeronly::vec::detail::at_vcombine_bf16;
using torch::headeronly::vec::detail::at_vdupq_n_bf16;
using torch::headeronly::vec::detail::at_vget_high_bf16;
using torch::headeronly::vec::detail::at_vget_low_bf16;
using torch::headeronly::vec::detail::at_vld1q_bf16;
using torch::headeronly::vec::detail::at_vreinterpret_bf16_u16;
using torch::headeronly::vec::detail::at_vreinterpret_u16_bf16;
using torch::headeronly::vec::detail::at_vreinterpretq_bf16_u16;
using torch::headeronly::vec::detail::at_vreinterpretq_u16_bf16;
using torch::headeronly::vec::detail::at_vst1q_bf16;
using torch::headeronly::vec::detail::BlendBFloat16Regs;

template <>
struct is_vec_specialized_for<c10::BFloat16> : std::bool_constant<true> {};

template <>
class Vectorized<c10::BFloat16>
    : public torch::headeronly::vec::detail::
          NeonVectorizedBF16Base<Vectorized<c10::BFloat16>, Vectorized<float>> {
  using Base = torch::headeronly::vec::detail::
      NeonVectorizedBF16Base<Vectorized<c10::BFloat16>, Vectorized<float>>;

 public:
  using Base::Base;
};

inline std::tuple<Vectorized<float>, Vectorized<float>> convert_bfloat16_float(
    const Vectorized<c10::BFloat16>& a) {
  return Vectorized<c10::BFloat16>::convert_bfloat16_float(a);
}

inline Vectorized<c10::BFloat16> convert_float_bfloat16(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<c10::BFloat16>::convert_float_bfloat16(a, b);
}

template <typename Op>
inline Vectorized<c10::BFloat16> binary_operator_via_float(
    Op op,
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return Vectorized<c10::BFloat16>::binary_operator_via_float(op, a, b);
}

template <>
inline Vectorized<c10::BFloat16> operator+(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return Vectorized<c10::BFloat16>::add(a, b);
}

template <>
inline Vectorized<c10::BFloat16> operator-(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return Vectorized<c10::BFloat16>::subtract(a, b);
}

template <>
inline Vectorized<c10::BFloat16> operator*(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return Vectorized<c10::BFloat16>::multiply(a, b);
}

template <>
inline Vectorized<c10::BFloat16> operator/(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return Vectorized<c10::BFloat16>::divide(a, b);
}

template <>
inline Vectorized<c10::BFloat16> maximum(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return Vectorized<c10::BFloat16>::maximum_reduced(a, b);
}

template <>
inline Vectorized<c10::BFloat16> minimum(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return Vectorized<c10::BFloat16>::minimum_reduced(a, b);
}

template <>
inline Vectorized<c10::BFloat16> clamp(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& min,
    const Vectorized<c10::BFloat16>& max) {
  return Vectorized<c10::BFloat16>::clamp(a, min, max);
}

template <>
inline Vectorized<c10::BFloat16> clamp_max(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& max) {
  return Vectorized<c10::BFloat16>::clamp_max(a, max);
}

template <>
inline Vectorized<c10::BFloat16> clamp_min(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& min) {
  return Vectorized<c10::BFloat16>::clamp_min(a, min);
}

template <>
inline Vectorized<c10::BFloat16> operator&(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return Vectorized<c10::BFloat16>::bit_and(a, b);
}

template <>
inline Vectorized<c10::BFloat16> operator|(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return Vectorized<c10::BFloat16>::bit_or(a, b);
}

template <>
inline Vectorized<c10::BFloat16> operator^(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return Vectorized<c10::BFloat16>::bit_xor(a, b);
}

template <>
inline Vectorized<c10::BFloat16> fmadd(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b,
    const Vectorized<c10::BFloat16>& c) {
  return Vectorized<c10::BFloat16>::fmadd_reduced(a, b, c);
}

} // namespace CPU_CAPABILITY
} // namespace at::vec

#endif // !defined(C10_MOBILE) && defined(__aarch64__)
