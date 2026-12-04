#pragma once

#include <ATen/cpu/vec/vec128/vec128_float_neon.h>
#include <ATen/cpu/vec/vec128/vec128_reduced_precision_common_neon.h>
#include <ATen/cpu/vec/vec_base.h>
#include <c10/util/Half.h>
#include <torch/headeronly/cpu/vec/vec128/vec128_half_neon.h>

#if !defined(C10_MOBILE) && defined(__aarch64__)

namespace at::vec {
inline namespace CPU_CAPABILITY {

using torch::headeronly::vec::detail::BlendHalfRegs;

template <>
struct is_vec_specialized_for<c10::Half> : std::bool_constant<true> {};

template <>
class Vectorized<c10::Half>
    : public torch::headeronly::vec::detail::
          NeonVectorizedF16Base<Vectorized<c10::Half>, Vectorized<float>> {
  using Base = torch::headeronly::vec::detail::
      NeonVectorizedF16Base<Vectorized<c10::Half>, Vectorized<float>>;

 public:
  using Base::Base;
};

inline std::tuple<Vectorized<float>, Vectorized<float>> convert_half_float(
    const Vectorized<Half>& a) {
  return Vectorized<c10::Half>::convert_half_float(a);
}

inline Vectorized<Half> convert_float_half(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<c10::Half>::convert_float_half(a, b);
}

template <typename Op>
inline Vectorized<c10::Half> binary_operator_via_float(
    Op op,
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return Vectorized<c10::Half>::binary_operator_via_float(op, a, b);
}

template <>
inline Vectorized<c10::Half> operator+(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return Vectorized<c10::Half>::add(a, b);
}

template <>
inline Vectorized<c10::Half> operator-(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return Vectorized<c10::Half>::subtract(a, b);
}

template <>
inline Vectorized<c10::Half> operator*(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return Vectorized<c10::Half>::multiply(a, b);
}

template <>
inline Vectorized<c10::Half> operator/(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return Vectorized<c10::Half>::divide(a, b);
}

// Implements the IEEE 754 201X `maximum` operation, which propagates NaN if
// either input is a NaN.

template <>
inline Vectorized<c10::Half> maximum(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return Vectorized<c10::Half>::maximum_reduced(a, b);
}

// Implements the IEEE 754 201X `minimum` operation, which propagates NaN if
// either input is a NaN.

template <>
inline Vectorized<c10::Half> minimum(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return Vectorized<c10::Half>::minimum_reduced(a, b);
}

template <>
inline Vectorized<c10::Half> clamp(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& min,
    const Vectorized<c10::Half>& max) {
  return Vectorized<c10::Half>::clamp(a, min, max);
}

template <>
inline Vectorized<c10::Half> clamp_max(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& max) {
  return Vectorized<c10::Half>::clamp_max(a, max);
}

template <>
inline Vectorized<c10::Half> clamp_min(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& min) {
  return Vectorized<c10::Half>::clamp_min(a, min);
}

template <>
inline Vectorized<c10::Half> operator&(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return Vectorized<c10::Half>::bit_and(a, b);
}

template <>
inline Vectorized<c10::Half> operator|(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return Vectorized<c10::Half>::bit_or(a, b);
}

template <>
inline Vectorized<c10::Half> operator^(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return Vectorized<c10::Half>::bit_xor(a, b);
}

template <>
inline Vectorized<c10::Half> fmadd(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b,
    const Vectorized<c10::Half>& c) {
  return Vectorized<c10::Half>::fmadd_reduced(a, b, c);
}

// Without FP16 vector arithmetic, the generic fnmadd, fmsub and fnmsub call
// fmadd above.
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC

template <>
inline Vectorized<c10::Half> fnmadd(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b,
    const Vectorized<c10::Half>& c) {
  return Vectorized<c10::Half>::fnmadd_reduced(a, b, c);
}

template <>
inline Vectorized<c10::Half> fmsub(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b,
    const Vectorized<c10::Half>& c) {
  return Vectorized<c10::Half>::fmsub_reduced(a, b, c);
}

template <>
inline Vectorized<c10::Half> fnmsub(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b,
    const Vectorized<c10::Half>& c) {
  return Vectorized<c10::Half>::fnmsub_reduced(a, b, c);
}

#endif

} // namespace CPU_CAPABILITY
} // namespace at::vec

#endif // !defined(C10_MOBILE) && defined(__aarch64__)
