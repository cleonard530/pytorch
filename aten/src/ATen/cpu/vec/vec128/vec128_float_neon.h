#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/vec_base.h>
#include <torch/headeronly/cpu/vec/vec128/vec128_float_neon.h>

#if defined(__aarch64__) && defined(AT_BUILD_ARM_VEC256_WITH_SLEEF)
#include <sleef.h>
#endif

#if defined(CPU_CAPABILITY_SVE128)
#include <ATen/cpu/vec/sve/vec_float.h>
#endif

#if defined(__aarch64__)
#if defined(AT_BUILD_ARM_VEC256_WITH_SLEEF)
#define USE_SLEEF(sleef_code, non_sleef_code) sleef_code
#else
#define USE_SLEEF(sleef_code, non_sleef_code) non_sleef_code
#endif

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

template <>
struct is_vec_specialized_for<float> : std::bool_constant<true> {};

template <>
class Vectorized<float>
    : public torch::headeronly::vec::detail::NeonVectorizedBase<
          Vectorized<float>> {
  using Base =
      torch::headeronly::vec::detail::NeonVectorizedBase<Vectorized<float>>;

 public:
  using Base::Base;

#ifdef AT_VEC_CUSTOM_MATH
#define DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME( \
    name, sleef_name)                                                   \
  Vectorized<float> name() const;
#elif defined(AT_BUILD_ARM_VEC256_WITH_SLEEF)
#define DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME( \
    name, sleef_name)                                                   \
  Vectorized<float> name() const {                                      \
    return Vectorized<float>(sleef_name(values));                       \
  }
#else
#define DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME( \
    name, sleef_name)
#endif

#define DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(name)      \
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME( \
      name, Sleef_##name##f4_u10)

  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(acos)
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> acosh() const;
#endif
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(asin)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(asinh)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(atan)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(atanh)

#ifdef AT_VEC_CUSTOM_MATH
#define DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME( \
    name, sleef_name)                                                    \
  Vectorized<float> name(const Vectorized<float>& arg) const;
#elif defined(AT_BUILD_ARM_VEC256_WITH_SLEEF)
#define DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME( \
    name, sleef_name)                                                    \
  Vectorized<float> name(const Vectorized<float>& arg) const {           \
    return Vectorized<float>(sleef_name(values, arg.values));            \
  }
#else
#define DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME( \
    name, sleef_name)
#endif

#define DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC(name)      \
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME( \
      name, Sleef_##name##f4_u10)

  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC(atan2)
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      copysign,
      Sleef_copysignf4)
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> erf() const;
#endif
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      erfc,
      Sleef_erfcf4_u15)
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> erfinv() const;
#endif
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(exp)
#if defined(CPU_CAPABILITY_SVE128) && defined(AT_BUILD_ARM_VEC256_WITH_SLEEF)
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> exp2() const;
#else
  Vectorized<float> exp2() const {
    return Vectorized<float>(
        torch::headeronly::vec::detail::sve_to_neon(Sleef_exp2fx_u10sve(
            torch::headeronly::vec::detail::neon_to_sve(values))));
  }
#endif
#else
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(exp2)
#endif
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(expm1)
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      fmod,
      Sleef_fmodf4)
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      hypot,
      Sleef_hypotf4_u05)
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> i0() const;
  Vectorized<float> i0e() const;
  Vectorized<float> digamma() const;
  Vectorized<float> igamma(const Vectorized<float>& x) const;
  Vectorized<float> igammac(const Vectorized<float>& x) const;
#endif
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(log)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(log10)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(log1p)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(log2)
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      nextafter,
      Sleef_nextafterf4)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      sin,
      Sleef_sinf4_u35)
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> sinh() const;
#endif
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      cos,
      Sleef_cosf4_u35)
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> cosh() const;
  Vectorized<float> ceil() const;
  Vectorized<float> floor() const;
#endif
#ifdef AT_VEC_CUSTOM_MATH
  Vectorized<float> round() const;
#endif
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(tan)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(tanh)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(lgamma)
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC(pow)
};

template <>
inline Vectorized<float> operator+(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::operator+(NeonVec(a), NeonVec(b)));
}

template <>
inline Vectorized<float> operator-(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::operator-(NeonVec(a), NeonVec(b)));
}

template <>
inline Vectorized<float> operator*(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::operator*(NeonVec(a), NeonVec(b)));
}

template <>
inline Vectorized<float> operator/(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::operator/(NeonVec(a), NeonVec(b)));
}

template <>
inline Vectorized<float> maximum(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::maximum(NeonVec(a), NeonVec(b)));
}

// Implements the IEEE 754 201X `minimum` operation, which propagates NaN if
// either input is a NaN.
template <>
inline Vectorized<float> minimum(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::minimum(NeonVec(a), NeonVec(b)));
}

template <>
inline Vectorized<float> clamp(
    const Vectorized<float>& a,
    const Vectorized<float>& min,
    const Vectorized<float>& max) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::clamp(NeonVec(a), NeonVec(min), NeonVec(max)));
}

template <>
inline Vectorized<float> clamp_max(
    const Vectorized<float>& a,
    const Vectorized<float>& max) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::clamp_max(NeonVec(a), NeonVec(max)));
}

template <>
inline Vectorized<float> clamp_min(
    const Vectorized<float>& a,
    const Vectorized<float>& min) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::clamp_min(NeonVec(a), NeonVec(min)));
}

template <>
inline Vectorized<float> operator&(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::operator&(NeonVec(a), NeonVec(b)));
}

template <>
inline Vectorized<float> operator|(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::operator|(NeonVec(a), NeonVec(b)));
}

template <>
inline Vectorized<float> operator^(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::operator^(NeonVec(a), NeonVec(b)));
}

template <>
inline Vectorized<float> fmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::fmadd(NeonVec(a), NeonVec(b), NeonVec(c)));
}

template <>
inline Vectorized<float> fnmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::fnmadd(NeonVec(a), NeonVec(b), NeonVec(c)));
}

template <>
inline Vectorized<float> fmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::fmsub(NeonVec(a), NeonVec(b), NeonVec(c)));
}

template <>
inline Vectorized<float> fnmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  using NeonVec = torch::headeronly::vec::VectorizedNeonF32;
  return Vectorized<float>(
      torch::headeronly::vec::fnmsub(NeonVec(a), NeonVec(b), NeonVec(c)));
}

#undef DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC
#undef DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC
#undef DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME
#undef DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME
} // namespace CPU_CAPABILITY
} // namespace at::vec

#endif // defined(__aarch64__)
