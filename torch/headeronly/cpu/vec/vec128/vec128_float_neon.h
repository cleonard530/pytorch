#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <torch/headeronly/cpu/vec/intrinsics.h>
#include <torch/headeronly/macros/Macros.h>
#include <torch/headeronly/native/Math.h>
#include <torch/headeronly/native/cpu/zmath.h>
#include <torch/headeronly/util/MathConstants.h>
#include <torch/headeronly/util/NumericUtils.h>
#include <torch/headeronly/util/irange.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(CPU_CAPABILITY_SVE128)
#include <torch/headeronly/cpu/vec/sve/vec_float.h>
#endif

C10_DIAGNOSTIC_PUSH_AND_IGNORED_IF_DEFINED("-Wswitch-default")

// Right now contains only aarch64 implementation.
// Due to follow two reasons aarch32 is not currently supported.
// 1. Due to difference in ISA been aarch32 and aarch64, intrinsics
//    that work for aarch64 dont work for aarch32.
// 2. Android NDK r21 has problems with compiling aarch32.
//    Clang seg faults.
//    https://github.com/android/ndk/issues/1248
//    https://bugs.llvm.org/show_bug.cgi?id=45824
// Most likely we will do aarch32 support with inline asm.
#if defined(__aarch64__)

#ifdef __BIG_ENDIAN__
#error "Big endian is not supported."
#endif

#if defined(__ARM_FEATURE_SVE)

#include <arm_sve.h>

#if defined(__clang__) && (__clang_major__ >= 16)

#include <arm_neon_sve_bridge.h>
#endif
#endif

HIDDEN_NAMESPACE_BEGIN(torch, headeronly, vec)
inline namespace CPU_CAPABILITY {

#if defined(__ARM_FEATURE_SVE)
namespace detail {

#if defined(__clang__) && (__clang_major__ >= 16)
static inline svfloat32_t neon_to_sve(float32x4_t v) {
  return svset_neonq(svundef_f32(), v);
}
static inline float32x4_t sve_to_neon(svfloat32_t v) {
  return svget_neonq(v);
}

#else

// With -msve-vector-bits=128, svfloat32_t and float32x4_t have identical layout
// so these conversions compile to zero instructions on GCC.
static inline svfloat32_t neon_to_sve(float32x4_t v) {
  svfloat32_t r;
  __builtin_memcpy(&r, &v, sizeof(v));
  return r;
}
static inline float32x4_t sve_to_neon(svfloat32_t v) {
  float32x4_t r;
  __builtin_memcpy(&r, &v, sizeof(r));
  return r;
}
#endif

} // namespace detail
#endif

template <int index, bool mask_val>
struct BlendRegs {
  static float32x4_t impl(
      const float32x4_t& a,
      const float32x4_t& b,
      float32x4_t& res);
};

template <int index>
struct BlendRegs<index, true> {
  static float32x4_t impl(
      const float32x4_t& a,
      const float32x4_t& b,
      float32x4_t& res) {
    return vsetq_lane_f32(vgetq_lane_f32(b, index), res, index);
  }
};

template <int index>
struct BlendRegs<index, false> {
  static float32x4_t impl(
      const float32x4_t& a,
      const float32x4_t& b,
      float32x4_t& res) {
    return vsetq_lane_f32(vgetq_lane_f32(a, index), res, index);
  }
};

// Standalone NEON FP32 vector. Scalar math uses the standard library.
template <typename T>
class Vectorized;

namespace detail {

// The derived type preserves each API's return types and math selection.
// Allow the default-visible ATen type to inherit this base. The standalone
// instantiation inherits hidden visibility from its template argument.
template <typename Derived>
#if defined(__GNUC__) && !defined(_WIN32)
class __attribute__((visibility("default"))) NeonVectorizedBase {
#else
class NeonVectorizedBase {
#endif
 protected:
  float32x4_t values;

 public:
  using value_type = float;
  using size_type = int;
  static constexpr size_type size() {
    return 4;
  }
  NeonVectorizedBase() {
    values = vmovq_n_f32(0);
  }
  NeonVectorizedBase(float32x4_t v) : values(v) {}
  NeonVectorizedBase(float val) : values{vdupq_n_f32(val)} {}
  NeonVectorizedBase(float val0, float val1, float val2, float val3)
      : values{val0, val1, val2, val3} {}
  NeonVectorizedBase(float (&arr)[4])
      : NeonVectorizedBase(arr[0], arr[1], arr[2], arr[3]) {}
  operator float32x4_t() const {
    return values;
  }
  template <int64_t mask>
  static Derived blend(
      const Derived& a,
      const Derived& b) {
    Derived vec;
    vec.values = BlendRegs < 0,
    (mask & 0x01) != 0 > ::impl(a.values, b.values, vec.values);
    vec.values = BlendRegs < 1,
    (mask & 0x02) != 0 > ::impl(a.values, b.values, vec.values);
    vec.values = BlendRegs < 2,
    (mask & 0x04) != 0 > ::impl(a.values, b.values, vec.values);
    vec.values = BlendRegs < 3,
    (mask & 0x08) != 0 > ::impl(a.values, b.values, vec.values);
    return vec;
  }
  static Derived blendv(
      const Derived& a,
      const Derived& b,
      const Derived& mask) {
    // Each mask lane must be all zeros or all ones.
    Derived vec(mask.values);
    vec.values =
        vbslq_f32(vreinterpretq_u32_f32(vec.values), b.values, a.values);
    return vec;
  }
  template <typename step_t>
  static Derived arange(
      float base = 0.f,
      step_t step = static_cast<step_t>(1)) {
    const Derived base_vec(base);
    const Derived step_vec(step);
    const Derived step_sizes(0, 1, 2, 3);
    return fmadd(step_sizes, step_vec, base_vec);
  }
  static Derived set(
      const Derived& a,
      const Derived& b,
      int64_t count = size()) {
    switch (count) {
      case 0:
        return a;
      case 1: {
        Derived vec;
        static uint32x4_t mask_low = {0xFFFFFFFF, 0x0, 0x0, 0x0};
        vec.values = vreinterpretq_f32_u32(mask_low);
        vec.values =
            vbslq_f32(vreinterpretq_u32_f32(vec.values), b.values, a.values);
        return vec;
      }
      case 2: {
        Derived vec;
        static uint32x4_t mask_low = {0xFFFFFFFF, 0xFFFFFFFF, 0x0, 0x0};
        vec.values = vreinterpretq_f32_u32(mask_low);
        vec.values =
            vbslq_f32(vreinterpretq_u32_f32(vec.values), b.values, a.values);
        return vec;
      }
      case 3: {
        Derived vec;
        static uint32x4_t mask_low = {0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0x0};
        vec.values = vreinterpretq_f32_u32(mask_low);
        vec.values =
            vbslq_f32(vreinterpretq_u32_f32(vec.values), b.values, a.values);
        return vec;
      }
    }
    return b;
  }
  static Derived loadu(const void* ptr, int64_t count = size()) {
    if (count == size()) {
      return vld1q_f32(reinterpret_cast<const float*>(ptr));
    } else {
      // Zero tail past `count`.
      alignas(16) float tmp_values[size()] = {};
      std::memcpy(
          tmp_values,
          reinterpret_cast<const float*>(ptr),
          std::min<int64_t>(count, size()) * sizeof(float));
      return vld1q_f32(reinterpret_cast<const float*>(tmp_values));
    }
  }
  void store(void* ptr, int64_t count = size()) const {
    if (count == size()) {
      vst1q_f32(reinterpret_cast<float*>(ptr), values);
    } else {
      float tmp_values[size()];
      vst1q_f32(reinterpret_cast<float*>(tmp_values), values);
      std::memcpy(
          ptr, tmp_values, std::min<int64_t>(count, size()) * sizeof(float));
    }
  }
  // Very slow implementation of indexing.
  // Only required because vec256_qint refers to this.
  // Once we specialize that implementation for ARM
  // this should be removed. TODO (kimishpatel)
  float operator[](int idx) const {
    alignas(16) float tmp[size()];
    store(tmp);
    return tmp[idx];
  }
  float operator[](int idx) {
    alignas(16) float tmp[size()];
    store(tmp);
    return tmp[idx];
  }
  int zero_mask() const {
    uint32x4_t is_zero_vec = vceqzq_f32(values);
    const int32x4_t shift = vcombine_s32(
        vcreate_s32(0x0 | (int64_t(0x1) << 32)),
        vcreate_s32(0x2 | (int64_t(0x3) << 32)));
    uint32x4_t bits_vec =
        vshlq_u32(vandq_u32(is_zero_vec, vdupq_n_u32(1)), shift);
    return vaddvq_u32(bits_vec);
  }
  float reduce_add() const {
    return vaddvq_f32(values);
  }
  float reduce_max() const {
    return vmaxvq_f32(values);
  }
  Derived isnan() const {
    return vreinterpretq_f32_u32(vmvnq_u32(vceqq_f32(values, values)));
  }
  bool has_inf_nan() const {
    alignas(16) float tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      if (torch::headeronly::_isnan(tmp[i]) ||
          torch::headeronly::_isinf(tmp[i])) {
        return true;
      }
    }
    return false;
  }
  Derived map(float (*const f)(float)) const {
    alignas(16) float tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      tmp[i] = f(tmp[i]);
    }
    return loadu(tmp);
  }
  Derived map2(
      const Derived& second,
      float (*const f)(float, float)) const {
    alignas(16) float tmp[size()];
    alignas(16) float tmp_second[size()];
    store(tmp);
    second.store(tmp_second);
    for (const auto i : c10::irange(size())) {
      tmp[i] = f(tmp[i], tmp_second[i]);
    }
    return loadu(tmp);
  }
  // A NaN (all bits set) where mask is true, this otherwise.
  Derived or_nan_if(const Derived& mask) const {
    return Derived(vreinterpretq_f32_u32(
        vorrq_u32(vreinterpretq_u32_f32(values), vreinterpretq_u32_f32(mask))));
  }
  Derived abs() const {
    return Derived(vabsq_f32(values));
  }
  Derived angle() const {
    auto zero = Derived(0);
    auto pi = Derived(c10::pi<float>);
    auto tmp = blendv(zero, pi, pi.copysign(derived()) < zero);
    return blendv(tmp, derived(), isnan());
  }
  Derived real() const {
    return derived();
  }
  Derived imag() const {
    return Derived(0.f);
  }
  Derived conj() const {
    return derived();
  }

  Derived acos() const {
    return map(std::acos);
  }
  // Sleef acoshf/sinhf/coshf overflow for large float inputs where the scalar
  // C library returns finite results, because Sleef uses float-range
  // intermediates internally while the scalar C library uses double precision.
  Derived acosh() const {
    return map(std::acosh);
  }
  Derived asin() const {
    return map(std::asin);
  }
  Derived asinh() const {
    return map(std::asinh);
  }
  Derived atan() const {
    return map(std::atan);
  }
  Derived atanh() const {
    return map(std::atanh);
  }

  Derived atan2(const Derived& arg) const {
    return map2(arg, std::atan2);
  }
  Derived copysign(const Derived& arg) const {
    return map2(arg, std::copysign);
  }
  Derived erf() const {
    // constants
    const Derived neg_zero_vec(-0.f);
    const Derived one_vec(1.0f);
    const Derived p(0.3275911f);
    const Derived p1(0.254829592f);
    const Derived p2(-0.284496736f);
    const Derived p3(1.421413741f);
    const Derived p4(-1.453152027f);
    const Derived p5(1.061405429f);
    // sign(x)
    auto sign_mask = neg_zero_vec & derived();
    auto abs_vec = abs();
    // t = 1 / (p * abs(x) + 1)
    auto tmp0 = fmadd(p, abs_vec, one_vec);
    auto t = one_vec / tmp0;
    // r = p5 * t ^ 4 + p4 * t ^ 3 + p3 * t ^ 2 + p2 * t + p1
    auto tmp1 = fmadd(p5, t, p4);
    auto tmp2 = fmadd(tmp1, t, p3);
    auto tmp3 = fmadd(tmp2, t, p2);
    auto r = fmadd(tmp3, t, p1);
    // - exp(- x * x)
    auto pow_2 = derived() * derived();
    auto neg_pow_2 = pow_2 ^ neg_zero_vec;
    auto tmp4 = neg_pow_2.vexpq_f32_u20();
    auto tmp5 = tmp4 ^ neg_zero_vec;
    // erf(x) = sign(x) * (1 - r * t * exp(- x * x))
    auto tmp6 = t * tmp5;
    auto tmp7 = fmadd(tmp6, r, one_vec);
    return tmp7 ^ sign_mask;
  }
  Derived erfc() const {
    return map(std::erfc);
  }
  Derived erfinv() const {
    return map(torch::headeronly::calc_erfinv);
  }
  Derived exp() const {
    return map(std::exp);
  }
  Derived exp2() const {
    return map(std::exp2);
  }
  Derived expm1() const {
    return map(std::expm1);
  }
  // From Arm Optimized Routines:
  // https://github.com/ARM-software/optimized-routines/blob/master/math/aarch64/advsimd/expf.c
  Derived vexpq_f32_u20() const {
    // Use the regular exponential for special cases:
    // i.e. there's an input s.t. |input| > 87.3....
    const float32x4_t special_bound = vdupq_n_f32(0x1.5d5e2ap+6f);
    uint32x4_t cmp = vcagtq_f32(values, special_bound);
    if (vpaddd_u64(vreinterpretq_u64_u32(cmp)) != 0) {
      return derived().exp();
    }

    const float32x4_t inv_ln2 = vdupq_n_f32(0x1.715476p+0f);
    constexpr float ln2_hi = 0x1.62e4p-1f;
    constexpr float ln2_lo = 0x1.7f7d1cp-20f;
    constexpr float c0 = 0x1.0e4020p-7f;
    constexpr float c2 = 0x1.555e66p-3f;
    const float32x4_t ln2_c02 = {ln2_hi, ln2_lo, c0, c2};

    const uint32x4_t exponent_bias = vdupq_n_u32(0x3f800000);
    const float32x4_t c1 = vdupq_n_f32(0x1.573e2ep-5f);
    const float32x4_t c3 = vdupq_n_f32(0x1.fffdb6p-2f);
    const float32x4_t c4 = vdupq_n_f32(0x1.ffffecp-1f);

    /* exp(x) = 2^n (1 + poly(r)), with 1 + poly(r) in [1/sqrt(2),sqrt(2)]
      x = ln2*n + r, with r in [-ln2/2, ln2/2].  */

    float32x4_t n = vrndaq_f32(vmulq_f32(values, inv_ln2));
    float32x4_t r = vfmsq_laneq_f32(values, n, ln2_c02, 0);
    r = vfmsq_laneq_f32(r, n, ln2_c02, 1);
    uint32x4_t e = vshlq_n_u32(vreinterpretq_u32_s32(vcvtq_s32_f32(n)), 23);
    float32x4_t scale = vreinterpretq_f32_u32(vaddq_u32(e, exponent_bias));

    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t p = vfmaq_laneq_f32(c1, r, ln2_c02, 2);
    float32x4_t q = vfmaq_laneq_f32(c3, r, ln2_c02, 3);
    q = vfmaq_f32(q, p, r2);
    p = vmulq_f32(c4, r);
    float32x4_t poly = vfmaq_f32(p, q, r2);

    return vfmaq_f32(scale, poly, scale);
  }
  Derived exp_u20() const {
#if defined(CPU_CAPABILITY_SVE128)
    // special case to handle special inputs that are too large or too small
    // i.e. where there's at least one element x, s.t. |x| >= 87.3...
    svfloat32_t sve_values = neon_to_sve(values);
    svbool_t is_special_case =
        svacgt(svptrue_b32(), sve_values, 0x1.5d5e2ap+6f);
    if (svptest_any(svptrue_b32(), is_special_case)) {
      return derived().exp();
    }
    return sve_to_neon(exp_u20_fast_path(sve_values));
#else
    return vexpq_f32_u20();
#endif
  }
#if defined(CPU_CAPABILITY_SVE128)
  // SVE128 uses the ASIMD wrapper type, but can still reuse the SVE exp
  // helpers.
  Derived fexp_u20() const {
    return sve_to_neon(detail::fexp_u20(neon_to_sve(values)));
  }
#else
  Derived fexp_u20() const {
    // fast exponential intended for cases where outputs will be downcasted to
    // FP16 / BF16 (e.g. attention softmax). Accurate within 1 ULP for FP16
    // Accurate within 1 ULP for BF16 for inputs in [-87.683, 88.376] & clamps
    // inputs outside this range to 0 / inf. Implementation is similar to
    // exp_u20, but:
    // - uses a third degree polynomial approximation for exp(r) instead of a
    // fifth degree one, with coefficients re-tuned.
    // - does not split natural log (ln) into high / low parts
    // - clamps exp(x) to 0 for x < -87.346351f and inf for x > 88.3762589f

    const float32x4_t lower_bound = vdupq_n_f32(-0x1.5ebb82p+6f);
    const float32x4_t upper_bound = vdupq_n_f32(0x1.61814ap+6f);
    const float32x4_t inv_ln2 = vdupq_n_f32(0x1.715476p+0f);
    constexpr float ln2 = 0x1.62e43p-1f;
    constexpr float c2 = 0x1.5592ecp-3f;
    const float32x4_t c3 = vdupq_n_f32(0x1.017d34p-1f);
    const uint32x4_t lt_lower = vcltq_f32(values, lower_bound);
    const uint32x4_t gt_upper = vcgtq_f32(values, upper_bound);

    // exp(x) = 2^n (1 + exp(r))
    // r = x - n*ln2, with n = round(x/ln2)
    // exp(r) ~ poly(r) = r + r^2 * (c3 + c2 * r)

    // n = round(x / ln2), r = x - n*ln2
    float32x4_t n = vrndaq_f32(vmulq_f32(values, inv_ln2));
    float32x4_t r = vfmsq_n_f32(values, n, ln2);
    // e = n << 23
    uint32x4_t e = vshlq_n_u32(vreinterpretq_u32_s32(vcvtq_s32_f32(n)), 23);

    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t q = vfmaq_n_f32(c3, r, c2);
    float32x4_t s = vaddq_f32(vdupq_n_f32(1.0f), r);
    float32x4_t p = vfmaq_f32(s, q, r2);

    // 2^n * p
    float32x4_t y =
        vreinterpretq_f32_u32(vaddq_u32(vreinterpretq_u32_f32(p), e));

    y = vbslq_f32(lt_lower, vdupq_n_f32(0.0f), y);
    y = vbslq_f32(gt_upper, vdupq_n_f32(INFINITY), y);
    return y;
  }
#endif
  Derived fmod(const Derived& arg) const {
    return map2(arg, std::fmod);
  }
  Derived hypot(const Derived& arg) const {
    return map2(arg, std::hypot);
  }
  Derived i0() const {
    return map(torch::headeronly::calc_i0);
  }
  Derived i0e() const {
    return map(torch::headeronly::calc_i0e);
  }
  Derived digamma() const {
    return map(torch::headeronly::calc_digamma);
  }
  Derived igamma(const Derived& x) const {
    return map2(x, torch::headeronly::calc_igamma);
  }
  Derived igammac(const Derived& x) const {
    return map2(x, torch::headeronly::calc_igammac);
  }
  Derived log() const {
    return map(std::log);
  }
  Derived log10() const {
    return map(std::log10);
  }
  Derived log1p() const {
    return map(std::log1p);
  }
  Derived log2() const {
    return map(std::log2);
  }
  Derived nextafter(const Derived& arg) const {
    return map2(arg, std::nextafter);
  }
  Derived frac() const {
    return derived() - this->trunc();
  }
  Derived sin() const {
    return map(std::sin);
  }
  // Sleef sinhf/coshf overflow for large float inputs where std::sinh/cosh
  // return finite results, because Sleef uses float-range intermediates
  // internally while the scalar C library uses double precision.
  Derived sinh() const {
    return map(std::sinh);
  }
  Derived cos() const {
    return map(std::cos);
  }
  Derived cosh() const {
    return map(std::cosh);
  }
  Derived ceil() const {
    return map(torch::headeronly::native::ceil_impl);
  }
  Derived floor() const {
    return map(torch::headeronly::native::floor_impl);
  }
  Derived neg() const {
    return Derived(vnegq_f32(values));
  }
  Derived round() const {
    // We do not use std::round because we would like to round midway numbers to
    // the nearest even integer.
    return map(torch::headeronly::native::round_impl);
  }
  Derived tan() const {
    return map(std::tan);
  }
  Derived tanh() const {
    return map(std::tanh);
  }
  Derived trunc() const {
    return Derived(vrndq_f32(values));
  }
  Derived lgamma() const {
    return map(std::lgamma);
  }
  Derived sqrt() const {
    return Derived(vsqrtq_f32(values));
  }
  Derived reciprocal() const {
    return Derived(vdivq_f32(vdupq_n_f32(1.0f), values));
  }
  Derived rsqrt() const {
    return this->sqrt().reciprocal();
  }
  Derived pow(const Derived& arg) const {
    return map2(arg, std::pow);
  }
  Derived operator==(const Derived& other) const {
    return Derived(
        vreinterpretq_f32_u32(vceqq_f32(values, other.values)));
  }

  Derived operator!=(const Derived& other) const {
    float32x4_t r0 =
        vreinterpretq_f32_u32(vmvnq_u32(vceqq_f32(values, other.values)));
    return Derived(r0);
  }

  Derived operator<(const Derived& other) const {
    return Derived(
        vreinterpretq_f32_u32(vcltq_f32(values, other.values)));
  }

  Derived operator<=(const Derived& other) const {
    return Derived(
        vreinterpretq_f32_u32(vcleq_f32(values, other.values)));
  }

  Derived operator>(const Derived& other) const {
    return Derived(
        vreinterpretq_f32_u32(vcgtq_f32(values, other.values)));
  }

  Derived operator>=(const Derived& other) const {
    return Derived(
        vreinterpretq_f32_u32(vcgeq_f32(values, other.values)));
  }

  Derived eq(const Derived& other) const {
    return (derived() == other) & Derived(1.0f);
  }
  Derived ne(const Derived& other) const {
    return (derived() != other) & Derived(1.0f);
  }
  Derived gt(const Derived& other) const {
    return (derived() > other) & Derived(1.0f);
  }
  Derived ge(const Derived& other) const {
    return (derived() >= other) & Derived(1.0f);
  }
  Derived lt(const Derived& other) const {
    return (derived() < other) & Derived(1.0f);
  }
  Derived le(const Derived& other) const {
    return (derived() <= other) & Derived(1.0f);
  }

 private:
  const Derived& derived() const {
    return static_cast<const Derived&>(*this);
  }
};

} // namespace detail

template <>
class Vectorized<float> : public detail::NeonVectorizedBase<Vectorized<float>> {
  using Base = detail::NeonVectorizedBase<Vectorized<float>>;

 public:
  using Base::Base;
};

inline Vectorized<float> operator+(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>(vaddq_f32(a, b));
}

inline Vectorized<float> operator-(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>(vsubq_f32(a, b));
}

inline Vectorized<float> operator*(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>(vmulq_f32(a, b));
}

inline Vectorized<float> operator/(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>(vdivq_f32(a, b));
}

inline Vectorized<float> maximum(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>(vmaxq_f32(a, b));
}

// Implements the IEEE 754 201X `minimum` operation, which propagates NaN if
// either input is a NaN.
inline Vectorized<float> minimum(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>(vminq_f32(a, b));
}

inline Vectorized<float> clamp(
    const Vectorized<float>& a,
    const Vectorized<float>& min,
    const Vectorized<float>& max) {
  return minimum(max, maximum(min, a));
}

inline Vectorized<float> clamp_max(
    const Vectorized<float>& a,
    const Vectorized<float>& max) {
  return minimum(max, a);
}

inline Vectorized<float> clamp_min(
    const Vectorized<float>& a,
    const Vectorized<float>& min) {
  return maximum(min, a);
}

inline Vectorized<float> operator&(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>(vreinterpretq_f32_u32(
      vandq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b))));
}

inline Vectorized<float> operator|(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>(vreinterpretq_f32_u32(
      vorrq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b))));
}

inline Vectorized<float> operator^(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>(vreinterpretq_f32_u32(
      veorq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b))));
}

#if defined(__clang__) && defined(__ARM_FEATURE_SVE)

// Clang uses FMAD and FMLA interchangeably, depending on the result register

inline Vectorized<float> fmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return detail::sve_to_neon(svmad_f32_x(
      svptrue_b32(), detail::neon_to_sve(a), detail::neon_to_sve(b), detail::neon_to_sve(c)));
}

inline Vectorized<float> fnmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return detail::sve_to_neon(svmsb_f32_x(
      svptrue_b32(), detail::neon_to_sve(a), detail::neon_to_sve(b), detail::neon_to_sve(c)));
}

inline Vectorized<float> fmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return detail::sve_to_neon(svnmsb_f32_x(
      svptrue_b32(), detail::neon_to_sve(a), detail::neon_to_sve(b), detail::neon_to_sve(c)));
}

inline Vectorized<float> fnmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return detail::sve_to_neon(svnmad_f32_x(
      svptrue_b32(), detail::neon_to_sve(a), detail::neon_to_sve(b), detail::neon_to_sve(c)));
}

#else

inline Vectorized<float> fmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return Vectorized<float>(vfmaq_f32(c, a, b));
}

inline Vectorized<float> fnmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return Vectorized<float>(vfmsq_f32(c, a, b));
}

inline Vectorized<float> fmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return Vectorized<float>(vnegq_f32(vfmsq_f32(c, a, b)));
}

inline Vectorized<float> fnmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return Vectorized<float>(vnegq_f32(vfmaq_f32(c, a, b)));
}

#endif

} // namespace CPU_CAPABILITY
HIDDEN_NAMESPACE_END(torch, headeronly, vec)

#endif // defined(__aarch64__)

C10_DIAGNOSTIC_POP()
