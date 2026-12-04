#pragma once

#include <torch/headeronly/cpu/vec/vec128/vec128_reduced_precision_common_neon.h>
#include <torch/headeronly/util/Half.h>
#include <torch/headeronly/util/NumericUtils.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <tuple>
#include <type_traits>

#if !defined(C10_MOBILE) && defined(__aarch64__)

HIDDEN_NAMESPACE_BEGIN(torch, headeronly, vec)
inline namespace CPU_CAPABILITY {
namespace detail {

#ifdef __BIG_ENDIAN__
#error "Big endian is not supported."
#endif

template <int index, bool mask_val>
struct BlendHalfRegs {
  static float16x8_t impl(
      const float16x8_t& a,
      const float16x8_t& b,
      float16x8_t& res);
};

template <int index>
struct BlendHalfRegs<index, true> {
  static float16x8_t impl(
      const float16x8_t& a,
      const float16x8_t& b,
      float16x8_t& res) {
    return vsetq_lane_f16(vgetq_lane_f16(b, index), res, index);
  }
};

template <int index>
struct BlendHalfRegs<index, false> {
  static float16x8_t impl(
      const float16x8_t& a,
      const float16x8_t& b,
      float16x8_t& res) {
    return vsetq_lane_f16(vgetq_lane_f16(a, index), res, index);
  }
};

template <typename Derived, typename FloatVec>
class
#if defined(__GNUC__) && !defined(_WIN32)
    __attribute__((visibility("default")))
#endif
    NeonVectorizedF16Base
    : public Vectorized16<float16x8_t, Half, BlendHalfRegs, Derived, FloatVec> {
  using Base =
      Vectorized16<float16x8_t, Half, BlendHalfRegs, Derived, FloatVec>;
  friend Base;

 protected:
  using Base::values;

 public:
  using Base::size;
  using typename Base::value_type;

 private:
  // We use these private map functions to implement various methods
  Derived map_with_vec_float_method(FloatVec (FloatVec::*m)() const) const {
    float32x4_t v00 = vcvt_f32_f16(vget_low_f16(values));
    float32x4_t v01 = vcvt_f32_f16(vget_high_f16(values));
    FloatVec mv0 = (FloatVec(v00).*m)();
    FloatVec mv1 = (FloatVec(v01).*m)();
    float16x4_t r00 = vcvt_f16_f32(mv0);
    float16x4_t r01 = vcvt_f16_f32(mv1);
    return Derived(vcombine_f16(r00, r01));
  }

  Derived map2_with_vec_float_method(
      const Derived& second,
      FloatVec (FloatVec::*m)(const FloatVec&) const) const {
    float32x4_t v00 = vcvt_f32_f16(vget_low_f16(values));
    float32x4_t v01 = vcvt_f32_f16(vget_high_f16(values));
    float32x4_t second_v00 = vcvt_f32_f16(vget_low_f16(second.values));
    float32x4_t second_v01 = vcvt_f32_f16(vget_high_f16(second.values));
    FloatVec mv0 = (FloatVec(v00).*m)(FloatVec(second_v00));
    FloatVec mv1 = (FloatVec(v01).*m)(FloatVec(second_v01));
    float16x4_t r00 = vcvt_f16_f32(mv0);
    float16x4_t r01 = vcvt_f16_f32(mv1);

    // Pack result into Derived
    return Derived(vcombine_f16(r00, r01));
  }

  Derived map2_bitmask_with_vec_float_method(
      const Derived& second,
      FloatVec (FloatVec::*m)(const FloatVec&) const) const {
    float32x4_t v00 = vcvt_f32_f16(vget_low_f16(values));
    float32x4_t v01 = vcvt_f32_f16(vget_high_f16(values));
    float32x4_t second_v00 = vcvt_f32_f16(vget_low_f16(second.values));
    float32x4_t second_v01 = vcvt_f32_f16(vget_high_f16(second.values));
    FloatVec mv0 = (FloatVec(v00).*m)(FloatVec(second_v00));
    FloatVec mv1 = (FloatVec(v01).*m)(FloatVec(second_v01));
    // Assume the operator returns a bitmask, not "real" floats, and
    // just narrow the bits. All-ones is a NaN and will get mangled by
    // conversion!
    float16x4_t r00 =
        vreinterpret_f16_u16(vmovn_u32(vreinterpretq_u32_f32(mv0)));
    float16x4_t r01 =
        vreinterpret_f16_u16(vmovn_u32(vreinterpretq_u32_f32(mv1)));

    // Pack result into Derived
    return Derived(vcombine_f16(r00, r01));
  }

 public:
  using Base::Base;

  NeonVectorizedF16Base() = default;

  // A ctor that accepts torch::headeronly::Half is needed to fit interface with
  // vec_base.h A second constructor that takes float16_t is also included
  NeonVectorizedF16Base(torch::headeronly::Half val)
      : NeonVectorizedF16Base((float16_t)val) {}
  NeonVectorizedF16Base(float16_t val) : Base(vdupq_n_f16(val)) {}
  NeonVectorizedF16Base(
      value_type val0,
      value_type val1,
      value_type val2,
      value_type val3,
      value_type val4,
      value_type val5,
      value_type val6,
      value_type val7)
      : Base(float16x8_t{val0, val1, val2, val3, val4, val5, val6, val7}) {}

  static Derived blendv(
      const Derived& a,
      const Derived& b,
      const Derived& mask) {
    // Note: using blendv is very awkward because 0xFFFF is one of
    // many NaN's in FP16 It's unfortunate that the mask has type Half
    // (required from vec_base)

    // TODO
    // NB: This requires that each value, i.e., each uint value,
    // of the mask either all be zeros or all be 1s.
    // We perhaps need some kind of an assert?
    // But that will affect performance.

    // NOTE [vbslq_f16]: vbslq_f16 doesn't work on clang without
    // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC. vbslq_u16 generates the
    // same instruction anyway. see https://godbolt.org/z/cY4a55Y7P
    Derived vec(mask.values);
    vec.values = vreinterpretq_f16_u16(vbslq_u16(
        vreinterpretq_u16_f16(vec.values),
        vreinterpretq_u16_f16(b.values),
        vreinterpretq_u16_f16(a.values)));
    return vec;
  }
  static Derived set(
      const Derived& a,
      const Derived& b,
      int64_t count = size()) {
    uint16_t pre_mask[size()] = {0};
    for (int i = 0; i < count; i++) {
      pre_mask[i] = 0xFFFF;
    }
    uint16x8_t mask = vld1q_u16(pre_mask);

    // Using blendv is awkward because 0xFFFF is one of many NaN's in FP16
    // so we directly use vbslq_u16 instead. (See NOTE [vbslq_f16] above.)
    Derived vec(vreinterpretq_f16_u16(vbslq_u16(
        mask,
        vreinterpretq_u16_f16(b.values),
        vreinterpretq_u16_f16(a.values))));

    return vec;
  }
  static Derived loadu(const void* ptr, int64_t count = size()) {
    if (count == size()) {
      return vld1q_f16(reinterpret_cast<const float16_t*>(ptr));
    }
    // Zero tail past `count`.
    alignas(16) float16_t tmp_values[size()] = {};
    std::memcpy(
        tmp_values,
        reinterpret_cast<const float16_t*>(ptr),
        std::min<int64_t>(count, size()) * sizeof(float16_t));
    return vld1q_f16(reinterpret_cast<const float16_t*>(tmp_values));
  }
  void store(void* ptr, int64_t count = size()) const {
    if (count == size()) {
      vst1q_f16(reinterpret_cast<float16_t*>(ptr), values);
      return;
    } else {
      float16_t tmp_values[size()];
      vst1q_f16(reinterpret_cast<float16_t*>(tmp_values), values);
      std::memcpy(
          ptr,
          tmp_values,
          std::min<int64_t>(count, size()) * sizeof(float16_t));
    }
  }
  int zero_mask() const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    uint16x8_t is_zero_vec = vceqzq_f16(values);
    const int16x8_t shift = vcombine_s16(
        vcreate_s16(
            0x0 | (int64_t(0x1) << 16) | (int64_t(0x2) << 32) |
            (int64_t(0x3) << 48)),
        vcreate_s16(
            0x4 | (int64_t(0x5) << 16) | (int64_t(0x6) << 32) |
            (int64_t(0x7) << 48)));
    uint16x8_t bits_vec =
        vshlq_u16(vandq_u16(is_zero_vec, vdupq_n_u16(1)), shift);
    return vaddvq_u16(bits_vec);
#else // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    // use known working implementation.
    alignas(16) value_type tmp[size()];
    store(tmp);
    int mask = 0;
    for (int i = 0; i < size(); ++i) {
      if (tmp[i] == 0) {
        mask |= (1 << i);
      }
    }
    return mask;
#endif // __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
  }
  Derived isnan() const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return vreinterpretq_f16_u16(vmvnq_u16(vceqq_f16(values, values)));
#else
    // NOTE: we could make this faster by doing vectorized checks of
    // exponent/payload bits.
    alignas(16) torch::headeronly::Half tmp[size()];
    alignas(16) torch::headeronly::Half res[size()];
    store(tmp);
    for (const auto i : torch::headeronly::irange(size())) {
      if (torch::headeronly::_isnan(tmp[i])) {
        std::memset(
            static_cast<void*>(&res[i]), 0xFF, sizeof(torch::headeronly::Half));
      } else {
        std::memset(
            static_cast<void*>(&res[i]), 0, sizeof(torch::headeronly::Half));
      }
    }
    return loadu(res);
#endif
  }
  bool has_inf_nan() const {
    alignas(16) torch::headeronly::Half tmp[size()];
    store(tmp);
    for (const auto i : torch::headeronly::irange(size())) {
      if (torch::headeronly::_isnan(tmp[i]) ||
          torch::headeronly::_isinf(tmp[i])) {
        return true;
      }
    }
    return false;
  }
  Derived abs() const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vabsq_f16(values));
#else
    return map_with_vec_float_method(&FloatVec::abs);
#endif
  }
  Derived frac() const {
    return static_cast<const Derived&>(*this) - this->trunc();
  }
  Derived neg() const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vnegq_f16(values));
#else
    return map_with_vec_float_method(&FloatVec::neg);
#endif
  }
  Derived trunc() const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vrndq_f16(values));
#else
    return map_with_vec_float_method(&FloatVec::trunc);
#endif
  }
  Derived sqrt() const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vsqrtq_f16(values));
#else
    return map_with_vec_float_method(&FloatVec::sqrt);
#endif
  }
  Derived reciprocal() const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    auto ones = vdupq_n_f16(1.0f);
    return Derived(vdivq_f16(ones, values));
#else
    return map_with_vec_float_method(&FloatVec::reciprocal);
#endif
  }
  Derived operator==(const Derived& other) const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vreinterpretq_f16_u16(vceqq_f16(values, other.values)));
#else
    return map2_bitmask_with_vec_float_method(other, &FloatVec::operator==);
#endif
  }

  Derived operator!=(const Derived& other) const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(
        vreinterpretq_f16_u16(vmvnq_u16(vceqq_f16(values, other.values))));
#else
    return map2_bitmask_with_vec_float_method(other, &FloatVec::operator!=);
#endif
  }

  Derived operator<(const Derived& other) const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vreinterpretq_f16_u16(vcltq_f16(values, other.values)));
#else
    return map2_bitmask_with_vec_float_method(other, &FloatVec::operator<);
#endif
  }

  Derived operator<=(const Derived& other) const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vreinterpretq_f16_u16(vcleq_f16(values, other.values)));
#else
    return map2_bitmask_with_vec_float_method(other, &FloatVec::operator<=);
#endif
  }

  Derived operator>(const Derived& other) const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vreinterpretq_f16_u16(vcgtq_f16(values, other.values)));
#else
    return map2_bitmask_with_vec_float_method(other, &FloatVec::operator>);
#endif
  }

  Derived operator>=(const Derived& other) const {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vreinterpretq_f16_u16(vcgeq_f16(values, other.values)));
#else
    return map2_bitmask_with_vec_float_method(other, &FloatVec::operator>=);
#endif
  }

  Derived eq(const Derived& other) const {
    return (static_cast<const Derived&>(*this) == other) & Derived(1);
  }
  Derived ne(const Derived& other) const {
    return (static_cast<const Derived&>(*this) != other) & Derived(1);
  }
  Derived gt(const Derived& other) const {
    return (static_cast<const Derived&>(*this) > other) & Derived(1);
  }
  Derived ge(const Derived& other) const {
    return (static_cast<const Derived&>(*this) >= other) & Derived(1);
  }
  Derived lt(const Derived& other) const {
    return (static_cast<const Derived&>(*this) < other) & Derived(1);
  }
  Derived le(const Derived& other) const {
    return (static_cast<const Derived&>(*this) <= other) & Derived(1);
  }

  static std::tuple<FloatVec, FloatVec> convert_half_float(const Derived& a) {
    static_assert(Derived::size() == 2 * FloatVec::size());
    float16x8_t x = a;
    float32x4_t x1 = vcvt_f32_f16(vget_low_f16(x));
    float32x4_t x2 = vcvt_f32_f16(vget_high_f16(x));
    return {FloatVec(x1), FloatVec(x2)};
  }

  static Derived convert_float_half(const FloatVec& a, const FloatVec& b) {
    static_assert(Derived::size() == 2 * FloatVec::size());
    float32x4_t x = a;
    float32x4_t y = b;
    float16x4_t x1 = vcvt_f16_f32(x);
    float16x4_t x2 = vcvt_f16_f32(y);
    return Derived(vcombine_f16(x1, x2));
  }

  template <typename Op>
  static Derived binary_operator_via_float(
      Op op,
      const Derived& a,
      const Derived& b) {
    const auto [a_float_low, a_float_high] = convert_half_float(a);
    const auto [b_float_low, b_float_high] = convert_half_float(b);
    return convert_float_half(
        op(a_float_low, b_float_low), op(a_float_high, b_float_high));
  }

  static Derived add(const Derived& a, const Derived& b) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vaddq_f16(a, b));
#else
    return binary_operator_via_float(std::plus<FloatVec>(), a, b);
#endif
  }

  static Derived subtract(const Derived& a, const Derived& b) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vsubq_f16(a, b));
#else
    return binary_operator_via_float(std::minus<FloatVec>(), a, b);
#endif
  }

  static Derived multiply(const Derived& a, const Derived& b) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vmulq_f16(a, b));
#else
    return binary_operator_via_float(std::multiplies<FloatVec>(), a, b);
#endif
  }

  static Derived divide(const Derived& a, const Derived& b) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vdivq_f16(a, b));
#else
    return binary_operator_via_float(std::divides<FloatVec>(), a, b);
#endif
  }

  // Implements the IEEE 754 201X `maximum` operation, which propagates NaN if
  // either input is a NaN.

  static Derived maximum_reduced(const Derived& a, const Derived& b) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vmaxq_f16(a, b));
#else
    return binary_operator_via_float(
        [](const FloatVec& x, const FloatVec& y) { return maximum(x, y); },
        a,
        b);
#endif
  }

  // Implements the IEEE 754 201X `minimum` operation, which propagates NaN if
  // either input is a NaN.

  static Derived minimum_reduced(const Derived& a, const Derived& b) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vminq_f16(a, b));
#else
    return binary_operator_via_float(
        [](const FloatVec& x, const FloatVec& y) { return minimum(x, y); },
        a,
        b);
#endif
  }

  static Derived clamp(
      const Derived& a,
      const Derived& min,
      const Derived& max) {
    return minimum_reduced(max, maximum_reduced(min, a));
  }

  static Derived clamp_max(const Derived& a, const Derived& max) {
    return minimum_reduced(max, a);
  }

  static Derived clamp_min(const Derived& a, const Derived& min) {
    return maximum_reduced(min, a);
  }

  static Derived bit_and(const Derived& a, const Derived& b) {
    return Derived(vreinterpretq_f16_u16(
        vandq_u16(vreinterpretq_u16_f16(a), vreinterpretq_u16_f16(b))));
  }

  static Derived bit_or(const Derived& a, const Derived& b) {
    return Derived(vreinterpretq_f16_u16(
        vorrq_u16(vreinterpretq_u16_f16(a), vreinterpretq_u16_f16(b))));
  }

  static Derived bit_xor(const Derived& a, const Derived& b) {
    return Derived(vreinterpretq_f16_u16(
        veorq_u16(vreinterpretq_u16_f16(a), vreinterpretq_u16_f16(b))));
  }

  static Derived fmadd_reduced(
      const Derived& a,
      const Derived& b,
      const Derived& c) {
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    return Derived(vfmaq_f16(c, a, b));
#else
    // Compute in float, where the product is exact, rather than round the
    // product to Half before adding.
    const auto [a_float_low, a_float_high] = convert_half_float(a);
    const auto [b_float_low, b_float_high] = convert_half_float(b);
    const auto [c_float_low, c_float_high] = convert_half_float(c);
    return convert_float_half(
        fmadd(a_float_low, b_float_low, c_float_low),
        fmadd(a_float_high, b_float_high, c_float_high));
#endif
  }

// Without FP16 vector arithmetic, the generic fnmadd, fmsub and fnmsub call
// fmadd above.
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC

  static Derived fnmadd_reduced(
      const Derived& a,
      const Derived& b,
      const Derived& c) {
    return Derived(vfmsq_f16(c, a, b));
  }

  static Derived fmsub_reduced(
      const Derived& a,
      const Derived& b,
      const Derived& c) {
    return Derived(vnegq_f16(vfmsq_f16(c, a, b)));
  }

  static Derived fnmsub_reduced(
      const Derived& a,
      const Derived& b,
      const Derived& c) {
    return Derived(vnegq_f16(vfmaq_f16(c, a, b)));
  }

#endif
};

} // namespace detail

class VectorizedNeonF16
    : public detail::
          NeonVectorizedF16Base<VectorizedNeonF16, VectorizedNeonF32> {
  using Base =
      detail::NeonVectorizedF16Base<VectorizedNeonF16, VectorizedNeonF32>;

 public:
  using Base::Base;
};

inline std::tuple<VectorizedNeonF32, VectorizedNeonF32> convert_half_float(
    const VectorizedNeonF16& a) {
  return VectorizedNeonF16::convert_half_float(a);
}

inline VectorizedNeonF16 convert_float_half(
    const VectorizedNeonF32& a,
    const VectorizedNeonF32& b) {
  return VectorizedNeonF16::convert_float_half(a, b);
}

inline VectorizedNeonF16 operator+(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& b) {
  return VectorizedNeonF16::add(a, b);
}

inline VectorizedNeonF16 operator-(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& b) {
  return VectorizedNeonF16::subtract(a, b);
}

inline VectorizedNeonF16 operator*(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& b) {
  return VectorizedNeonF16::multiply(a, b);
}

inline VectorizedNeonF16 operator/(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& b) {
  return VectorizedNeonF16::divide(a, b);
}

// Implements the IEEE 754 201X `maximum` operation, which propagates NaN if
// either input is a NaN.

inline VectorizedNeonF16 maximum(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& b) {
  return VectorizedNeonF16::maximum_reduced(a, b);
}

// Implements the IEEE 754 201X `minimum` operation, which propagates NaN if
// either input is a NaN.

inline VectorizedNeonF16 minimum(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& b) {
  return VectorizedNeonF16::minimum_reduced(a, b);
}

inline VectorizedNeonF16 clamp(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& min,
    const VectorizedNeonF16& max) {
  return VectorizedNeonF16::clamp(a, min, max);
}

inline VectorizedNeonF16 clamp_max(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& max) {
  return VectorizedNeonF16::clamp_max(a, max);
}

inline VectorizedNeonF16 clamp_min(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& min) {
  return VectorizedNeonF16::clamp_min(a, min);
}

inline VectorizedNeonF16 operator&(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& b) {
  return VectorizedNeonF16::bit_and(a, b);
}

inline VectorizedNeonF16 operator|(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& b) {
  return VectorizedNeonF16::bit_or(a, b);
}

inline VectorizedNeonF16 operator^(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& b) {
  return VectorizedNeonF16::bit_xor(a, b);
}

inline VectorizedNeonF16 fmadd(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& b,
    const VectorizedNeonF16& c) {
  return VectorizedNeonF16::fmadd_reduced(a, b, c);
}

// Without FP16 vector arithmetic, the generic fnmadd, fmsub and fnmsub call
// fmadd above.
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC

inline VectorizedNeonF16 fnmadd(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& b,
    const VectorizedNeonF16& c) {
  return VectorizedNeonF16::fnmadd_reduced(a, b, c);
}

inline VectorizedNeonF16 fmsub(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& b,
    const VectorizedNeonF16& c) {
  return VectorizedNeonF16::fmsub_reduced(a, b, c);
}

inline VectorizedNeonF16 fnmsub(
    const VectorizedNeonF16& a,
    const VectorizedNeonF16& b,
    const VectorizedNeonF16& c) {
  return VectorizedNeonF16::fnmsub_reduced(a, b, c);
}

#endif

} // namespace CPU_CAPABILITY
HIDDEN_NAMESPACE_END(torch, headeronly, vec)

#endif // !defined(C10_MOBILE) && defined(__aarch64__)
