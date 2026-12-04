#pragma once

#include <torch/headeronly/cpu/vec/vec128/vec128_reduced_precision_common_neon.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/NumericUtils.h>
#include <torch/headeronly/util/bit_cast.h>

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

// GCC does not properly optimize bf16 operators
#if defined(__ARM_FEATURE_BF16) && (__clang_major__ >= 19)
#define TORCH_HEADERONLY_NEON_BF16_ARITHMETIC_SUPPORTED() 1
#else
#define TORCH_HEADERONLY_NEON_BF16_ARITHMETIC_SUPPORTED() 0
#endif

// Unlike the float16_t family of types, bfloat16_t is not available
// when we're not targeting bfloat16 hardware support on some
// platforms (but not Mac, so we have to be careful not to shadow the
// definitions in case they are actually there!). (See
// https://godbolt.org/z/orv6e94n4 ) So, we need to handle it as
// uint16_t in that case.
#define TORCH_HEADERONLY_NEON_IMPLEMENT_AT_BF16_SHIM(vec_suffix)         \
  inline at_bfloat16x4_t at_vget_low_bf16(at_bfloat16x8_t a) {           \
    return vget_low_##vec_suffix(a);                                     \
  }                                                                      \
                                                                         \
  inline at_bfloat16x4_t at_vget_high_bf16(at_bfloat16x8_t a) {          \
    return vget_high_##vec_suffix(a);                                    \
  }                                                                      \
                                                                         \
  inline at_bfloat16x8_t at_vcombine_bf16(                               \
      at_bfloat16x4_t low, at_bfloat16x4_t high) {                       \
    return vcombine_##vec_suffix(low, high);                             \
  }                                                                      \
                                                                         \
  inline at_bfloat16x8_t at_vdupq_n_bf16(at_bfloat16_t value) {          \
    return vdupq_n_##vec_suffix(value);                                  \
  }                                                                      \
                                                                         \
  inline at_bfloat16x8_t at_vld1q_bf16(const at_bfloat16_t* ptr) {       \
    return vld1q_##vec_suffix(ptr);                                      \
  }                                                                      \
                                                                         \
  inline void at_vst1q_bf16(at_bfloat16_t* ptr, at_bfloat16x8_t value) { \
    vst1q_##vec_suffix(ptr, value);                                      \
  }                                                                      \
                                                                         \
  template <typename T>                                                  \
  inline at_bfloat16x8_t at_vreinterpretq_bf16_u16(T val) {              \
    if constexpr (std::is_same_v<at_bfloat16x8_t, uint16x8_t>) {         \
      return val;                                                        \
    } else {                                                             \
      return vreinterpretq_bf16_u16(val);                                \
    }                                                                    \
  }                                                                      \
  template <typename T>                                                  \
  inline at_bfloat16x4_t at_vreinterpret_bf16_u16(T val) {               \
    if constexpr (std::is_same_v<at_bfloat16x4_t, uint16x4_t>) {         \
      return val;                                                        \
    } else {                                                             \
      return vreinterpret_bf16_u16(val);                                 \
    }                                                                    \
  }                                                                      \
  template <typename T>                                                  \
  inline uint16x8_t at_vreinterpretq_u16_bf16(T val) {                   \
    if constexpr (std::is_same_v<at_bfloat16x8_t, uint16x8_t>) {         \
      return val;                                                        \
    } else {                                                             \
      return vreinterpretq_u16_bf16(val);                                \
    }                                                                    \
  }                                                                      \
  template <typename T>                                                  \
  inline uint16x4_t at_vreinterpret_u16_bf16(T val) {                    \
    if constexpr (std::is_same_v<at_bfloat16x4_t, uint16x4_t>) {         \
      return val;                                                        \
    } else {                                                             \
      return vreinterpret_u16_bf16(val);                                 \
    }                                                                    \
  }

#ifdef __ARM_FEATURE_BF16
using at_bfloat16x8_t = bfloat16x8_t;
using at_bfloat16x4_t = bfloat16x4_t;
using at_bfloat16_t = bfloat16_t;
TORCH_HEADERONLY_NEON_IMPLEMENT_AT_BF16_SHIM(bf16)
#define TORCH_HEADERONLY_NEON_AT_VSETQ_LANE_BF16 vsetq_lane_bf16
#define TORCH_HEADERONLY_NEON_AT_VGETQ_LANE_BF16 vgetq_lane_bf16
#else
using at_bfloat16x8_t = uint16x8_t;
using at_bfloat16x4_t = uint16x4_t;
using at_bfloat16_t = uint16_t;
TORCH_HEADERONLY_NEON_IMPLEMENT_AT_BF16_SHIM(u16)
#define TORCH_HEADERONLY_NEON_AT_VSETQ_LANE_BF16 vsetq_lane_u16
#define TORCH_HEADERONLY_NEON_AT_VGETQ_LANE_BF16 vgetq_lane_u16
#endif // __ARM_FEATURE_BF16

template <int index, bool mask_val>
struct BlendBFloat16Regs {
  static at_bfloat16x8_t impl(
      const at_bfloat16x8_t& a,
      const at_bfloat16x8_t& b,
      at_bfloat16x8_t& res);
};

template <int index>
struct BlendBFloat16Regs<index, true> {
  static at_bfloat16x8_t impl(
      const at_bfloat16x8_t& a,
      const at_bfloat16x8_t& b,
      at_bfloat16x8_t& res) {
    return TORCH_HEADERONLY_NEON_AT_VSETQ_LANE_BF16(
        TORCH_HEADERONLY_NEON_AT_VGETQ_LANE_BF16(b, index), res, index);
  }
};

template <int index>
struct BlendBFloat16Regs<index, false> {
  static at_bfloat16x8_t impl(
      const at_bfloat16x8_t& a,
      const at_bfloat16x8_t& b,
      at_bfloat16x8_t& res) {
    return TORCH_HEADERONLY_NEON_AT_VSETQ_LANE_BF16(
        TORCH_HEADERONLY_NEON_AT_VGETQ_LANE_BF16(a, index), res, index);
  }
};

template <typename Derived, typename FloatVec>
class
#if defined(__GNUC__) && !defined(_WIN32)
    __attribute__((visibility("default")))
#endif
    NeonVectorizedBF16Base : public Vectorized16<
                                 at_bfloat16x8_t,
                                 BFloat16,
                                 BlendBFloat16Regs,
                                 Derived,
                                 FloatVec> {
  using Base = Vectorized16<
      at_bfloat16x8_t,
      BFloat16,
      BlendBFloat16Regs,
      Derived,
      FloatVec>;
  friend Base;

 protected:
  using Base::values;

 public:
  using Base::size;
  using typename Base::value_type;

 private:
  Derived map2(
      const Derived& second,
      torch::headeronly::BFloat16 (*const f)(
          torch::headeronly::BFloat16,
          torch::headeronly::BFloat16)) const {
    alignas(16) torch::headeronly::BFloat16 tmp_first[size()];
    alignas(16) torch::headeronly::BFloat16 tmp_second[size()];
    store(tmp_first); // store this to tmp_first
    second.store(tmp_second);
    for (const auto i : torch::headeronly::irange(size())) {
      tmp_first[i] = f(tmp_first[i], tmp_second[i]);
    }
    return loadu(tmp_first);
  }

  static float32x4_t convert_f32_bf16(at_bfloat16x4_t bf16) {
#ifdef __ARM_FEATURE_BF16
    return vcvt_f32_bf16(bf16);
#else
    int32x4_t shift = vdupq_n_s32(16);
    return vreinterpretq_f32_u32(vshlq_u32(vmovl_u16(bf16), shift));
#endif // __ARM_FEATURE_BF16
  }

  static at_bfloat16x4_t convert_bf16_f32(const FloatVec& f32) {
#ifdef __ARM_FEATURE_BF16
    return vcvt_bf16_f32(f32);
#else
    static_assert(std::is_same_v<uint16x4_t, at_bfloat16x4_t>);
    uint32x4_t as_uint32 = vreinterpretq_u32_f32(f32);
    uint32x4_t rounding_bias = vaddq_u32(
        vandq_u32(vshrq_n_u32(as_uint32, 16), vdupq_n_u32(1)),
        vdupq_n_u32(0x7FFF));
    at_bfloat16x4_t rounded =
        vshrn_n_u32(vaddq_u32(as_uint32, rounding_bias), 16);
    const auto bf16_nan = vdup_n_u16(0x7FC0);
    return vbsl_u16(
        vmovn_u32(vreinterpretq_u32_f32(f32.isnan())), bf16_nan, rounded);
#endif // __ARM_FEATURE_BF16
  }

  Derived map_with_vec_float_method(FloatVec (FloatVec::*m)() const) const {
    float32x4_t v00 = convert_f32_bf16(at_vget_low_bf16(values));
    float32x4_t v01 = convert_f32_bf16(at_vget_high_bf16(values));
    FloatVec mv0 = (FloatVec(v00).*m)();
    FloatVec mv1 = (FloatVec(v01).*m)();
    at_bfloat16x4_t r00 = convert_bf16_f32(mv0);
    at_bfloat16x4_t r01 = convert_bf16_f32(mv1);
    return Derived(at_vcombine_bf16(r00, r01));
  }

  Derived map2_with_vec_float_method(
      const Derived& second,
      FloatVec (FloatVec::*m)(const FloatVec&) const) const {
    float32x4_t v00 = convert_f32_bf16(at_vget_low_bf16(values));
    float32x4_t v01 = convert_f32_bf16(at_vget_high_bf16(values));
    float32x4_t second_v00 = convert_f32_bf16(at_vget_low_bf16(second.values));
    float32x4_t second_v01 = convert_f32_bf16(at_vget_high_bf16(second.values));
    FloatVec mv0 = (FloatVec(v00).*m)(second_v00);
    FloatVec mv1 = (FloatVec(v01).*m)(second_v01);
    at_bfloat16x4_t r00 = convert_bf16_f32(mv0);
    at_bfloat16x4_t r01 = convert_bf16_f32(mv1);
    return Derived(at_vcombine_bf16(r00, r01));
  }

  Derived map2_bitmask_with_vec_float_method(
      const Derived& second,
      FloatVec (FloatVec::*m)(const FloatVec&) const) const {
    float32x4_t v00 = convert_f32_bf16(at_vget_low_bf16(values));
    float32x4_t v01 = convert_f32_bf16(at_vget_high_bf16(values));
    float32x4_t second_v00 = convert_f32_bf16(at_vget_low_bf16(second.values));
    float32x4_t second_v01 = convert_f32_bf16(at_vget_high_bf16(second.values));
    FloatVec mv0 = (FloatVec(v00).*m)(second_v00);
    FloatVec mv1 = (FloatVec(v01).*m)(second_v01);
    // Assume the operator returns a bitmask, not "real" floats, and
    // just narrow the bits. All-ones is a NaN and will get mangled by
    // conversion!
    at_bfloat16x4_t r00 =
        at_vreinterpret_bf16_u16(vmovn_u32(vreinterpretq_u32_f32(mv0)));
    at_bfloat16x4_t r01 =
        at_vreinterpret_bf16_u16(vmovn_u32(vreinterpretq_u32_f32(mv1)));
    return Derived(at_vcombine_bf16(r00, r01));
  }

 public:
  using Base::Base;

  NeonVectorizedBF16Base() = default;

// Workaround for GCC <= 13 miscompiling a constant bf16 broadcast: it lowers
// `vdupq_n_bf16((bf16)1.0f)` to `fmov v?.8h, 1.0e+0` (FP16 immediate, writes
// 0x3C00 per lane = ~0.00781 as bf16) instead of materializing 0x3F80.
// Fixed in gcc-14. A plain u16 reinterpret isn't enough -- gcc constant-tracks
// past `vreinterpretq_bf16_u16(vdupq_n_u16(..))` and rematerializes the buggy
// fmov at the use site -- so we additionally launder val.x through an asm
// barrier to make it opaque to the optimizer. Gated on __ARM_FEATURE_BF16
// since without it `at_vdupq_n_bf16` is a uint16x8_t broadcast (safe path).
#if __GNUC__ <= 13 && !defined(__clang__) && defined(__ARM_FEATURE_BF16)
  NeonVectorizedBF16Base(torch::headeronly::BFloat16 val) {
    uint16_t bits = val.x;
    asm volatile("" : "+r"(bits));
    values = at_vreinterpretq_bf16_u16(vdupq_n_u16(bits));
  }
#else
  NeonVectorizedBF16Base(torch::headeronly::BFloat16 val)
      : Base(at_vdupq_n_bf16(
            torch::headeronly::bit_cast<at_bfloat16_t>(val.x))) {}
#endif
  NeonVectorizedBF16Base(float val)
      : NeonVectorizedBF16Base(torch::headeronly::BFloat16(val)) {}
  NeonVectorizedBF16Base(
      value_type val0,
      value_type val1,
      value_type val2,
      value_type val3,
      value_type val4,
      value_type val5,
      value_type val6,
      value_type val7)
      : Base(at_bfloat16x8_t{
            torch::headeronly::bit_cast<at_bfloat16_t>(val0.x),
            torch::headeronly::bit_cast<at_bfloat16_t>(val1.x),
            torch::headeronly::bit_cast<at_bfloat16_t>(val2.x),
            torch::headeronly::bit_cast<at_bfloat16_t>(val3.x),
            torch::headeronly::bit_cast<at_bfloat16_t>(val4.x),
            torch::headeronly::bit_cast<at_bfloat16_t>(val5.x),
            torch::headeronly::bit_cast<at_bfloat16_t>(val6.x),
            torch::headeronly::bit_cast<at_bfloat16_t>(val7.x)}) {}

  static Derived blendv(
      const Derived& a,
      const Derived& b,
      const Derived& mask) {
    // NOTE: blendv has the same problems as it does for Half; see comments in
    // vec128_half_neon.h.
    Derived vec(mask.values);
    vec.values = at_vreinterpretq_bf16_u16(vbslq_u16(
        at_vreinterpretq_u16_bf16(vec.values),
        at_vreinterpretq_u16_bf16(b.values),
        at_vreinterpretq_u16_bf16(a.values)));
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

    Derived vec(at_vreinterpretq_bf16_u16(vbslq_u16(
        mask,
        at_vreinterpretq_u16_bf16(b.values),
        at_vreinterpretq_u16_bf16(a.values))));

    return vec;
  }
  static Derived loadu(const void* ptr, int64_t count = size()) {
    if (count == size()) {
      return at_vld1q_bf16(reinterpret_cast<const at_bfloat16_t*>(ptr));
    }
    alignas(16) at_bfloat16_t tmp_values[size()];
    std::memset(tmp_values, 0, sizeof(tmp_values));
    std::memcpy(
        tmp_values,
        reinterpret_cast<const at_bfloat16_t*>(ptr),
        std::min<int64_t>(count, size()) * sizeof(at_bfloat16_t));
    return at_vld1q_bf16(reinterpret_cast<const at_bfloat16_t*>(tmp_values));
  }
  void store(void* ptr, int64_t count = size()) const {
    if (count == size()) {
      at_vst1q_bf16(reinterpret_cast<at_bfloat16_t*>(ptr), values);
      return;
    } else {
      at_bfloat16_t tmp_values[size()];
      at_vst1q_bf16(reinterpret_cast<at_bfloat16_t*>(tmp_values), values);
      std::memcpy(
          ptr,
          tmp_values,
          std::min<int64_t>(count, size()) * sizeof(at_bfloat16_t));
    }
  }
  Derived isnan() const {
    // NOTE: we could make this faster by doing vectorized checks of
    // exponent/payload bits.
    alignas(16) torch::headeronly::BFloat16 tmp[size()];
    alignas(16) torch::headeronly::BFloat16 res[size()];
    store(tmp);
    for (const auto i : torch::headeronly::irange(size())) {
      if (torch::headeronly::_isnan(tmp[i])) {
        std::memset(
            static_cast<void*>(&res[i]),
            0xFF,
            sizeof(torch::headeronly::BFloat16));
      } else {
        std::memset(
            static_cast<void*>(&res[i]),
            0,
            sizeof(torch::headeronly::BFloat16));
      }
    }
    return loadu(res);
  }
  bool has_inf_nan() const {
    alignas(16) torch::headeronly::BFloat16 tmp[size()];
    store(tmp);
    for (const auto i : torch::headeronly::irange(size())) {
      if (torch::headeronly::_isnan(tmp[i]) ||
          torch::headeronly::_isinf(tmp[i])) {
        return true;
      }
    }
    return false;
  }
#define TORCH_HEADERONLY_NEON_DEFINE_UNARY_ELEMENTWISE_FUNC_VIA_FLOAT_METHOD( \
    name)                                                                     \
  Derived name() const {                                                      \
    return map_with_vec_float_method(&FloatVec::name);                        \
  }

#define TORCH_HEADERONLY_NEON_DEFINE_BINARY_COMPARISON_OPERATOR_VIA_FLOAT_METHOD( \
    name)                                                                         \
  Derived name(const Derived& other) const {                                      \
    return map2_bitmask_with_vec_float_method(other, &FloatVec::name);            \
  }

  Derived frac() const {
    return static_cast<const Derived&>(*this) - this->trunc();
  }
  TORCH_HEADERONLY_NEON_DEFINE_UNARY_ELEMENTWISE_FUNC_VIA_FLOAT_METHOD(trunc)
  TORCH_HEADERONLY_NEON_DEFINE_UNARY_ELEMENTWISE_FUNC_VIA_FLOAT_METHOD(sqrt)

#ifdef __ARM_FEATURE_BF16
  // Flip sign bit
  Derived neg() const {
    return vreinterpretq_bf16_s16(vreinterpretq_s16_bf16(values) ^ (-32768));
  }
  // Clearing the sign bit
  Derived abs() const {
    return vreinterpretq_bf16_u16(vreinterpretq_u16_bf16(values) & 0x7FFF);
  }
#else
  TORCH_HEADERONLY_NEON_DEFINE_UNARY_ELEMENTWISE_FUNC_VIA_FLOAT_METHOD(abs)
  TORCH_HEADERONLY_NEON_DEFINE_UNARY_ELEMENTWISE_FUNC_VIA_FLOAT_METHOD(neg)
#endif
  TORCH_HEADERONLY_NEON_DEFINE_UNARY_ELEMENTWISE_FUNC_VIA_FLOAT_METHOD(
      reciprocal)

// These functions are optimized on clang-21+
#if TORCH_HEADERONLY_NEON_BF16_ARITHMETIC_SUPPORTED() && (__clang_major__ >= 21)
  Derived operator==(const Derived& other) const {
    return values == other.values;
  }

  Derived operator!=(const Derived& other) const {
    return values != other.values;
  }

  Derived operator<(const Derived& other) const {
    return values < other.values;
  }

  Derived operator<=(const Derived& other) const {
    return values <= other.values;
  }

  Derived operator>(const Derived& other) const {
    return values > other.values;
  }

  Derived operator>=(const Derived& other) const {
    return values >= other.values;
  }
#else
  TORCH_HEADERONLY_NEON_DEFINE_BINARY_COMPARISON_OPERATOR_VIA_FLOAT_METHOD(
      operator==)
  TORCH_HEADERONLY_NEON_DEFINE_BINARY_COMPARISON_OPERATOR_VIA_FLOAT_METHOD(
      operator!=)
  TORCH_HEADERONLY_NEON_DEFINE_BINARY_COMPARISON_OPERATOR_VIA_FLOAT_METHOD(
      operator<)
  TORCH_HEADERONLY_NEON_DEFINE_BINARY_COMPARISON_OPERATOR_VIA_FLOAT_METHOD(
      operator<=)
  TORCH_HEADERONLY_NEON_DEFINE_BINARY_COMPARISON_OPERATOR_VIA_FLOAT_METHOD(
      operator>)
  TORCH_HEADERONLY_NEON_DEFINE_BINARY_COMPARISON_OPERATOR_VIA_FLOAT_METHOD(
      operator>=)
#endif

#undef TORCH_HEADERONLY_NEON_DEFINE_UNARY_ELEMENTWISE_FUNC_VIA_FLOAT_METHOD
#undef TORCH_HEADERONLY_NEON_DEFINE_BINARY_COMPARISON_OPERATOR_VIA_FLOAT_METHOD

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

  static std::tuple<FloatVec, FloatVec> convert_bfloat16_float(
      const Derived& a) {
    static_assert(Derived::size() == 2 * FloatVec::size());
    at_bfloat16x8_t x = a;
    float32x4_t x1 = convert_f32_bf16(at_vget_low_bf16(x));
    float32x4_t x2 = convert_f32_bf16(at_vget_high_bf16(x));
    return {FloatVec(x1), FloatVec(x2)};
  }

  static Derived convert_float_bfloat16(const FloatVec& a, const FloatVec& b) {
    static_assert(Derived::size() == 2 * FloatVec::size());
    at_bfloat16x4_t x1 = convert_bf16_f32(a);
    at_bfloat16x4_t x2 = convert_bf16_f32(b);
    return Derived(at_vcombine_bf16(x1, x2));
  }

  template <typename Op>
  static Derived binary_operator_via_float(
      Op op,
      const Derived& a,
      const Derived& b) {
    const auto [a_float_low, a_float_high] = convert_bfloat16_float(a);
    const auto [b_float_low, b_float_high] = convert_bfloat16_float(b);
    return convert_float_bfloat16(
        op(a_float_low, b_float_low), op(a_float_high, b_float_high));
  }

  static Derived add(const Derived& a, const Derived& b) {
#if TORCH_HEADERONLY_NEON_BF16_ARITHMETIC_SUPPORTED()
    bfloat16x8_t x = a;
    bfloat16x8_t y = b;
    return x + y;
#else
    return binary_operator_via_float(std::plus<FloatVec>(), a, b);
#endif
  }

  static Derived subtract(const Derived& a, const Derived& b) {
#if TORCH_HEADERONLY_NEON_BF16_ARITHMETIC_SUPPORTED()
    bfloat16x8_t x = a;
    bfloat16x8_t y = b;
    return x - y;
#else
    return binary_operator_via_float(std::minus<FloatVec>(), a, b);
#endif
  }

  static Derived multiply(const Derived& a, const Derived& b) {
#if TORCH_HEADERONLY_NEON_BF16_ARITHMETIC_SUPPORTED()
    bfloat16x8_t x = a;
    bfloat16x8_t y = b;
    return x * y;
#else
    return binary_operator_via_float(std::multiplies<FloatVec>(), a, b);
#endif
  }

  static Derived divide(const Derived& a, const Derived& b) {
#if TORCH_HEADERONLY_NEON_BF16_ARITHMETIC_SUPPORTED()
    bfloat16x8_t x = a;
    bfloat16x8_t y = b;
    return x / y;
#else
    return binary_operator_via_float(std::divides<FloatVec>(), a, b);
#endif
  }

  static Derived maximum_reduced(const Derived& a, const Derived& b) {
    return binary_operator_via_float(
        [](const FloatVec& x, const FloatVec& y) { return maximum(x, y); },
        a,
        b);
  }

  static Derived minimum_reduced(const Derived& a, const Derived& b) {
    return binary_operator_via_float(
        [](const FloatVec& x, const FloatVec& y) { return minimum(x, y); },
        a,
        b);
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
    return Derived(at_vreinterpretq_bf16_u16(
        vandq_u16(at_vreinterpretq_u16_bf16(a), at_vreinterpretq_u16_bf16(b))));
  }

  static Derived bit_or(const Derived& a, const Derived& b) {
    return Derived(at_vreinterpretq_bf16_u16(
        vorrq_u16(at_vreinterpretq_u16_bf16(a), at_vreinterpretq_u16_bf16(b))));
  }

  static Derived bit_xor(const Derived& a, const Derived& b) {
    return Derived(at_vreinterpretq_bf16_u16(
        veorq_u16(at_vreinterpretq_u16_bf16(a), at_vreinterpretq_u16_bf16(b))));
  }

  static Derived fmadd_reduced(
      const Derived& a,
      const Derived& b,
      const Derived& c) {
    // There is no FMA that accumulates into BF16, and BF16 arithmetic would
    // round the product: compute in float, where the product is exact (unless
    // it overflows or underflows).
    const auto [a_float_low, a_float_high] = convert_bfloat16_float(a);
    const auto [b_float_low, b_float_high] = convert_bfloat16_float(b);
    const auto [c_float_low, c_float_high] = convert_bfloat16_float(c);
    return convert_float_bfloat16(
        fmadd(a_float_low, b_float_low, c_float_low),
        fmadd(a_float_high, b_float_high, c_float_high));
  }
};

#undef TORCH_HEADERONLY_NEON_BF16_ARITHMETIC_SUPPORTED
#undef TORCH_HEADERONLY_NEON_IMPLEMENT_AT_BF16_SHIM
#undef TORCH_HEADERONLY_NEON_AT_VSETQ_LANE_BF16
#undef TORCH_HEADERONLY_NEON_AT_VGETQ_LANE_BF16

} // namespace detail

class VectorizedNeonBF16
    : public detail::
          NeonVectorizedBF16Base<VectorizedNeonBF16, VectorizedNeonF32> {
  using Base =
      detail::NeonVectorizedBF16Base<VectorizedNeonBF16, VectorizedNeonF32>;

 public:
  using Base::Base;
};

inline std::tuple<VectorizedNeonF32, VectorizedNeonF32> convert_bfloat16_float(
    const VectorizedNeonBF16& a) {
  return VectorizedNeonBF16::convert_bfloat16_float(a);
}

inline VectorizedNeonBF16 convert_float_bfloat16(
    const VectorizedNeonF32& a,
    const VectorizedNeonF32& b) {
  return VectorizedNeonBF16::convert_float_bfloat16(a, b);
}

inline VectorizedNeonBF16 operator+(
    const VectorizedNeonBF16& a,
    const VectorizedNeonBF16& b) {
  return VectorizedNeonBF16::add(a, b);
}

inline VectorizedNeonBF16 operator-(
    const VectorizedNeonBF16& a,
    const VectorizedNeonBF16& b) {
  return VectorizedNeonBF16::subtract(a, b);
}

inline VectorizedNeonBF16 operator*(
    const VectorizedNeonBF16& a,
    const VectorizedNeonBF16& b) {
  return VectorizedNeonBF16::multiply(a, b);
}

inline VectorizedNeonBF16 operator/(
    const VectorizedNeonBF16& a,
    const VectorizedNeonBF16& b) {
  return VectorizedNeonBF16::divide(a, b);
}

inline VectorizedNeonBF16 maximum(
    const VectorizedNeonBF16& a,
    const VectorizedNeonBF16& b) {
  return VectorizedNeonBF16::maximum_reduced(a, b);
}

inline VectorizedNeonBF16 minimum(
    const VectorizedNeonBF16& a,
    const VectorizedNeonBF16& b) {
  return VectorizedNeonBF16::minimum_reduced(a, b);
}

inline VectorizedNeonBF16 clamp(
    const VectorizedNeonBF16& a,
    const VectorizedNeonBF16& min,
    const VectorizedNeonBF16& max) {
  return VectorizedNeonBF16::clamp(a, min, max);
}

inline VectorizedNeonBF16 clamp_max(
    const VectorizedNeonBF16& a,
    const VectorizedNeonBF16& max) {
  return VectorizedNeonBF16::clamp_max(a, max);
}

inline VectorizedNeonBF16 clamp_min(
    const VectorizedNeonBF16& a,
    const VectorizedNeonBF16& min) {
  return VectorizedNeonBF16::clamp_min(a, min);
}

inline VectorizedNeonBF16 operator&(
    const VectorizedNeonBF16& a,
    const VectorizedNeonBF16& b) {
  return VectorizedNeonBF16::bit_and(a, b);
}

inline VectorizedNeonBF16 operator|(
    const VectorizedNeonBF16& a,
    const VectorizedNeonBF16& b) {
  return VectorizedNeonBF16::bit_or(a, b);
}

inline VectorizedNeonBF16 operator^(
    const VectorizedNeonBF16& a,
    const VectorizedNeonBF16& b) {
  return VectorizedNeonBF16::bit_xor(a, b);
}

inline VectorizedNeonBF16 fmadd(
    const VectorizedNeonBF16& a,
    const VectorizedNeonBF16& b,
    const VectorizedNeonBF16& c) {
  return VectorizedNeonBF16::fmadd_reduced(a, b, c);
}

} // namespace CPU_CAPABILITY
HIDDEN_NAMESPACE_END(torch, headeronly, vec)

#endif // !defined(C10_MOBILE) && defined(__aarch64__)
