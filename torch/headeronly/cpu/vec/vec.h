#pragma once

#if defined(CPU_CAPABILITY_AVX512)
#include <torch/headeronly/cpu/vec/vec512/vec512.h>
#else
#include <torch/headeronly/cpu/vec/vec128/vec128.h>
#include <torch/headeronly/cpu/vec/vec256/vec256.h>
#endif

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

inline Vectorized<bool> convert_to_bool(Vectorized<int8_t> x) {
  __at_align__ bool buffer[x.size()];
  x.ne(Vectorized<int8_t>(0)).store(buffer);

  Vectorized<bool> ret;
  static_assert(x.size() == ret.size());
  std::memcpy(ret, buffer, ret.size() * sizeof(bool));
  return ret;
}

template <>
inline Vectorized<bool> Vectorized<bool>::loadu(const void* ptr) {
  // See NOTE [Loading boolean values]
  return convert_to_bool(Vectorized<int8_t>::loadu(ptr));
}

template <>
inline Vectorized<bool> Vectorized<bool>::loadu(
    const void* ptr,
    int64_t count) {
  // See NOTE [Loading boolean values]
  return convert_to_bool(Vectorized<int8_t>::loadu(ptr, count));
}

template <typename VT>
struct VecHoldType {
  using hold_type = typename VT::value_type;
};

template <>
struct VecHoldType<Vectorized<torch::headeronly::BFloat16>> {
  using hold_type = torch::headeronly::BFloat16;
};

template <>
struct VecHoldType<Vectorized<torch::headeronly::Half>> {
  using hold_type = torch::headeronly::Half;
};

template <typename VT>
using vechold_type = typename VecHoldType<VT>::hold_type;

} // namespace CPU_CAPABILITY
} // namespace at::vec

HIDDEN_NAMESPACE_BEGIN(torch, headeronly, vec)
inline namespace CPU_CAPABILITY {

namespace detail {

// Custom math can supply vector method definitions from outside header-only.
template <typename T>
concept VectorScalar =
#if defined(AT_VEC_CUSTOM_MATH)
    false;
#else
    requires { requires ::at::vec::Vectorized<T>::headeronly_vector_tag::value; };
#endif

} // namespace detail

// ATen supplies additional specializations that are outside this API.
template <detail::VectorScalar T>
using Vectorized = ::at::vec::Vectorized<T>;

template <detail::VectorScalar T, int N>
using VectorizedN = ::at::vec::VectorizedN<T, N>;

template <detail::VectorScalar T>
inline Vectorized<T> maximum(const Vectorized<T>& a, const Vectorized<T>& b) {
  return ::at::vec::maximum(a, b);
}

template <detail::VectorScalar T>
inline Vectorized<T> minimum(const Vectorized<T>& a, const Vectorized<T>& b) {
  return ::at::vec::minimum(a, b);
}

template <detail::VectorScalar T>
inline Vectorized<T> clamp_min(const Vectorized<T>& a, const Vectorized<T>& b) {
  return ::at::vec::clamp_min(a, b);
}

template <detail::VectorScalar To, detail::VectorScalar From>
inline Vectorized<To> convert(const Vectorized<From>& src) {
  return ::at::vec::convert<To>(src);
}

} // namespace CPU_CAPABILITY
HIDDEN_NAMESPACE_END(torch, headeronly, vec)
