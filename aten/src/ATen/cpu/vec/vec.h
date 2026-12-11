#pragma once

#if defined(CPU_CAPABILITY_AVX512)
#include <torch/headeronly/cpu/vec/vec512/vec512.h>
#else
#include <torch/headeronly/cpu/vec/vec128/vec128.h>
#include <torch/headeronly/cpu/vec/vec256/vec256.h>
#endif

#include <torch/headeronly/cpu/vec/vec_impl.h>

HIDDEN_NAMESPACE_BEGIN(torch, headeronly, vec)
inline namespace CPU_CAPABILITY {

namespace detail {

template <typename T>
using SelectedVector =
#if defined(__s390x__)
    at::vec::Vectorized<T>;
#else
    at::vec::Vectorized<T, at::vec::use_headeronly_vector_mode<T>>;
#endif

// Custom math can supply vector method definitions from outside header-only.
template <typename T>
concept VectorScalar =
#if defined(AT_VEC_CUSTOM_MATH)
    false;
#else
    requires { requires SelectedVector<T>::headeronly_vector_tag::value; };
#endif

} // namespace detail

// ATen supplies additional specializations that are outside this API.
template <detail::VectorScalar T>
using Vectorized = detail::SelectedVector<T>;

template <detail::VectorScalar T, int N>
  requires(!at::vec::use_headeronly_vector_mode<T>)
using VectorizedN = at::vec::VectorizedN<T, N>;

template <detail::VectorScalar T>
inline Vectorized<T> maximum(const Vectorized<T>& a, const Vectorized<T>& b) {
  return at::vec::maximum(a, b);
}

template <detail::VectorScalar T>
inline Vectorized<T> minimum(const Vectorized<T>& a, const Vectorized<T>& b) {
  return at::vec::minimum(a, b);
}

template <detail::VectorScalar T>
  requires(!at::vec::use_headeronly_vector_mode<T>)
inline Vectorized<T> clamp_min(const Vectorized<T>& a, const Vectorized<T>& b) {
  return at::vec::clamp_min(a, b);
}

template <detail::VectorScalar To, detail::VectorScalar From>
  requires(!at::vec::use_headeronly_vector_mode<To> &&
           !at::vec::use_headeronly_vector_mode<From>)
inline Vectorized<To> convert(const Vectorized<From>& src) {
  return at::vec::convert<To>(src);
}

} // namespace CPU_CAPABILITY
HIDDEN_NAMESPACE_END(torch, headeronly, vec)
