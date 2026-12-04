#pragma once

#include <ATen/cpu/vec/vec128/vec128_float_neon.h>
#include <torch/headeronly/cpu/vec/vec128/vec128_reduced_precision_common_neon.h>

#if !defined(C10_MOBILE) && defined(__aarch64__)
namespace at::vec {
inline namespace CPU_CAPABILITY {

template <
    typename VecT,
    typename ValueT,
    template <int, bool> typename BlendRegs,
    typename Derived>
using Vectorized16 = torch::headeronly::vec::detail::
    Vectorized16<VecT, ValueT, BlendRegs, Derived, Vectorized<float>>;

} // namespace CPU_CAPABILITY
} // namespace at::vec
#endif
