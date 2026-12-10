#pragma once

#if defined(CPU_CAPABILITY_AVX512)
#include <torch/headeronly/cpu/vec/vec512/vec512.h>
#else
#include <torch/headeronly/cpu/vec/vec128/vec128.h>
#include <torch/headeronly/cpu/vec/vec256/vec256.h>
#endif

#include <torch/headeronly/cpu/vec/vec_impl.h>
