#if defined(BENCHMARK_ATEN_VEC)
#include <ATen/cpu/vec/functional.h>
#include <ATen/cpu/vec/vec_convert.h>
using BenchBFloat16 = c10::BFloat16;
namespace bench_vec = at::vec;
#else
#include <torch/headeronly/cpu/vec/functional.h>
#include <torch/headeronly/cpu/vec/vec_convert.h>
using BenchBFloat16 = torch::headeronly::BFloat16;
namespace bench_vec = torch::headeronly::vec;
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <type_traits>
#include <vector>

template <typename T, bool Fused>
[[gnu::noinline]] void run_kernel(
    const T* a,
    const T* b,
    T* out,
    std::size_t count) {
  using Vec = bench_vec::Vectorized<T>;
  for (std::size_t i = 0; i < count; i += Vec::size()) {
    const auto x = Vec::loadu(a + i);
    const auto y = Vec::loadu(b + i);
    if constexpr (Fused) {
      bench_vec::fmadd(x, y, Vec(T{1})).store(out + i);
    } else {
      (x + y).store(out + i);
    }
  }
  // Keep each invocation and its stores observable to the compiler.
  asm volatile("" : : "r"(out) : "memory");
}

template <typename Kernel>
void time_kernel(const char* name, std::size_t count, Kernel kernel) {
  constexpr std::size_t elements_per_sample = 1 << 24;
  const std::size_t iterations = elements_per_sample / count;
  std::array<double, 50> samples{};
  for (double& sample : samples) {
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < iterations; ++i) {
      kernel();
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    sample = std::chrono::duration<double, std::nano>(elapsed).count() /
        (iterations * count);
  }
  std::sort(samples.begin(), samples.end());
  const double median = (samples[samples.size() / 2 - 1] + samples[samples.size() / 2]) / 2;
  std::cout << name << ',' << count << ',' << median << '\n';
}

template <typename T, bool Fused = false>
bool measure(const char* name, std::size_t count) {
  std::vector<T> a(count), b(count), out(count);
  for (std::size_t i = 0; i < count; ++i) {
    a[i] = static_cast<T>(i % 31);
    b[i] = static_cast<T>(i % 17);
  }

  run_kernel<T, Fused>(a.data(), b.data(), out.data(), count);
  for (std::size_t i = 0; i < count; ++i) {
    const T expected = Fused ? a[i] * b[i] + T{1} : a[i] + b[i];
    if (out[i] != expected) {
      std::cerr << name << " produced an incorrect result at " << i << '\n';
      return false;
    }
  }

  time_kernel(name, count, [&] {
    run_kernel<T, Fused>(a.data(), b.data(), out.data(), count);
  });
  return true;
}

template <typename To, typename From, int DstN, int SrcN>
[[gnu::noinline]] void run_conversion(
    const From* input,
    To* output,
    std::size_t count) {
  using Src = bench_vec::VectorizedN<From, SrcN>;
  constexpr auto width = Src::size();
  for (std::size_t i = 0; i < count; i += width) {
    bench_vec::convert<To, DstN, From, SrcN>(Src::loadu(input + i))
        .store(output + i, width);
  }
  asm volatile("" : : "r"(output) : "memory");
}

template <typename To, typename From, int DstN = 1, int SrcN = 1>
bool measure_conversion(const char* name, std::size_t count) {
  std::vector<From> input(count);
  std::vector<To> output(count);
  for (std::size_t i = 0; i < count; ++i) {
    const float value = std::is_same_v<To, uint8_t>
        ? static_cast<float>(i % 256) + 0.375f
        : static_cast<float>(static_cast<int>(i % 255) - 127) + 0.375f;
    input[i] = static_cast<From>(value);
  }
  auto kernel = [&] {
    run_conversion<To, From, DstN, SrcN>(input.data(), output.data(), count);
  };
  kernel();
  for (std::size_t i = 0; i < count; ++i) {
    if (output[i] != static_cast<To>(input[i])) {
      std::cerr << name << " produced an incorrect result at " << i << '\n';
      return false;
    }
  }
  time_kernel(name, count, kernel);
  return true;
}

[[gnu::noinline]] float run_sum(const float* input, std::size_t count) {
  return bench_vec::reduce_all<float>(
      [](auto a, auto b) { return a + b; }, input, count);
}

bool measure_sum(std::size_t count) {
  std::vector<float> input(count);
  for (std::size_t i = 0; i < count; ++i) {
    input[i] = static_cast<float>(i % 16);
  }
  if (run_sum(input.data(), count) !=
      std::accumulate(input.begin(), input.end(), 0.0f)) {
    std::cerr << "float_sum_tail produced an incorrect result\n";
    return false;
  }
  time_kernel("float_sum_tail", count, [&] {
    const float sum = run_sum(input.data(), count);
    asm volatile("" : : "g"(sum) : "memory");
  });
  return true;
}

int main() {
  std::cout << "operation,elements,median_ns_per_element\n";
  for (std::size_t count : {1024, 65536, 1048576}) {
    if (!measure<float>("float_add", count) ||
        !measure<float, true>("float_fmadd", count) ||
        !measure<int32_t>("int32_add", count) ||
        !measure_conversion<BenchBFloat16, float, 1, 2>("float_to_bf16", count) ||
        !measure_conversion<float, BenchBFloat16, 2, 1>("bf16_to_float", count) ||
        !measure_conversion<int8_t, float>("float_to_int8", count) ||
        !measure_conversion<uint8_t, float>("float_to_uint8", count) ||
        !measure_sum(count + 3)) {
      return 1;
    }
  }
}
