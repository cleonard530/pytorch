#include <gtest/gtest.h>

#include <torch/headeronly/cpu/vec/vec.h>

namespace torch {
namespace aot_inductor {

namespace vec = torch::headeronly::vec;

template <typename T>
concept HasHeaderOnlyVector = requires { typename vec::Vectorized<T>; };

static_assert(HasHeaderOnlyVector<int>);
#if defined(__VSX__) || defined(CPU_CAPABILITY_VSX) || \
    defined(CPU_CAPABILITY_ZVECTOR)
static_assert(HasHeaderOnlyVector<torch::headeronly::qint8>);
static_assert(HasHeaderOnlyVector<torch::headeronly::quint8>);
static_assert(HasHeaderOnlyVector<torch::headeronly::qint32>);
#else
static_assert(!HasHeaderOnlyVector<torch::headeronly::qint8>);
static_assert(!HasHeaderOnlyVector<torch::headeronly::quint8>);
static_assert(!HasHeaderOnlyVector<torch::headeronly::qint32>);
#endif

template <typename T>
void ExpectVecEqual(
    const vec::Vectorized<T>& expected,
    const vec::Vectorized<T>& actual) {
  using Vec = vec::Vectorized<T>;
  // Have to use std::vector for comparison because vec::Vectorized doesn't
  // support operator[] on aarch64
  std::vector<T> expected_data(Vec::size());
  std::vector<T> actual_data(Vec::size());

  expected.store(expected_data.data());
  actual.store(actual_data.data());

  for (int i = 0; i < Vec::size(); i++) {
    EXPECT_EQ(expected_data[i], actual_data[i]);
  }
}

TEST(TestVec, TestAdd) {
  using Vec = vec::Vectorized<int>;
  std::vector<int> a(1024, 1);
  std::vector<int> b(1024, 2);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec actual_vec = a_vec + b_vec;
  std::vector<int> expected(1024, 3);
  Vec expected_vec = Vec::loadu(expected.data());

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVec, TestMax) {
  using Vec = vec::Vectorized<int>;
  std::vector<int> a(1024, -1);
  std::vector<int> b(1024, 2);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec actual_vec = vec::maximum(a_vec, b_vec);
  Vec expected_vec = b_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVec, TestMin) {
  using Vec = vec::Vectorized<int>;
  std::vector<int> a(1024, -1);
  std::vector<int> b(1024, 2);
  Vec a_vec = Vec::loadu(a.data());
  Vec b_vec = Vec::loadu(b.data());
  Vec actual_vec = vec::minimum(a_vec, b_vec);
  Vec expected_vec = a_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVec, TestConvert) {
  std::vector<int> a(1024, -1);
  std::vector<float> b(1024, -1.0);
  vec::Vectorized<int> a_vec = vec::Vectorized<int>::loadu(a.data());
  vec::Vectorized<float> b_vec =
      vec::Vectorized<float>::loadu(b.data());
  auto actual_vec = vec::convert<float>(a_vec);
  auto expected_vec = b_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

TEST(TestVec, TestClampMin) {
  using Vec = vec::Vectorized<float>;
  std::vector<float> a(1024, -2.0);
  std::vector<float> min(1024, -1.0);
  Vec a_vec = Vec::loadu(a.data());
  Vec min_vec = Vec::loadu(min.data());
  Vec actual_vec = vec::clamp_min(a_vec, min_vec);
  Vec expected_vec = min_vec;

  ExpectVecEqual(expected_vec, actual_vec);
}

} // namespace aot_inductor
} // namespace torch
