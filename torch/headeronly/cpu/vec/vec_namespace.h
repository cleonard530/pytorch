#pragma once

#include <torch/headeronly/macros/Macros.h>

HIDDEN_NAMESPACE_BEGIN(at, vec)
HIDDEN_NAMESPACE_END(at, vec)

HIDDEN_NAMESPACE_BEGIN(torch, headeronly)
namespace vec = ::at::vec;
HIDDEN_NAMESPACE_END(torch, headeronly)
