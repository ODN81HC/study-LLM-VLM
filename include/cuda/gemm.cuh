#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace tensor_engine::cuda
{

constexpr int TILE_DIM = 16;

void launchTiledGemm(const float* a, const float* b, float* c, size_t m, size_t k, size_t n, cudaStream_t stream = nullptr);
}