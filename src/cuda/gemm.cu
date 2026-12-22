#include "gemm.cuh"
#include <stdexcept>

#include <cuda_runtime.h>

namespace tensor_engine::cuda
{

__global__ void gemm_tiled_matmul_kernel(const float* a, const float* b, float* c, size_t m, size_t k_dim, size_t n)
{
    // Calculate row and col
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;

    // Define shared vars
    __shared__ float s_a[TILE_DIM][TILE_DIM];
    __shared__ float s_b[TILE_DIM][TILE_DIM];

    float sum = 0.0F;
    for (int t = 0; t < static_cast<unsigned int>((k_dim + TILE_DIM - 1) / TILE_DIM); ++t)
    {
        // Load element to s_a and s_b
        size_t a_row = row;
        size_t a_col = t * TILE_DIM + threadIdx.x;
        if (a_row < m && a_col < k_dim)
        {
            s_a[threadIdx.y][threadIdx.x] = a[a_row * k_dim + a_col];
        }
        else
        {
            s_a[threadIdx.y][threadIdx.x] = 0.0F;
        }
        size_t b_row = t * TILE_DIM + threadIdx.y;
        size_t b_col = col;
        if (b_row < k_dim && b_col < n)
        {
            s_b[threadIdx.y][threadIdx.x] = b[b_row * n + b_col];
        }
        else
        {
            s_b[threadIdx.y][threadIdx.x] = 0.0F;
        }
        __syncthreads();
        // Dot product each s_a to s_b
        for (int k = 0; k < TILE_DIM; ++k)
        {
            sum += s_a[threadIdx.y][k] * s_b[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < m && col < n)
    {
        c[row * n + col] = sum;
    }
}

__global__ void gemm_naive_matmul_kernel(const float* a, const float* b, float* c, size_t m, size_t k, size_t n)
{
    // Calculate row and col
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < m && col < n)
    {
        float sum = 0.0F;
        for (size_t i = 0; i < k; ++i) {
            sum += a[row * k + i] * b[i * n + col];
        }
        c[row * n + col] = sum;
    }

}

void launchTiledGemm(const float* a, const float* b, float* c, size_t m, size_t k, size_t n, cudaStream_t stream)
{
    dim3 block_dim(16, 16);
    dim3 grid_dim(
        static_cast<unsigned int>((n + block_dim.x - 1) / block_dim.x),
        static_cast<unsigned int>((m + block_dim.y - 1) / block_dim.y)
    );
    
    gemm_tiled_matmul_kernel<<<grid_dim, block_dim, 0, stream>>>(a, b, c, m, k, n);
}

} // namespace tensor_engine::cuda