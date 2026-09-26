#pragma once

#include <cstdint>
#include <cuda_runtime.h>

extern "C" void lodiq_nvfp4_matmul(
    const std::uint8_t* a, const std::uint8_t* b,
    int m, int n, int k, void* output,
    const std::uint8_t* sfa, const std::uint8_t* sfb, const float* scale,
    cudaStream_t stream);

extern "C" void lodiq_nvfp4_reorder_x(
    const void* x, int rows, int kq, const std::int16_t* index,
    std::uint8_t* output, std::uint8_t* scales, int ke,
    cudaStream_t stream);

extern "C" void lodiq_nvfp4_compute_global_amax(
    const void* x, std::int64_t elements, float* maximum,
    cudaStream_t stream);

extern "C" void lodiq_nvfp4_reorder_x_scaled(
    const void* x, int rows, int kq, const std::int16_t* index,
    const float* input_scale,
    std::uint8_t* output, std::uint8_t* scales, int ke,
    cudaStream_t stream);

extern "C" void lodiq_nvfp4_reorder_w(
    const void* weight, int rows, int kq, const std::int16_t* index,
    std::uint8_t* output, std::uint8_t* scales, int ke,
    cudaStream_t stream);
