#pragma once

#include <cstdint>
#include <cuda_runtime.h>

extern "C" void lodiq_mxfp4_cutlass_matmul(
    const std::uint8_t* a, const std::uint8_t* b,
    int m, int n, int k, void* output,
    const std::uint8_t* sfa, const std::uint8_t* sfb,
    cudaStream_t stream);

extern "C" void lodiq_mxfp4_cutlass_quantize_reorder(
    const void* input,
    const std::int32_t* permutation,
    int rows,
    int width,
    int residual_features,
    std::uint8_t* packed,
    std::uint8_t* blocked_scales,
    cudaStream_t stream);

extern "C" void lodiq_mxfp4_cutlass_quantize_reorder_groupwise(
    const void* input,
    const std::int32_t* permutation,
    int rows,
    int width,
    int residual_features,
    std::uint8_t* packed,
    std::uint8_t* blocked_scales,
    cudaStream_t stream);
