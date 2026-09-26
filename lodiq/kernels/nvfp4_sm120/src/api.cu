/*
 * Copyright (c) 2026 LoDiQ authors
 * SPDX-License-Identifier: MIT
 */

#include "api.h"
#include "nvfp4.h"
#include "reorder.cuh"

extern "C" void lodiq_nvfp4_matmul(
    const std::uint8_t* a,
    const std::uint8_t* b,
    int m,
    int n,
    int k,
    void* output,
    const std::uint8_t* sfa,
    const std::uint8_t* sfb,
    const float* scale,
    cudaStream_t stream) {
  matmul_host_nvfp4_bf16(
      reinterpret_cast<const cutlass::float_e2m1_t*>(a),
      reinterpret_cast<const cutlass::float_e2m1_t*>(b), m, n, k,
      reinterpret_cast<cutlass::bfloat16_t*>(output),
      reinterpret_cast<cutlass::bfloat16_t*>(output),
      reinterpret_cast<const cutlass::float_ue4m3_t*>(sfa),
      reinterpret_cast<const cutlass::float_ue4m3_t*>(sfb), scale, stream);
}

extern "C" void lodiq_nvfp4_reorder_x(
    const void* input,
    int rows,
    int width,
    const std::int16_t* permutation,
    std::uint8_t* output,
    std::uint8_t* scales,
    int residual_features,
    cudaStream_t stream) {
  lodiq_launch_nvfp4_quantize_reorder(
      input, rows, width, permutation, output, scales, residual_features,
      nullptr, stream);
}

extern "C" void lodiq_nvfp4_compute_global_amax(
    const void* input,
    std::int64_t elements,
    float* maximum,
    cudaStream_t stream) {
  lodiq_launch_nvfp4_global_amax(input, elements, maximum, stream);
}

extern "C" void lodiq_nvfp4_reorder_x_scaled(
    const void* input,
    int rows,
    int width,
    const std::int16_t* permutation,
    const float* input_scale,
    std::uint8_t* output,
    std::uint8_t* scales,
    int residual_features,
    cudaStream_t stream) {
  lodiq_launch_nvfp4_quantize_reorder(
      input, rows, width, permutation, output, scales, residual_features,
      input_scale, stream);
}

extern "C" void lodiq_nvfp4_reorder_w(
    const void* input,
    int rows,
    int width,
    const std::int16_t* permutation,
    std::uint8_t* output,
    std::uint8_t* scales,
    int residual_features,
    cudaStream_t stream) {
  lodiq_launch_nvfp4_quantize_reorder(
      input, rows, width, permutation, output, scales, residual_features,
      nullptr, stream);
}
