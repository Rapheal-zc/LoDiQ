/*
 * Copyright (c) 2026 LoDiQ authors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <cstdint>

#include <cuda_runtime.h>

// Correctness-first NVFP4 preprocessing used by the optional SM120 backend.
// The implementation follows the public NVFP4
// representation: E2M1 values, positive E4M3 block scales, and an FP32 tensor
// scale supplied by the caller.
void lodiq_launch_nvfp4_quantize_reorder(
    const void* input,
    int rows,
    int width,
    const std::int16_t* permutation,
    std::uint8_t* packed,
    std::uint8_t* blocked_scales,
    int residual_features,
    const float* input_scale,
    cudaStream_t stream);

void lodiq_launch_nvfp4_global_amax(
    const void* input,
    std::int64_t elements,
    float* maximum,
    cudaStream_t stream);
