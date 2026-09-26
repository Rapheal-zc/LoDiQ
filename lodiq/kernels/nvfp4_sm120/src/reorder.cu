/*
 * Copyright (c) 2026 LoDiQ authors
 * SPDX-License-Identifier: MIT
 */

#include "reorder.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "cutlass/float8.h"

namespace {

constexpr int kGroupSize = 16;
constexpr int kPairsPerGroup = kGroupSize / 2;
constexpr float kE2M1Max = 6.0f;
constexpr float kE4M3Max = 448.0f;
constexpr float kE4M3MinPositive = 1.0f / 512.0f;

__device__ __forceinline__ std::uint8_t quantize_e2m1(float value, float scale) {
  const float scaled = fminf(fabsf(value / scale), kE2M1Max);
  // Round to nearest with ties to even, matching the PyTorch reference.
  const std::uint8_t magnitude = static_cast<std::uint8_t>(
      (scaled > 0.25f) + (scaled >= 0.75f) + (scaled > 1.25f) +
      (scaled >= 1.75f) + (scaled > 2.5f) + (scaled >= 3.5f) +
      (scaled > 5.0f));
  const std::uint8_t sign = (value < 0.0f && magnitude != 0) ? 8 : 0;
  return magnitude | sign;
}

__device__ __forceinline__ float dequantize_e2m1(std::uint8_t code, float scale) {
  const int magnitude_code = code & 7;
  const float magnitude = magnitude_code <= 4
      ? 0.5f * magnitude_code
      : (magnitude_code == 5 ? 3.0f : (magnitude_code == 6 ? 4.0f : 6.0f));
  return (code & 8 ? -magnitude : magnitude) * scale;
}

struct EncodedScale {
  std::uint8_t bits;
  float value;
};

__device__ __forceinline__ EncodedScale encode_e4m3_scale(float group_amax) {
  const float ideal = fminf(
      kE4M3Max, fmaxf(kE4M3MinPositive, group_amax / kE2M1Max));
  const cutlass::float_ue4m3_t encoded(ideal);
  return {static_cast<std::uint8_t>(encoded.raw()), static_cast<float>(encoded)};
}

__device__ __forceinline__ std::size_t blocked_scale_offset(
    int row, int group, int groups_per_row) {
  const int group_blocks = (groups_per_row + 3) / 4;
  const int row_in_tile = row & 127;
  return static_cast<std::size_t>((row / 128) * group_blocks + group / 4) * 512 +
      (row_in_tile & 31) * 16 + (row_in_tile / 32) * 4 + (group & 3);
}

__global__ void quantize_reorder_nvfp4_kernel(
    const __nv_bfloat16* input,
    const std::int16_t* permutation,
    std::uint8_t* packed,
    std::uint8_t* blocked_scales,
    int rows,
    int width,
    int residual_features,
    const float* input_scale) {
  const int row = blockIdx.x;
  const int group = blockIdx.y;
  const int lane = threadIdx.x;
  if (row >= rows || group >= width / kGroupSize || lane >= kPairsPerGroup) return;

  const int logical_base = group * kGroupSize + lane * 2;
  const int source_even = permutation == nullptr ? logical_base : permutation[logical_base];
  const int source_odd = permutation == nullptr ? logical_base + 1 : permutation[logical_base + 1];
  const float alpha = input_scale == nullptr ? 1.0f : fmaxf(*input_scale, 1.0e-8f);
  // Match the reference path, which rounds globally normalized values to BF16
  // before applying the per-block E4M3 scale.
  const float even = __bfloat162float(__float2bfloat16_rn(
      __bfloat162float(input[row * width + source_even]) / alpha));
  const float odd = __bfloat162float(__float2bfloat16_rn(
      __bfloat162float(input[row * width + source_odd]) / alpha));

  __shared__ float reduction[kPairsPerGroup];
  reduction[lane] = fmaxf(fabsf(even), fabsf(odd));
  __syncthreads();
  for (int stride = kPairsPerGroup / 2; stride > 0; stride >>= 1) {
    if (lane < stride) {
      reduction[lane] = fmaxf(reduction[lane], reduction[lane + stride]);
    }
    __syncthreads();
  }

  const EncodedScale primary_scale = encode_e4m3_scale(reduction[0]);
  const std::uint8_t even_code = quantize_e2m1(even, primary_scale.value);
  const std::uint8_t odd_code = quantize_e2m1(odd, primary_scale.value);

  const int split_group = (width - residual_features) / kGroupSize;
  const bool is_tail = group >= split_group;
  const int output_group = is_tail ? split_group + (group - split_group) * 2 : group;
  const int augmented_groups = (width + residual_features) / kGroupSize;
  packed[(row * augmented_groups + output_group) * kPairsPerGroup + lane] =
      even_code | (odd_code << 4);
  blocked_scales[blocked_scale_offset(row, output_group, augmented_groups)] =
      primary_scale.bits;

  if (residual_features != 0 && is_tail) {
    const float residual_even = __bfloat162float(__float2bfloat16_rn(
        even - dequantize_e2m1(even_code, primary_scale.value)));
    const float residual_odd = __bfloat162float(__float2bfloat16_rn(
        odd - dequantize_e2m1(odd_code, primary_scale.value)));
    reduction[lane] = fmaxf(fabsf(residual_even), fabsf(residual_odd));
    __syncthreads();
    for (int stride = kPairsPerGroup / 2; stride > 0; stride >>= 1) {
      if (lane < stride) {
        reduction[lane] = fmaxf(reduction[lane], reduction[lane + stride]);
      }
      __syncthreads();
    }
    const EncodedScale residual_scale = encode_e4m3_scale(reduction[0]);
    const std::uint8_t residual_even_code =
        quantize_e2m1(residual_even, residual_scale.value);
    const std::uint8_t residual_odd_code =
        quantize_e2m1(residual_odd, residual_scale.value);
    packed[(row * augmented_groups + output_group + 1) * kPairsPerGroup + lane] =
        residual_even_code | (residual_odd_code << 4);
    blocked_scales[blocked_scale_offset(row, output_group + 1, augmented_groups)] =
        residual_scale.bits;
  }
}

__global__ void global_amax_kernel(
    const __nv_bfloat16* input, std::int64_t elements, unsigned int* maximum) {
  float local_max = 0.0f;
  for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       index < elements;
       index += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
    local_max = fmaxf(local_max, fabsf(__bfloat162float(input[index])));
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, offset));
  }
  if ((threadIdx.x & 31) == 0) atomicMax(maximum, __float_as_uint(local_max));
}

}  // namespace

void lodiq_launch_nvfp4_quantize_reorder(
    const void* input,
    int rows,
    int width,
    const std::int16_t* permutation,
    std::uint8_t* packed,
    std::uint8_t* blocked_scales,
    int residual_features,
    const float* input_scale,
    cudaStream_t stream) {
  if (width % kGroupSize != 0 || residual_features < 0 ||
      residual_features > width || residual_features % kGroupSize != 0) {
    throw std::runtime_error(
        "NVFP4 fused quantize/reorder requires K and residual width divisible by 16");
  }
  dim3 grid(rows, width / kGroupSize);
  quantize_reorder_nvfp4_kernel<<<grid, kPairsPerGroup, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(input), permutation, packed,
      blocked_scales, rows, width, residual_features, input_scale);
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void lodiq_launch_nvfp4_global_amax(
    const void* input,
    std::int64_t elements,
    float* maximum,
    cudaStream_t stream) {
  const auto clear_status = cudaMemsetAsync(maximum, 0, sizeof(float), stream);
  if (clear_status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(clear_status));
  const int blocks = static_cast<int>(std::min<std::int64_t>(
      1024, (elements + 255) / 256));
  global_amax_kernel<<<std::max(blocks, 1), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(input), elements,
      reinterpret_cast<unsigned int*>(maximum));
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
