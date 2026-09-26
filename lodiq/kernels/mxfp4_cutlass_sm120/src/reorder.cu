/*
 * Copyright (c) 2026 LoDiQ authors
 * SPDX-License-Identifier: MIT
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace {

constexpr int kGroupSize = 32;
constexpr int kPairsPerGroup = kGroupSize / 2;
constexpr int kValuesPerThread = 16;

__device__ __forceinline__ std::uint8_t encode_scale(float amax) {
  amax = fmaxf(amax, 1e-12f);
  const int bits = __float_as_int(amax / 6.0f);
  const int biased_exp = (bits >> 23) & 0xff;
  const int has_mantissa = (bits & 0x7fffff) != 0;
  const int exponent = max(-127, min(127, biased_exp - 127 + has_mantissa));
  return static_cast<std::uint8_t>(exponent + 127);
}

__device__ __forceinline__ float decode_scale(std::uint8_t byte) {
  return __int_as_float(static_cast<int>(byte) << 23);
}

__device__ __forceinline__ std::uint8_t quantize_e2m1(float value, float scale) {
  const float scaled = fminf(fabsf(value / scale), 6.0f);
  // Match torch.bucketize(..., right=false): an exact midpoint remains in the
  // lower interval.
  const std::uint8_t magnitude = static_cast<std::uint8_t>(
      (scaled > 0.25f) + (scaled > 0.75f) + (scaled > 1.25f) +
      (scaled > 1.75f) + (scaled > 2.5f) + (scaled > 3.5f) + (scaled > 5.0f));
  const std::uint8_t sign = (value < 0.0f && magnitude != 0) ? 8 : 0;
  return magnitude | sign;
}

__device__ __forceinline__ float dequantize_e2m1(std::uint8_t code, float scale) {
  const int magnitude_code = code & 7;
  const float magnitude = magnitude_code <= 4 ? 0.5f * magnitude_code :
      (magnitude_code == 5 ? 3.0f : (magnitude_code == 6 ? 4.0f : 6.0f));
  return (code & 8 ? -magnitude : magnitude) * scale;
}

__device__ __forceinline__ std::size_t blocked_scale_offset(
    int row, int group, int groups_per_row) {
  const int group_blocks = (groups_per_row + 3) / 4;
  const int row_in_128 = row & 127;
  return static_cast<std::size_t>((row / 128) * group_blocks + group / 4) * 512 +
      (row_in_128 & 31) * 16 + (row_in_128 / 32) * 4 + (group & 3);
}

__global__ void quantize_reorder_mxfp4_groupwise_kernel(
    const __nv_bfloat16* input,
    const std::int32_t* permutation,
    std::uint8_t* packed,
    std::uint8_t* blocked_scales,
    int rows,
    int width,
    int residual_features) {
  const int row = blockIdx.x;
  const int group = blockIdx.y;
  const int lane = threadIdx.x;
  if (row >= rows || group >= width / kGroupSize || lane >= kPairsPerGroup) return;

  const int logical_base = group * kGroupSize + lane * 2;
  const int source_even = permutation == nullptr ? logical_base : permutation[logical_base];
  const int source_odd = permutation == nullptr ? logical_base + 1 : permutation[logical_base + 1];
  const float x_even = __bfloat162float(input[row * width + source_even]);
  const float x_odd = __bfloat162float(input[row * width + source_odd]);

  __shared__ float reduction[kPairsPerGroup];
  reduction[lane] = fmaxf(fabsf(x_even), fabsf(x_odd));
  __syncthreads();
  for (int stride = kPairsPerGroup / 2; stride > 0; stride >>= 1) {
    if (lane < stride) reduction[lane] = fmaxf(reduction[lane], reduction[lane + stride]);
    __syncthreads();
  }
  const std::uint8_t scale_byte = encode_scale(reduction[0]);
  const float scale = decode_scale(scale_byte);
  const std::uint8_t code_even = quantize_e2m1(x_even, scale);
  const std::uint8_t code_odd = quantize_e2m1(x_odd, scale);

  const int split_group = (width - residual_features) / kGroupSize;
  const bool is_tail = group >= split_group;
  const int output_group = is_tail ? split_group + (group - split_group) * 2 : group;
  const int augmented_groups = (width + residual_features) / kGroupSize;
  packed[(row * augmented_groups + output_group) * kPairsPerGroup + lane] = code_even | (code_odd << 4);
  blocked_scales[blocked_scale_offset(row, output_group, augmented_groups)] = scale_byte;

  if (residual_features != 0 && is_tail) {
    // Match the Triton path: residuals are rounded to BF16 before their E8M0 quantization.
    const float residual_even = __bfloat162float(__float2bfloat16_rn(x_even - dequantize_e2m1(code_even, scale)));
    const float residual_odd = __bfloat162float(__float2bfloat16_rn(x_odd - dequantize_e2m1(code_odd, scale)));
    reduction[lane] = fmaxf(fabsf(residual_even), fabsf(residual_odd));
    __syncthreads();
    for (int stride = kPairsPerGroup / 2; stride > 0; stride >>= 1) {
      if (lane < stride) reduction[lane] = fmaxf(reduction[lane], reduction[lane + stride]);
      __syncthreads();
    }
    const std::uint8_t residual_scale_byte = encode_scale(reduction[0]);
    const float residual_scale = decode_scale(residual_scale_byte);
    const std::uint8_t residual_even_code = quantize_e2m1(residual_even, residual_scale);
    const std::uint8_t residual_odd_code = quantize_e2m1(residual_odd, residual_scale);
    packed[(row * augmented_groups + output_group + 1) * kPairsPerGroup + lane] =
        residual_even_code | (residual_odd_code << 4);
    blocked_scales[blocked_scale_offset(row, output_group + 1, augmented_groups)] = residual_scale_byte;
  }
}

__global__ void quantize_reorder_mxfp4_rowwise_kernel(
    const __nv_bfloat16* input,
    const std::int32_t* permutation,
    std::uint8_t* packed,
    std::uint8_t* blocked_scales,
    int rows,
    int width,
    int residual_features) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= rows) return;

  // Load the full row coalescently once. Reordering then gathers from shared
  // memory instead of issuing scattered global-memory reads for every group.
  extern __shared__ __nv_bfloat16 row_values[];
#pragma unroll
  for (int i = 0; i < kValuesPerThread; ++i) {
    const int offset = tid + i * blockDim.x;
    row_values[offset] = input[row * width + offset];
  }
  __syncthreads();

  const int logical_base = tid * kValuesPerThread;
  float values[kValuesPerThread];
  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < kValuesPerThread; ++i) {
    const int logical = logical_base + i;
    const int source = permutation == nullptr ? logical : permutation[logical];
    values[i] = __bfloat162float(row_values[source]);
    local_max = fmaxf(local_max, fabsf(values[i]));
  }

  // Adjacent threads cover the two 16-value halves of one MXFP4 group.
  const unsigned int active = __activemask();
  const float group_max = fmaxf(local_max, __shfl_xor_sync(active, local_max, 1));
  const std::uint8_t scale_byte = encode_scale(group_max);
  const float scale = decode_scale(scale_byte);

  std::uint64_t primary_word = 0;
#pragma unroll
  for (int i = 0; i < kValuesPerThread; i += 2) {
    const std::uint8_t low = quantize_e2m1(values[i], scale);
    const std::uint8_t high = quantize_e2m1(values[i + 1], scale);
    const std::uint8_t byte = low | (high << 4);
    primary_word |= static_cast<std::uint64_t>(byte) << (4 * i);
  }

  const int group = tid / 2;
  const int group_half = tid & 1;
  const int split_group = (width - residual_features) / kGroupSize;
  const bool is_tail = group >= split_group;
  const int output_group = is_tail ? split_group + (group - split_group) * 2 : group;
  const int augmented_groups = (width + residual_features) / kGroupSize;
  const std::size_t output_offset =
      (static_cast<std::size_t>(row) * augmented_groups + output_group) * kPairsPerGroup +
      group_half * (kValuesPerThread / 2);
  *reinterpret_cast<std::uint64_t*>(packed + output_offset) = primary_word;
  if (group_half == 0) {
    blocked_scales[blocked_scale_offset(row, output_group, augmented_groups)] = scale_byte;
  }

  if (residual_features != 0 && is_tail) {
    float residual_max = 0.0f;
#pragma unroll
    for (int i = 0; i < kValuesPerThread; ++i) {
      const int shift = 4 * i;
      const std::uint8_t code = static_cast<std::uint8_t>((primary_word >> shift) & 0xf);
      values[i] = __bfloat162float(
          __float2bfloat16_rn(values[i] - dequantize_e2m1(code, scale)));
      residual_max = fmaxf(residual_max, fabsf(values[i]));
    }
    const float residual_group_max =
        fmaxf(residual_max, __shfl_xor_sync(active, residual_max, 1));
    const std::uint8_t residual_scale_byte = encode_scale(residual_group_max);
    const float residual_scale = decode_scale(residual_scale_byte);
    std::uint64_t residual_word = 0;
#pragma unroll
    for (int i = 0; i < kValuesPerThread; i += 2) {
      const std::uint8_t low = quantize_e2m1(values[i], residual_scale);
      const std::uint8_t high = quantize_e2m1(values[i + 1], residual_scale);
      const std::uint8_t byte = low | (high << 4);
      residual_word |= static_cast<std::uint64_t>(byte) << (4 * i);
    }
    *reinterpret_cast<std::uint64_t*>(
        packed + output_offset + kPairsPerGroup) = residual_word;
    if (group_half == 0) {
      blocked_scales[blocked_scale_offset(row, output_group + 1, augmented_groups)] =
          residual_scale_byte;
    }
  }
}

void launch_groupwise(
    const void* input,
    const std::int32_t* permutation,
    int rows,
    int width,
    int residual_features,
    std::uint8_t* packed,
    std::uint8_t* blocked_scales,
    cudaStream_t stream) {
  dim3 grid(rows, width / kGroupSize);
  quantize_reorder_mxfp4_groupwise_kernel<<<grid, kPairsPerGroup, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(input), permutation, packed, blocked_scales,
      rows, width, residual_features);
}

} // namespace

extern "C" void lodiq_mxfp4_cutlass_quantize_reorder(
    const void* input,
    const std::int32_t* permutation,
    int rows,
    int width,
    int residual_features,
    std::uint8_t* packed,
    std::uint8_t* blocked_scales,
    cudaStream_t stream) {
  if (width % kGroupSize || residual_features < 0 || residual_features > width || residual_features % kGroupSize) {
    throw std::runtime_error("MXFP4 fused quantize/reorder requires K and residual width divisible by 32");
  }
  const int threads = width / kValuesPerThread;
  if (threads <= 1024) {
    quantize_reorder_mxfp4_rowwise_kernel<<<rows, threads, width * sizeof(__nv_bfloat16), stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(input), permutation, packed, blocked_scales,
        rows, width, residual_features);
  } else {
    launch_groupwise(input, permutation, rows, width, residual_features, packed, blocked_scales, stream);
  }
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

extern "C" void lodiq_mxfp4_cutlass_quantize_reorder_groupwise(
    const void* input,
    const std::int32_t* permutation,
    int rows,
    int width,
    int residual_features,
    std::uint8_t* packed,
    std::uint8_t* blocked_scales,
    cudaStream_t stream) {
  if (width % kGroupSize || residual_features < 0 || residual_features > width || residual_features % kGroupSize) {
    throw std::runtime_error("MXFP4 fused quantize/reorder requires K and residual width divisible by 32");
  }
  launch_groupwise(input, permutation, rows, width, residual_features, packed, blocked_scales, stream);
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
