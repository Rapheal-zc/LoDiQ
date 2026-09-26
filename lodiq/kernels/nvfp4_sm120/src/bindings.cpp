/*
 * Copyright (c) 2026 LoDiQ authors
 * SPDX-License-Identifier: MIT
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include "api.h"

namespace {

int scale_buffer_bytes(int rows, int k) {
    const int padded_rows = ((rows + 127) / 128) * 128;
    const int groups = k / 16;
    const int padded_groups = ((groups + 3) / 4) * 4;
    return padded_rows * padded_groups;
}

constexpr std::uint8_t kE4M3One = 0x38;

void check_reorder_inputs(const torch::Tensor& input, const torch::Tensor& index, int ke) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.scalar_type() == torch::kBFloat16,
                "input must be contiguous CUDA BF16");
    TORCH_CHECK(index.is_cuda() && index.is_contiguous() && index.scalar_type() == torch::kInt16,
                "reorder_index must be contiguous CUDA int16");
    TORCH_CHECK(input.size(1) % 16 == 0 && ke % 16 == 0, "NVFP4 widths must be multiples of 16");
}

}

torch::Tensor matmul(
    const torch::Tensor& a, const torch::Tensor& b,
    const torch::Tensor& sfa, const torch::Tensor& sfb, const torch::Tensor& scale) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && sfa.is_cuda() && sfb.is_cuda() && scale.is_cuda(), "NVFP4 tensors must be CUDA tensors");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && sfa.is_contiguous() && sfb.is_contiguous() && scale.is_contiguous(),
                "NVFP4 tensors must be contiguous");
    TORCH_CHECK(a.scalar_type() == torch::kUInt8 && b.scalar_type() == torch::kUInt8,
                "packed operands must be uint8");
    TORCH_CHECK(scale.scalar_type() == torch::kFloat32 && scale.numel() == 1,
                "output scale must be a CUDA float32 scalar");
    auto output = torch::empty({a.size(0), b.size(0)}, torch::TensorOptions().dtype(torch::kBFloat16).device(a.device()));
    lodiq_nvfp4_matmul(
        a.data_ptr<std::uint8_t>(), b.data_ptr<std::uint8_t>(),
        static_cast<int>(a.size(0)), static_cast<int>(b.size(0)), static_cast<int>(a.size(1) * 2),
        output.data_ptr(), sfa.data_ptr<std::uint8_t>(), sfb.data_ptr<std::uint8_t>(), scale.data_ptr<float>(),
        at::cuda::getCurrentCUDAStream(a.get_device()));
    return output;
}

std::tuple<torch::Tensor, torch::Tensor> reorder_quantize_x(
    const torch::Tensor& input, const torch::Tensor& reorder_index, int ke) {
    check_reorder_inputs(input, reorder_index, ke);
    const int rows = static_cast<int>(input.size(0));
    const int kq = static_cast<int>(input.size(1));
    auto options = torch::TensorOptions().dtype(torch::kUInt8).device(input.device());
    auto output = torch::empty({rows, (kq + ke) / 2}, options);
    auto scales = torch::full({scale_buffer_bytes(rows, kq + ke)}, kE4M3One, options);
    lodiq_nvfp4_reorder_x(input.data_ptr(), rows, kq, reorder_index.data_ptr<std::int16_t>(),
                          output.data_ptr<std::uint8_t>(), scales.data_ptr<std::uint8_t>(), ke,
                          at::cuda::getCurrentCUDAStream(input.get_device()));
    return {output, scales};
}

torch::Tensor compute_global_amax(const torch::Tensor& input) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.scalar_type() == torch::kBFloat16,
                "input must be contiguous CUDA BF16");
    auto maximum = torch::empty({}, torch::TensorOptions().dtype(torch::kFloat32).device(input.device()));
    lodiq_nvfp4_compute_global_amax(
        input.data_ptr(), input.numel(), maximum.data_ptr<float>(),
        at::cuda::getCurrentCUDAStream(input.get_device()));
    return maximum;
}

std::tuple<torch::Tensor, torch::Tensor> reorder_quantize_x_scaled(
    const torch::Tensor& input, const torch::Tensor& reorder_index, int ke,
    const torch::Tensor& input_scale) {
    check_reorder_inputs(input, reorder_index, ke);
    TORCH_CHECK(input_scale.is_cuda() && input_scale.is_contiguous() &&
                input_scale.scalar_type() == torch::kFloat32 && input_scale.numel() == 1,
                "input_scale must be a contiguous CUDA float32 scalar");
    const int rows = static_cast<int>(input.size(0));
    const int kq = static_cast<int>(input.size(1));
    auto options = torch::TensorOptions().dtype(torch::kUInt8).device(input.device());
    auto output = torch::empty({rows, (kq + ke) / 2}, options);
    auto scales = torch::full({scale_buffer_bytes(rows, kq + ke)}, kE4M3One, options);
    lodiq_nvfp4_reorder_x_scaled(
        input.data_ptr(), rows, kq, reorder_index.data_ptr<std::int16_t>(),
        input_scale.data_ptr<float>(), output.data_ptr<std::uint8_t>(),
        scales.data_ptr<std::uint8_t>(), ke,
        at::cuda::getCurrentCUDAStream(input.get_device()));
    return {output, scales};
}

std::tuple<torch::Tensor, torch::Tensor> quantize_x_scaled(
    const torch::Tensor& input, const torch::Tensor& input_scale) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() &&
                input.scalar_type() == torch::kBFloat16 && input.dim() == 2,
                "input must be contiguous 2D CUDA BF16");
    TORCH_CHECK(input.size(1) % 16 == 0, "NVFP4 width must be a multiple of 16");
    TORCH_CHECK(input_scale.is_cuda() && input_scale.is_contiguous() &&
                input_scale.scalar_type() == torch::kFloat32 && input_scale.numel() == 1,
                "input_scale must be a contiguous CUDA float32 scalar");
    const int rows = static_cast<int>(input.size(0));
    const int width = static_cast<int>(input.size(1));
    auto options = torch::TensorOptions().dtype(torch::kUInt8).device(input.device());
    auto output = torch::empty({rows, width / 2}, options);
    auto scales = torch::full({scale_buffer_bytes(rows, width)}, kE4M3One, options);
    lodiq_nvfp4_reorder_x_scaled(
        input.data_ptr(), rows, width, nullptr, input_scale.data_ptr<float>(),
        output.data_ptr<std::uint8_t>(), scales.data_ptr<std::uint8_t>(), 0,
        at::cuda::getCurrentCUDAStream(input.get_device()));
    return {output, scales};
}

std::tuple<torch::Tensor, torch::Tensor> reorder_quantize_w(
    const torch::Tensor& weight, const torch::Tensor& reorder_index, int ke) {
    check_reorder_inputs(weight, reorder_index, ke);
    const int rows = static_cast<int>(weight.size(0));
    const int kq = static_cast<int>(weight.size(1));
    auto options = torch::TensorOptions().dtype(torch::kUInt8).device(weight.device());
    auto output = torch::empty({rows, (kq + ke) / 2}, options);
    auto scales = torch::full({scale_buffer_bytes(rows, kq + ke)}, kE4M3One, options);
    lodiq_nvfp4_reorder_w(weight.data_ptr(), rows, kq, reorder_index.data_ptr<std::int16_t>(),
                          output.data_ptr<std::uint8_t>(), scales.data_ptr<std::uint8_t>(), ke,
                          at::cuda::getCurrentCUDAStream(weight.get_device()));
    return {output, scales};
}

bool supports_width(int width) {
    switch (width) {
        case 512: case 1408: case 2048: case 2816: case 3072: case 3584: case 4096: case 5120: case 6144:
        case 8192: case 11008: case 11264: case 12288: case 13824: case 14336: case 18944:
        case 25600:
            return true;
        default: return false;
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("matmul", &matmul, "SM120 block-scaled NVFP4 GEMM");
    module.def("compute_global_amax", &compute_global_amax, "NVFP4 per-tensor activation amax");
    module.def("reorder_quantize_x", &reorder_quantize_x, "Fused reorder and activation quantization");
    module.def("reorder_quantize_x_scaled", &reorder_quantize_x_scaled,
               "Fused normalization, reorder, and activation quantization");
    module.def("quantize_x_scaled", &quantize_x_scaled,
               "Fused normalization and activation quantization without reordering");
    module.def("reorder_quantize_w", &reorder_quantize_w, "Fused reorder and weight quantization");
    module.def("supports_width", &supports_width, "Whether a width has a compiled kernel instantiation");
}
