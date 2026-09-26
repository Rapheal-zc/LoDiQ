#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include "api.h"

namespace {

int scale_buffer_bytes(int rows, int k) {
  const int padded_rows = ((rows + 127) / 128) * 128;
  const int padded_groups = (((k + 31) / 32 + 3) / 4) * 4;
  return padded_rows * padded_groups;
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor> quantize_reorder_impl(
    const torch::Tensor& input,
    const c10::optional<torch::Tensor>& permutation,
    int residual_features,
    bool groupwise) {
  TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.scalar_type() == torch::kBFloat16,
              "input must be contiguous CUDA BF16");
  TORCH_CHECK(input.dim() == 2 && input.size(1) % 32 == 0, "input must be 2D with K divisible by 32");
  const int rows = static_cast<int>(input.size(0));
  const int width = static_cast<int>(input.size(1));
  TORCH_CHECK(residual_features >= 0 && residual_features <= width && residual_features % 32 == 0,
              "residual_features must be in [0, K] and divisible by 32");
  const std::int32_t* permutation_ptr = nullptr;
  if (permutation.has_value()) {
    const auto& perm = *permutation;
    TORCH_CHECK(perm.is_cuda() && perm.is_contiguous() && perm.scalar_type() == torch::kInt &&
                perm.device() == input.device() && perm.dim() == 1 && perm.numel() == width,
                "permutation must be a same-device contiguous int32 vector of length K");
    permutation_ptr = perm.data_ptr<std::int32_t>();
  }
  const int augmented_width = width + residual_features;
  auto options = torch::TensorOptions().dtype(torch::kUInt8).device(input.device());
  auto packed = torch::empty({rows, augmented_width / 2}, options);
  // Predicated lanes in CUTLASS' TMA scale layout need a harmless initialized value.
  auto scales = torch::full({scale_buffer_bytes(rows, augmented_width)}, 127, options);
  if (groupwise) {
    lodiq_mxfp4_cutlass_quantize_reorder_groupwise(
        input.data_ptr(), permutation_ptr, rows, width, residual_features,
        packed.data_ptr<std::uint8_t>(), scales.data_ptr<std::uint8_t>(),
        at::cuda::getCurrentCUDAStream(input.get_device()));
  } else {
    lodiq_mxfp4_cutlass_quantize_reorder(
        input.data_ptr(), permutation_ptr, rows, width, residual_features,
        packed.data_ptr<std::uint8_t>(), scales.data_ptr<std::uint8_t>(),
        at::cuda::getCurrentCUDAStream(input.get_device()));
  }
  return {packed, scales};
}

std::tuple<torch::Tensor, torch::Tensor> quantize_reorder(
    const torch::Tensor& input,
    const c10::optional<torch::Tensor>& permutation,
    int residual_features) {
  return quantize_reorder_impl(input, permutation, residual_features, false);
}

std::tuple<torch::Tensor, torch::Tensor> quantize_reorder_groupwise(
    const torch::Tensor& input,
    const c10::optional<torch::Tensor>& permutation,
    int residual_features) {
  return quantize_reorder_impl(input, permutation, residual_features, true);
}

torch::Tensor matmul(
    const torch::Tensor& a, const torch::Tensor& b,
    const torch::Tensor& sfa, const torch::Tensor& sfb) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && sfa.is_cuda() && sfb.is_cuda(),
              "MXFP4 tensors must be CUDA tensors");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && sfa.is_contiguous() && sfb.is_contiguous(),
              "MXFP4 tensors must be contiguous");
  TORCH_CHECK(a.scalar_type() == torch::kUInt8 && b.scalar_type() == torch::kUInt8 &&
              sfa.scalar_type() == torch::kUInt8 && sfb.scalar_type() == torch::kUInt8,
              "packed operands and blocked scales must be uint8");
  TORCH_CHECK(a.device() == b.device() && a.device() == sfa.device() && a.device() == sfb.device(),
              "all MXFP4 tensors must be on the same device");
  const int m = static_cast<int>(a.size(0));
  const int n = static_cast<int>(b.size(0));
  const int k = static_cast<int>(a.size(1) * 2);
  TORCH_CHECK(b.size(1) == a.size(1), "packed operands must have the same K");
  TORCH_CHECK(k % 32 == 0, "MXFP4 K must be divisible by 32");
  TORCH_CHECK(sfa.numel() >= scale_buffer_bytes(m, k), "SFA blocked buffer is too small");
  TORCH_CHECK(sfb.numel() >= scale_buffer_bytes(n, k), "SFB blocked buffer is too small");
  auto output = torch::empty({m, n}, torch::TensorOptions().dtype(torch::kBFloat16).device(a.device()));
  lodiq_mxfp4_cutlass_matmul(
      a.data_ptr<std::uint8_t>(), b.data_ptr<std::uint8_t>(), m, n, k,
      output.data_ptr(), sfa.data_ptr<std::uint8_t>(), sfb.data_ptr<std::uint8_t>(),
      at::cuda::getCurrentCUDAStream(a.get_device()));
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("matmul", &matmul, "SM120 CUTLASS MXFP4 block-scaled GEMM");
  module.def("quantize", [](const torch::Tensor& input) { return quantize_reorder(input, c10::nullopt, 0); },
             "Fused MXFP4 activation quantization into CUTLASS scale layout");
  module.def("reorder_quantize", &quantize_reorder,
             "Fused MXFP4 gather, RC residual quantization, and CUTLASS scale-layout packing");
  module.def("reorder_quantize_groupwise", &quantize_reorder_groupwise,
             "Reference group-wise MXFP4 gather and quantization kernel");
}
