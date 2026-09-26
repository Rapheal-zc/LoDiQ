#include "api.h"
#include "mxfp4.h"

extern "C" void lodiq_mxfp4_cutlass_matmul(
    const std::uint8_t* a, const std::uint8_t* b,
    int m, int n, int k, void* output,
    const std::uint8_t* sfa, const std::uint8_t* sfb,
    cudaStream_t stream) {
  matmul_host_mxfp4_bf16(
      reinterpret_cast<const cutlass::float_e2m1_t*>(a),
      reinterpret_cast<const cutlass::float_e2m1_t*>(b),
      m, n, k,
      reinterpret_cast<cutlass::bfloat16_t*>(output),
      reinterpret_cast<cutlass::bfloat16_t*>(output),
      reinterpret_cast<const cutlass::float_ue8m0_t*>(sfa),
      reinterpret_cast<const cutlass::float_ue8m0_t*>(sfb),
      1.0f,
      stream);
}
