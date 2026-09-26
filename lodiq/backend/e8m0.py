import torch

E8M0_BIAS = 127
E8M0_EXP_MIN = -127
E8M0_EXP_MAX = 127


@torch.no_grad()
def decode_e8m0(scale_u8: torch.Tensor) -> torch.Tensor:
    """Convert E8M0-encoded exponents back to float32 scales."""

    exponent = scale_u8.to(torch.int32)
    nan_mask = exponent == 255
    exponent = exponent - E8M0_BIAS

    scale_fp32 = torch.pow(torch.tensor(2.0, dtype=torch.float32, device=scale_u8.device), exponent.to(torch.float32))
    if nan_mask.any(): scale_fp32 = torch.where(nan_mask, torch.full_like(scale_fp32, torch.nan), scale_fp32)
    return scale_fp32


@torch.no_grad()
def encode_e8m0(scale_fp32: torch.Tensor) -> torch.Tensor:
    """Encode float32 scales into E8M0 bytes: byte = ceil(log2(|x|)) + 127.

    Exact integer encoding via ``frexp``. For finite nonzero ``x = m * 2^e`` with
    ``|m| ∈ [0.5, 1.0)``, ``ceil(log2(x)) = e - (m == 0.5)`` — no transcendental, so
    no 1-ULP slip at power-of-two boundaries. Zero → byte 0, Inf → byte 254, NaN → byte 255.
    """
    scale = scale_fp32.to(torch.float32).abs()
    nan_mask = torch.isnan(scale)
    if nan_mask.any(): scale = torch.where(nan_mask, torch.ones_like(scale), scale)

    mantissa, exponent = torch.frexp(scale)
    ceil_log2 = exponent - (mantissa == 0.5).to(torch.int32)
    ceil_log2 = torch.where(scale == 0, torch.full_like(ceil_log2, E8M0_EXP_MIN), ceil_log2)
    ceil_log2 = torch.where(torch.isinf(scale), torch.full_like(ceil_log2, E8M0_EXP_MAX), ceil_log2)
    ceil_log2 = ceil_log2.clamp(E8M0_EXP_MIN, E8M0_EXP_MAX)

    encoded = (ceil_log2 + E8M0_BIAS).to(torch.uint8)
    if nan_mask.any(): encoded = torch.where(nan_mask, torch.full_like(encoded, 255), encoded)
    return encoded


def fp32_scales_to_e8m0(scales_fp32: torch.Tensor) -> torch.Tensor:
    """Convert pure-power-of-two fp32 scales to uint8 E8M0 bytes via a bitcast.

    Safe only for inputs emitted by ``decode_e8m0(encode_e8m0(...))``: the mantissa bits
    are zero, so extracting the biased exponent field is bit-exact.
    """
    return (scales_fp32.contiguous().view(torch.int32) >> 23).to(torch.uint8)


def e8m0_to_fp32_scales(scales_u8: torch.Tensor) -> torch.Tensor:
    """Inverse of ``fp32_scales_to_e8m0``: uint8 E8M0 → fp32 power-of-two.

    Pure bitcast — ``2^(byte - 127)`` expressed as a directly-assembled fp32 bit pattern
    (sign=0, exponent=byte, mantissa=0). Valid for byte in [1, 254]; byte=0 maps to 0.0
    (instead of the true subnormal 2^-127, which rounds to zero in bf16 anyway), and
    byte=255 maps to NaN.
    """
    return (scales_u8.to(torch.int32) << 23).view(torch.float32)


__all__ = [
    "decode_e8m0",
    "encode_e8m0",
    "fp32_scales_to_e8m0",
    "e8m0_to_fp32_scales",
    "E8M0_BIAS",
    "E8M0_EXP_MIN",
    "E8M0_EXP_MAX",
]
