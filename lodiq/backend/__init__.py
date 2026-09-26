"""Self-contained 4-bit packing and portable reference kernels."""

from .types import E2M1_MAX, INT4_GROUP_SIZE, MXFP4_GROUP_SIZE, NVFP4_GROUP_SIZE
from .fp4 import (
    fp4_weight_group_dequant,
    fp4_weight_group_quant,
    mxfp4_act_dequant,
    mxfp4_act_quant,
    nvfp4_qdq_lastdim,
    nvfp4_weight_group_dequant,
    nvfp4_weight_group_quant,
)
from .int4 import (
    INT4QuantLinear,
    int4_act_dequant,
    int4_act_quant,
    int4_qdq_lastdim,
    int4_weight_group_dequant,
    int4_weight_group_quant,
    pack_signed_int4,
    unpack_signed_int4,
)

__all__ = [
    "E2M1_MAX",
    "INT4_GROUP_SIZE",
    "MXFP4_GROUP_SIZE",
    "NVFP4_GROUP_SIZE",
    "fp4_weight_group_dequant",
    "fp4_weight_group_quant",
    "mxfp4_act_dequant",
    "mxfp4_act_quant",
    "nvfp4_qdq_lastdim",
    "nvfp4_weight_group_dequant",
    "nvfp4_weight_group_quant",
    "INT4QuantLinear",
    "int4_act_dequant",
    "int4_act_quant",
    "int4_qdq_lastdim",
    "int4_weight_group_dequant",
    "int4_weight_group_quant",
    "pack_signed_int4",
    "unpack_signed_int4",
]
