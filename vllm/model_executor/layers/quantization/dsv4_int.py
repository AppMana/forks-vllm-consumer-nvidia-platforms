# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4 AOT INT4/INT8 quantization for Ampere.

This runtime path is for checkpoints converted from the native DeepSeek V4
FP4/FP8 format:

* routed experts: MXFP4 -> signed INT4 W4A16, group size 32
* attention and shared experts: FP8 -> signed INT8 W8A16, 128x128 blocks

The conversion is intentionally ahead-of-time. Runtime code should only load
the packed tensors, repack routed experts for Marlin, and run regular BF16
linear math for the smaller INT8 blocks until a W8A16 linear kernel is wired in.
"""

from __future__ import annotations

import os
from typing import Any, Protocol

import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.logger import init_logger as _dsv4_init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import (
    FusedMoEMethodBase,
    RoutedExperts,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
    int4_w4a16_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization import (
    QuantizationMethods,
    register_quantization_config,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.allspark_utils import (
    ALLSPARK_AMPERE_M_CUBLAS_THRESHOLD,
    is_allspark_supported_device_capability,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_make_workspace_new,
    marlin_moe_permute_scales,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    INT4_DTYPE,
    QuantKey,
    kInt4Static32GroupScale,
    kInt8DynamicTokenSym,
)
from vllm.model_executor.parameter import (
    BlockQuantScaleParameter,
    ChannelQuantScaleParameter,
    ModelWeightParameter,
)
from vllm.model_executor.utils import replace_parameter, set_weight_attrs
from vllm.scalar_type import scalar_types
from vllm.transformers_utils.configs.dsv4.kernel_config import (
    DENSE_EXPERTS_INT8_ACTIVATION,
    ROLE_DENSE_EXPERTS_INT8_ACTIVATION,
    VLLM_CONFIG_KEY,
    activate_kernel_config,
    resolve_int_quant_kernel_config,
)
from vllm.utils.platform_utils import num_compute_units

_dsv4_logger = _dsv4_init_logger(__name__)
_DSV4_KERNEL_PATHS: dict = {}


def _dsv4_allspark_supported_device_capability(sm_version: int) -> bool:
    if sm_version in (120, 121):
        # The native kernel is faster for small-M decode. Large-M prefill uses
        # its cuBLAS fallback at the threshold below. Keep an explicit off
        # switch for diagnostics.
        return envs.VLLM_DSV4_ALLSPARK_SM12X
    return is_allspark_supported_device_capability(sm_version)


def _dsv4_allspark_cublas_m_threshold(sm_version: int) -> int:
    if sm_version in (120, 121):
        configured = envs.VLLM_DSV4_ALLSPARK_SM12X_CUBLAS_M_THRESHOLD
        if configured is not None:
            threshold = configured
            if threshold < 0:
                raise ValueError(
                    "VLLM_DSV4_ALLSPARK_SM12X_CUBLAS_M_THRESHOLD must be non-negative"
                )
            return threshold
    return ALLSPARK_AMPERE_M_CUBLAS_THRESHOLD


def _dsv4_log_path(path: str) -> None:
    _DSV4_KERNEL_PATHS[path] = _DSV4_KERNEL_PATHS.get(path, 0) + 1
    _dsv4_logger.info(
        "DSV4KERNEL dense path=%s running_counts=%s", path, _DSV4_KERNEL_PATHS
    )


def _has_int4_experts_int8_dense(config_groups: dict[str, Any]) -> bool:
    experts = config_groups.get("experts_w4a16", {})
    experts_weights = experts.get("weights", {})
    linears = config_groups.get("linears_w8a16", {})
    linear_weights = linears.get("weights", {})
    return (
        experts_weights.get("num_bits") == 4
        and experts_weights.get("type") == "int"
        and linear_weights.get("num_bits") == 8
        and linear_weights.get("type") == "int"
    )


_E2M1_VALUES = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=torch.float32,
)


def _unpack_int4_pairs(packed: torch.Tensor) -> torch.Tensor:
    """Unpack low/even, high/odd int4 byte pairs into uint8 nibbles."""
    u = packed.view(torch.uint8) if packed.dtype == torch.int8 else packed
    low = u & 0x0F
    high = (u >> 4) & 0x0F
    out_shape = list(u.shape)
    out_shape[-1] *= 2
    out = torch.empty(out_shape, dtype=torch.uint8, device=u.device)
    out[..., 0::2] = low
    out[..., 1::2] = high
    return out


def _pack_int4_pairs(unpacked: torch.Tensor) -> torch.Tensor:
    """Pack uint8 nibbles as low/even, high/odd byte pairs."""
    assert unpacked.shape[-1] % 2 == 0
    low = unpacked[..., 0::2]
    high = unpacked[..., 1::2]
    return ((high & 0x0F) << 4) | (low & 0x0F)


def _e2m1_nibble_to_fp32(nibble: torch.Tensor) -> torch.Tensor:
    sign_bit = (nibble >> 3) & 1
    magnitude = (nibble & 0x07).to(torch.long)
    sign = 1.0 - 2.0 * sign_bit.to(torch.float32)
    values = _E2M1_VALUES.to(nibble.device)
    mag = values[magnitude.reshape(-1)].reshape(magnitude.shape)
    return sign * mag


def _e8m0_to_fp32_scale(scale_e8m0: torch.Tensor) -> torch.Tensor:
    if scale_e8m0.dtype in (torch.float8_e8m0fnu, torch.int8):
        u = scale_e8m0.view(torch.uint8)
    elif scale_e8m0.dtype == torch.uint8:
        u = scale_e8m0
    else:
        raise TypeError(f"Unsupported e8m0 scale dtype: {scale_e8m0.dtype}")
    return torch.exp2(u.to(torch.float32) - 127.0)


def _block_scale_to_fp32(scale: torch.Tensor) -> torch.Tensor:
    """Convert a per-128x128-tile block scale to FP32, in either on-disk
    convention DeepSeek V4 checkpoints use.

    * MX-style UE8M0 (`float8_e8m0fnu`, or its raw int8/uint8 byte view):
      the stored byte IS a biased power-of-two exponent -> `exp2(byte-127)`.
      This is what `deepseek-ai/DeepSeek-V4-Flash`'s attention/dense FP8
      linears use.
    * classic per-tile float scale (`float32`, and by extension bf16/fp16
      if a caller narrows it): the stored value already IS the scale factor,
      used verbatim. This is what
      `deepseek-ai/DeepSeek-V4-Flash-Base` uses for the SAME tensor roles
      (attention/dense FP8 linears AND, unlike Flash, the routed experts).

    Both conventions decode to the same physical quantity (a per-tile FP32
    multiplier), so every `fp8-block -> {INT8,UINT8,INT4}` requant function
    below is source-format-agnostic once it goes through this helper.
    """
    if scale.dtype == torch.float8_e8m0fnu:
        return _e8m0_to_fp32_scale(scale)
    if scale.dtype in (torch.float32, torch.bfloat16, torch.float16):
        return scale.to(torch.float32)
    if scale.dtype in (torch.int8, torch.uint8):
        # A raw byte container with no float dtype attached is only ever
        # produced by the MX-style path in these checkpoints (classic tile
        # scales are always stored as an actual float dtype) so treat it as
        # E8M0. Callers with classic float scales must not narrow to a byte
        # dtype before calling this helper.
        return _e8m0_to_fp32_scale(scale)
    raise TypeError(f"unsupported block scale dtype: {scale.dtype}")


def _mxfp4_grouped_values(
    weight_packed: torch.Tensor, scale_e8m0: torch.Tensor
) -> torch.Tensor:
    """Dequantize an MXFP4 tensor exactly, grouped as [..., K // 32, 32]."""
    fp4 = _e2m1_nibble_to_fp32(_unpack_int4_pairs(weight_packed))
    scale = _e8m0_to_fp32_scale(scale_e8m0)
    if fp4.shape[-1] != scale.shape[-1] * 32:
        raise ValueError(
            f"weight last dim {fp4.shape[-1]} != scale groups {scale.shape[-1]} * 32"
        )
    return fp4.reshape(*fp4.shape[:-1], -1, 32) * scale.unsqueeze(-1)


def _search_group_scale(
    grouped: torch.Tensor,
    qmax: int,
    scale_mode: str,
    out_scale_dtype: torch.dtype,
) -> torch.Tensor:
    """Per-group scale for signed codes in [-qmax - 1, qmax].

    "absmax" maps each group's largest magnitude to qmax. "mse" searches 19
    divisors in [5/7 * qmax, 9.5/7 * qmax] (5.0..9.5 at 4 bits) and keeps the
    one with the smallest round-trip error, measured after rounding the scale
    to the stored dtype.
    """
    abs_max = grouped.abs().amax(dim=-1).clamp(min=torch.finfo(torch.float32).tiny)
    if scale_mode == "absmax":
        return abs_max / float(qmax)
    if scale_mode != "mse":
        raise ValueError(f"unsupported scale mode: {scale_mode}")
    best_scale = abs_max / float(qmax)
    best_err = None
    divisors = torch.linspace(
        5.0 * qmax / 7.0, 9.5 * qmax / 7.0, 19, device=grouped.device
    )
    for div in divisors:
        cand = (abs_max / div).to(out_scale_dtype).to(torch.float32)
        q = torch.round(grouped / cand.unsqueeze(-1)).clamp(-qmax - 1, qmax)
        err = (q * cand.unsqueeze(-1) - grouped).pow(2).sum(dim=-1)
        if best_err is None:
            best_err = err
            best_scale = cand
        else:
            mask = err < best_err
            best_err = torch.where(mask, err, best_err)
            best_scale = torch.where(mask, cand, best_scale)
    return best_scale.clamp(min=torch.finfo(torch.float32).tiny)


def requantize_mxfp4_to_int4_w4a16(
    weight_packed: torch.Tensor,
    scale_e8m0: torch.Tensor,
    *,
    scale_mode: str = "absmax7",
    out_scale_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor | int]:
    """Convert one MXFP4 tensor to INT4 W4A16 with group size 32."""
    nibble = _unpack_int4_pairs(weight_packed)
    fp4 = _e2m1_nibble_to_fp32(nibble)
    scale = _e8m0_to_fp32_scale(scale_e8m0)
    last_dim = fp4.shape[-1]
    if last_dim != scale.shape[-1] * 32:
        raise ValueError(
            f"weight last dim {last_dim} != scale groups {scale.shape[-1]} * 32"
        )

    grouped = fp4.reshape(*fp4.shape[:-1], -1, 32) * scale.unsqueeze(-1)
    if scale_mode == "absmax7":
        new_scale = _search_group_scale(grouped, 7, "absmax", out_scale_dtype)
    elif scale_mode == "absmax8":
        # MXFP4's largest magnitude is usually an outlier level (6.0).
        # Dividing by 8 sacrifices the positive +6 endpoint, but aligns the
        # common 1.5/3.0 levels better for signed INT4's -8..7 codebook.
        abs_max = grouped.abs().amax(dim=-1)
        new_scale = abs_max.clamp(min=torch.finfo(torch.float32).tiny) / 8.0
    elif scale_mode == "mse":
        # Per-group scale search minimizing round-trip MSE vs the dequantized
        # MXFP4 values: +5.5 to +6.1 dB SNR over absmax7 on real V4-Flash
        # shards; same layout and kernels.
        new_scale = _search_group_scale(grouped, 7, "mse", out_scale_dtype)
    else:
        raise ValueError(f"unsupported MXFP4->INT4 scale mode: {scale_mode}")

    int4_signed = torch.round(grouped / new_scale.unsqueeze(-1)).clamp(-8, 7)
    unsigned = (int4_signed + 8).to(torch.uint8)
    packed = _pack_int4_pairs(unsigned.reshape(*fp4.shape)).view(torch.int8)
    return {
        "qweight_packed": packed,
        "scales": new_scale.to(out_scale_dtype),
        "group_size": 32,
    }


def requantize_mxfp4_to_humming_uint(
    weight_packed: torch.Tensor,
    scale_e8m0: torch.Tensor,
    *,
    bits: int,
    group_size: int = 32,
    scale_mode: str = "mse",
    out_scale_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor | int]:
    """Convert one MXFP4 tensor to Humming's `uint{bits}` group format.

    Humming stores unsigned codes with a bias of 2**(bits - 1), packed along K
    into int32 words by its own `ops.pack_weight`, plus one scale per group of
    `group_size` (a multiple of MXFP4's 32). Packing goes through Humming so
    the layout is by construction the one its kernels read. Returns the packed
    `weight` [N, K * bits // 32], the `weight_scale` [N, K // group_size] and
    the unpacked `codes` for verification.
    """
    if not 2 <= bits <= 8:
        raise ValueError(f"bits must be in 2..8, got {bits}")
    if group_size % 32:
        raise ValueError(f"group_size must be a multiple of 32, got {group_size}")
    from humming import ops as humming_ops

    mx_grouped = _mxfp4_grouped_values(weight_packed, scale_e8m0)
    values = mx_grouped.reshape(*mx_grouped.shape[:-2], -1)
    grouped = values.reshape(*values.shape[:-1], -1, group_size)
    qmax = (1 << (bits - 1)) - 1
    new_scale = _search_group_scale(grouped, qmax, scale_mode, out_scale_dtype)
    signed = torch.round(grouped / new_scale.unsqueeze(-1)).clamp(-qmax - 1, qmax)
    codes = (signed + (qmax + 1)).to(torch.uint8).reshape(*grouped.shape[:-2], -1)
    weight = humming_ops.pack_weight(codes.to(torch.int32).cuda(), bits).cpu()
    return {
        "weight": weight,
        "weight_scale": new_scale.to(out_scale_dtype),
        "codes": codes,
        "group_size": group_size,
    }


def dequantize_humming_uint(
    codes: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    bits: int,
    group_size: int,
) -> torch.Tensor:
    """Reference dequant of unpacked Humming `uint{bits}` codes."""
    signed = codes.to(torch.float32) - float(1 << (bits - 1))
    grouped = signed.reshape(*signed.shape[:-1], -1, group_size)
    return (grouped * weight_scale.to(torch.float32).unsqueeze(-1)).reshape(
        signed.shape
    )


def quantize_fp32_to_uint4_asym_w4a16(
    weight: torch.Tensor,
    *,
    group_size: int = 32,
    out_scale_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor | int]:
    """Quantize FP weights to affine UINT4 W4A16 along the last dimension.

    This is the quality-search representation for the next DeepSeek V4 expert
    format. It is intentionally separate from the current symmetric Marlin
    runtime path because AWQ/GPTQ-compatible kernels consume explicit
    zero-points, not the implicit `u4 - 8` convention.
    """
    if weight.shape[-1] % group_size != 0:
        raise ValueError(
            f"weight last dim {weight.shape[-1]} is not divisible by {group_size}"
        )

    grouped = weight.to(torch.float32).reshape(*weight.shape[:-1], -1, group_size)
    group_min = torch.minimum(
        grouped.amin(dim=-1), torch.zeros((), device=grouped.device)
    )
    group_max = torch.maximum(
        grouped.amax(dim=-1), torch.zeros((), device=grouped.device)
    )
    scale = (group_max - group_min).clamp(min=torch.finfo(torch.float32).tiny) / 15.0
    zero_point = torch.round(-group_min / scale).clamp(0, 15).to(torch.uint8)
    q = torch.round(grouped / scale.unsqueeze(-1) + zero_point.unsqueeze(-1))
    q = q.clamp(0, 15).to(torch.uint8)
    packed = _pack_int4_pairs(q.reshape(*weight.shape)).view(torch.int8)
    return {
        "qweight_packed": packed,
        "scales": scale.to(out_scale_dtype),
        "zero_points": zero_point,
        "group_size": group_size,
    }


def quantize_fp32_to_uint4_affine_w4a16(
    weight: torch.Tensor,
    *,
    group_size: int = 32,
    out_scale_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor | int]:
    """Quantize FP weights to affine UINT4 with explicit per-group bias.

    This mirrors MLX-style affine quantization more closely than the zero-point
    form: dequantized weights are `q * scale + bias`.
    """
    if weight.shape[-1] % group_size != 0:
        raise ValueError(
            f"weight last dim {weight.shape[-1]} is not divisible by {group_size}"
        )

    grouped = weight.to(torch.float32).reshape(*weight.shape[:-1], -1, group_size)
    bias = grouped.amin(dim=-1)
    group_max = grouped.amax(dim=-1)
    scale = (group_max - bias).clamp(min=torch.finfo(torch.float32).tiny) / 15.0
    q = torch.round((grouped - bias.unsqueeze(-1)) / scale.unsqueeze(-1))
    q = q.clamp(0, 15).to(torch.uint8)
    packed = _pack_int4_pairs(q.reshape(*weight.shape)).view(torch.int8)
    return {
        "qweight_packed": packed,
        "scales": scale.to(out_scale_dtype),
        "biases": bias.to(out_scale_dtype),
        "group_size": group_size,
    }


def requantize_fp8_to_int8_w8a16(
    weight_fp8: torch.Tensor,
    scale_block: torch.Tensor,
    *,
    block_size: tuple[int, int] = (128, 128),
    out_scale_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor | tuple[int, int]]:
    """Convert one FP8 e4m3 tensor to INT8 W8A16 with 2D block scales.

    `scale_block` accepts either on-disk convention (see
    `_block_scale_to_fp32`): MX-style UE8M0 (Flash) or classic FP32 per-tile
    (Flash-Base).
    """
    if weight_fp8.dtype != torch.float8_e4m3fn:
        raise TypeError(f"weight must be float8_e4m3fn, got {weight_fp8.dtype}")

    bn, bk = block_size
    n, k = weight_fp8.shape
    gn = (n + bn - 1) // bn
    gk = (k + bk - 1) // bk
    if scale_block.shape != (gn, gk):
        raise ValueError(f"expected scale shape {(gn, gk)}, got {scale_block.shape}")

    dequant = weight_fp8.to(torch.float32)
    scale = _block_scale_to_fp32(scale_block)
    scale_full = scale.repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)
    dequant = dequant * scale_full[:n, :k]

    padded = F.pad(dequant, (0, gk * bk - k, 0, gn * bn - n))
    blocked = padded.reshape(gn, bn, gk, bk).permute(0, 2, 1, 3)
    abs_max = blocked.abs().amax(dim=(-2, -1))
    abs_max = abs_max.clamp(min=torch.finfo(torch.float32).tiny)
    new_scale = abs_max / 127.0

    new_scale_full = new_scale.repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)
    qweight = torch.round(dequant / new_scale_full[:n, :k]).clamp(-128, 127)
    return {
        "qweight": qweight.to(torch.int8),
        "scales": new_scale.to(out_scale_dtype),
        "block_size": block_size,
    }


def dequantize_fp8_block_to_bf16(
    weight_fp8: torch.Tensor,
    scale_block: torch.Tensor,
    *,
    block_size: tuple[int, int] = (128, 128),
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize one FP8 e4m3 tensor with 2D block scales to BF16.

    `scale_block` accepts either on-disk convention (see
    `_block_scale_to_fp32`): MX-style UE8M0 (Flash) or classic FP32 per-tile
    (Flash-Base).

    This is the lossless-as-possible target for tensors that are consumed as
    BF16 at runtime anyway (`wo_a`): the FP8 e4m3 mantissa (3 bits) fits inside
    BF16 (8 bits) with room to spare, so `fp8 -> bf16` is far more faithful
    than the `fp8 -> int8 -> bf16` round trip the dense INT8 path uses.
    """
    if weight_fp8.dtype != torch.float8_e4m3fn:
        raise TypeError(f"weight must be float8_e4m3fn, got {weight_fp8.dtype}")

    bn, bk = block_size
    n, k = weight_fp8.shape
    gn = (n + bn - 1) // bn
    gk = (k + bk - 1) // bk
    if scale_block.shape != (gn, gk):
        raise ValueError(f"expected scale shape {(gn, gk)}, got {scale_block.shape}")

    dequant = weight_fp8.to(torch.float32)
    scale = _block_scale_to_fp32(scale_block)
    scale_full = scale.repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)
    dequant = dequant * scale_full[:n, :k]
    return dequant.to(out_dtype)


def requantize_fp8_to_allspark_uint8_w8a16(
    weight_fp8: torch.Tensor,
    scale_block: torch.Tensor,
    *,
    block_size: tuple[int, int] = (128, 128),
    out_scale_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor | str]:
    """Convert one FP8 e4m3 tensor to AllSpark channelwise UINT8 W8A16.

    `scale_block` accepts either on-disk convention (see
    `_block_scale_to_fp32`): MX-style UE8M0 (Flash) or classic FP32 per-tile
    (Flash-Base).

    AllSpark's Ampere kernel consumes per-output-channel scales and stores
    signed INT8 values in uint8 form with an implicit +128 bias.
    """
    if weight_fp8.dtype != torch.float8_e4m3fn:
        raise TypeError(f"weight must be float8_e4m3fn, got {weight_fp8.dtype}")

    bn, bk = block_size
    n, k = weight_fp8.shape
    gn = (n + bn - 1) // bn
    gk = (k + bk - 1) // bk
    if scale_block.shape != (gn, gk):
        raise ValueError(f"expected scale shape {(gn, gk)}, got {scale_block.shape}")

    dequant = weight_fp8.to(torch.float32)
    scale = _block_scale_to_fp32(scale_block)
    scale_full = scale.repeat_interleave(bn, dim=0).repeat_interleave(bk, dim=1)
    dequant = dequant * scale_full[:n, :k]

    channel_scale = dequant.abs().amax(dim=1)
    channel_scale = channel_scale.clamp(min=torch.finfo(torch.float32).tiny) / 127.0
    q_signed = torch.round(dequant / channel_scale.unsqueeze(1)).clamp(-128, 127)
    q_biased = (q_signed.to(torch.int16) + 128).to(torch.uint8)
    return {
        "qweight": q_biased,
        "scales": channel_scale.to(out_scale_dtype),
        "strategy": "channel",
    }


def requantize_fp8_to_humming_uint8_channel(
    weight_fp8: torch.Tensor,
    scale_block: torch.Tensor,
    *,
    block_size: tuple[int, int] = (128, 128),
    out_scale_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Convert one FP8 e4m3 linear to Humming `uint8` per-channel format.

    The codes are exactly the AllSpark UINT8 codes: both formats store the
    signed INT8 value plus 128 with one scale per output channel. Only the
    packing differs, and it goes through Humming's own `ops.pack_weight`
    (int32 words along K), so the layout is the one its kernels read.
    """
    from humming import ops as humming_ops

    allspark = requantize_fp8_to_allspark_uint8_w8a16(
        weight_fp8,
        scale_block,
        block_size=block_size,
        out_scale_dtype=out_scale_dtype,
    )
    codes = allspark["qweight"]
    assert isinstance(codes, torch.Tensor)
    scales = allspark["scales"]
    assert isinstance(scales, torch.Tensor)
    weight = humming_ops.pack_weight(codes.to(torch.int32).cuda(), 8).cpu()
    return {"weight": weight, "weight_scale": scales.reshape(-1, 1)}


def dequantize_int4_w4a16(
    weight_packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    group_size: int = 32,
) -> torch.Tensor:
    nibble = _unpack_int4_pairs(weight_packed)
    int4 = (nibble.to(torch.int8) - 8).to(torch.float32)
    last = int4.shape[-1]
    grouped = int4.reshape(*int4.shape[:-1], -1, group_size)
    out = grouped * scale.to(torch.float32).unsqueeze(-1)
    return out.reshape(*int4.shape[:-1], last).to(torch.bfloat16)


def dequantize_uint4_asym_w4a16(
    weight_packed: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    *,
    group_size: int = 32,
) -> torch.Tensor:
    nibble = _unpack_int4_pairs(weight_packed).to(torch.float32)
    last = nibble.shape[-1]
    grouped = nibble.reshape(*nibble.shape[:-1], -1, group_size)
    out = (grouped - zero_point.to(torch.float32).unsqueeze(-1)) * scale.to(
        torch.float32
    ).unsqueeze(-1)
    return out.reshape(*nibble.shape[:-1], last).to(torch.bfloat16)


def dequantize_uint4_affine_w4a16(
    weight_packed: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    *,
    group_size: int = 32,
) -> torch.Tensor:
    nibble = _unpack_int4_pairs(weight_packed).to(torch.float32)
    last = nibble.shape[-1]
    grouped = nibble.reshape(*nibble.shape[:-1], -1, group_size)
    out = grouped * scale.to(torch.float32).unsqueeze(-1)
    out = out + bias.to(torch.float32).unsqueeze(-1)
    return out.reshape(*nibble.shape[:-1], last).to(torch.bfloat16)


def dequantize_int8_w8a16(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    block_size: tuple[int, int] = (128, 128),
) -> torch.Tensor:
    bn, bk = block_size
    n, k = weight.shape
    scale_full = scale.to(torch.float32).repeat_interleave(bn, dim=0)
    scale_full = scale_full.repeat_interleave(bk, dim=1)[:n, :k]
    return (weight.to(torch.float32) * scale_full).to(torch.bfloat16)


def dequantize_allspark_uint8_w8a16(
    weight: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Dequantize AllSpark's biased UINT8 W8A16 tensor for CPU/fallback paths."""
    signed = weight.to(torch.float32) - 128.0
    return (signed * scale.to(torch.float32).reshape(-1, 1)).to(torch.bfloat16)


@register_quantization_config("dsv4_int")
class Dsv4IntConfig(QuantizationConfig):
    """Quantization config for AOT-requantized DeepSeek V4 INT checkpoints."""

    QUANT_METHOD_NAME: QuantizationMethods = "dsv4_int"
    INT8_PARENT_PATTERNS = (
        ".attn.fused_wqa_wkv",
        ".attn.wq_b",
        ".attn.wo_a",
        ".attn.wo_b",
        ".attn.indexer.wq_b",
        ".attn.indexer.weights_proj",
        ".attn.compressor.fused_wkv_wgate",
        ".attn.indexer.compressor.fused_wkv_wgate",
        ".ffn.shared_experts.gate_up_proj",
        ".ffn.shared_experts.down_proj",
        ".e_proj",
        ".h_proj",
        # DSpark's 3-stage MTP restructure fused mtp.0's e_proj/h_proj pair
        # into a single main_proj (U8 AllSpark channelwise in the rebuilt
        # checkpoint). Without this entry the draft built it as an
        # unquantized bf16 linear and draft loading died with
        # KeyError: model.main_proj.weight_scale_inv. Backbone layers have
        # no main_proj, so this cannot misclassify target-model linears.
        ".main_proj",
        # Upstream stacks every draft layer's attn.wkv (U8 channelwise in the
        # rebuilt checkpoint, with its .scale) into one cross-layer
        # context_wkv_proj; it needs the same INT8 method or the stacked
        # scales have no parameter to land in.
        ".context_wkv_proj",
    )

    def __init__(
        self,
        config_groups: dict[str, Any] | None = None,
        ignore_patterns: list[str] | None = None,
        vllm: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.config_groups = config_groups or {}
        self.ignore_patterns = ignore_patterns or []
        # Unified kernel-config block ("vllm" in the checkpoint config;
        # copied alongside quantization_config by get_quant_config). Resolving
        # here fails closed at startup and, together with __setstate__,
        # propagates the kernel gates into Ray workers on unpickle.
        self.vllm = vllm
        has_int_weights = _has_int4_experts_int8_dense(self.config_groups)
        resolved = resolve_int_quant_kernel_config(
            vllm, has_int_weight_family=has_int_weights
        )
        dense_enabled = resolved.has_role(ROLE_DENSE_EXPERTS_INT8_ACTIVATION)
        if resolved.explicit and dense_enabled and not has_int_weights:
            raise ValueError(
                f"{DENSE_EXPERTS_INT8_ACTIVATION!r} "
                f"({ROLE_DENSE_EXPERTS_INT8_ACTIVATION}) requires a checkpoint "
                "with INT4 experts and INT8 dense weight groups"
            )
        vision_group = self.config_groups.get("vision_w8a8")
        if (vision_group is not None) != resolved.has_role("vision_linear_int8"):
            raise ValueError(
                "Vision INT8 weight group and vision_linear_int8 kernel "
                "must be selected together"
            )
        if (
            vision_group is not None
            and vision_group.get("weights", {}).get("group_size", 32) != 32
        ):
            raise ValueError("Vision IMMA requires group_size=32")
        self.experimental_int8_runtime = dense_enabled
        self.kernels_explicit = resolved.explicit
        if resolved.explicit or has_int_weights:
            activate_kernel_config(resolved)
        self.expert_input_dtype = torch.int8 if self.experimental_int8_runtime else None
        linears = self.config_groups.get("linears_w8a16", {})
        weights = linears.get("weights", {})
        self.int8_weight_strategy = weights.get("strategy", "block")
        if self.int8_weight_strategy not in ("block", "channel"):
            raise ValueError(
                "dsv4_int linears_w8a16 weights.strategy must be "
                f"'block' or 'channel', got {self.int8_weight_strategy!r}"
            )
        self.weight_block_size = (
            tuple(weights.get("block_size", [128, 128]))
            if self.int8_weight_strategy == "block"
            else None
        )
        self.activation_scheme = "dynamic"

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        # Re-activate the unified kernel config in Ray workers (the module
        # global does not travel with the pickle).
        has_int_weights = _has_int4_experts_int8_dense(self.config_groups)
        resolved = resolve_int_quant_kernel_config(
            getattr(self, "vllm", None),
            has_int_weight_family=has_int_weights,
        )
        if resolved.explicit or has_int_weights:
            activate_kernel_config(resolved)

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "dsv4_int"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Dsv4IntConfig:
        return cls(
            config_groups=config.get("config_groups", {}),
            ignore_patterns=config.get("ignore", []),
            vllm=config.get(VLLM_CONFIG_KEY),
        )

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> QuantizationMethods | None:
        if hf_quant_cfg.get("quant_method") == cls.QUANT_METHOD_NAME:
            return cls.QUANT_METHOD_NAME
        return None

    def resolve_marlin_input_dtype(self) -> torch.dtype | None:
        """Routed-expert input dtype (W4A16 Marlin vs W4A8-INT8 Humming).

        Precedence: `vllm` kernel block > `VLLM_MARLIN_INPUT_DTYPE`
        env > default (None = W4A16). An explicit `vllm.kernels` list is
        authoritative: listing `DENSE_EXPERTS_INT8_ACTIVATION` (or its
        legacy `marlin_act_int8_process_scales` alias) selects the INT8
        integer-MMA activation path, while omitting it selects W4A16 even
        when the legacy env is set. Without a block, INT4/INT8 checkpoint
        groups imply INT8 activations; incomplete configs fall back to the
        environment setting.
        """
        if getattr(self, "kernels_explicit", False):
            return self.expert_input_dtype
        if self.expert_input_dtype is not None:
            return self.expert_input_dtype
        raw_env = os.environ.get("VLLM_MARLIN_INPUT_DTYPE")
        if raw_env is None:
            return None
        lowered = raw_env.strip().lower()
        if lowered == "int8":
            return torch.int8
        if lowered == "fp8":
            from vllm.platforms import current_platform

            return current_platform.fp8_dtype()
        raise ValueError(
            f"Unknown VLLM_MARLIN_INPUT_DTYPE={raw_env!r}; expected 'int8' or 'fp8'"
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            return Dsv4Int4MoEMethod(self, layer.moe_config)
        if isinstance(layer, LinearBase):
            if "vision_w8a8" in self.config_groups and prefix.startswith(
                ("vision.", "aligner.")
            ):
                from vllm.models.deepseek_v4.common.vision_int8 import (
                    VisionInt8LinearMethod,
                )

                return VisionInt8LinearMethod()
            if any(pattern in prefix for pattern in self.INT8_PARENT_PATTERNS):
                return Dsv4Int8LinearMethod(self, prefix)
            return UnquantizedLinearMethod()
        if isinstance(layer, Attention):
            return BaseKVCacheMethod(self)
        return None


@register_quantization_config("dsv4_mxfp4_int8")
class Dsv4Mxfp4Int8Config(Dsv4IntConfig):
    """DeepSeek V4 hybrid path: native MXFP4 routed experts + INT8 dense linears.

    This keeps the DeepSeek/MLX-style routed expert representation intact
    (E2M1 packed weights with E8M0 group scales) while using the Ampere INT8
    dense linear path for FP8 checkpoint tensors. It is the apples-to-apples
    comparison point for `mxfp4+fp8` versus `mxfp4+int8`.
    """

    QUANT_METHOD_NAME: QuantizationMethods = "dsv4_mxfp4_int8"

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return cls.QUANT_METHOD_NAME

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Dsv4Mxfp4Int8Config:
        return cls(
            config_groups=config.get("config_groups", {}),
            ignore_patterns=config.get("ignore", []),
            vllm=config.get(VLLM_CONFIG_KEY),
        )

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> QuantizationMethods | None:
        if hf_quant_cfg.get("quant_method") == cls.QUANT_METHOD_NAME:
            return cls.QUANT_METHOD_NAME
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            return Mxfp4MoEMethod(layer.moe_config)
        if isinstance(layer, LinearBase):
            if "vision_w8a8" in self.config_groups and prefix.startswith(
                ("vision.", "aligner.")
            ):
                from vllm.models.deepseek_v4.common.vision_int8 import (
                    VisionInt8LinearMethod,
                )

                return VisionInt8LinearMethod()
            if any(pattern in prefix for pattern in self.INT8_PARENT_PATTERNS):
                return Dsv4Int8LinearMethod(self, prefix)
            return UnquantizedLinearMethod()
        if isinstance(layer, Attention):
            return BaseKVCacheMethod(self)
        return None


class Int8LinearConfig(Protocol):
    @property
    def int8_weight_strategy(self) -> str: ...


@register_weight_loader_v2_supported_method
class Dsv4Int8LinearMethod(LinearMethodBase):
    """INT8 W8A16 linear method for DeepSeek V4 dense FP8 replacements."""

    BLOCK_SIZE = (128, 128)

    def __init__(self, quant_config: Int8LinearConfig, prefix: str) -> None:
        self.quant_config = quant_config
        self.strategy = quant_config.int8_weight_strategy
        # WO_A is consumed by a custom inverse-RoPE BF16 einsum (not a GEMM), so
        # it must reach runtime as BF16. New checkpoints store it BF16-native
        # (no scale); legacy checkpoints store INT8/UINT8 codes + scale and are
        # dequantized once at load. Either way this layer never takes AllSpark.
        self.force_dequant = ".attn.wo_a" in prefix

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")
        parameter_attrs = dict(extra_weight_attrs)
        parameter_attrs.pop("weight_loader", None)
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.params_dtype = params_dtype
        layer.weight_block_size = self.BLOCK_SIZE if self.strategy == "block" else None
        layer._dsv4_int8_strategy = self.strategy

        # WO_A is dequantized-at-runtime either way (it feeds a BF16 einsum, not
        # a GEMM), so both the new BF16-native and the legacy INT8+scale
        # checkpoints end up as a BF16 weight. Register the weight as BF16 so a
        # native BF16 checkpoint loads directly; a legacy INT8/UINT8 checkpoint
        # copies its integer codes losslessly into BF16 (values in [-128, 255]
        # are exact in bfloat16) and is scaled back in
        # ``process_weights_after_loading``. The scale param is registered with a
        # NaN sentinel so we can detect at load time whether the checkpoint
        # carried a scale (legacy) or not (native BF16) without a config flag.
        weight_dtype = (
            params_dtype
            if self.force_dequant
            else (torch.int8 if self.strategy == "block" else torch.uint8)
        )
        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition,
                dtype=weight_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, parameter_attrs)

        if self.strategy == "block":
            scale_shape: tuple[int, ...] = (
                (output_size_per_partition + self.BLOCK_SIZE[0] - 1)
                // self.BLOCK_SIZE[0],
                (input_size_per_partition + self.BLOCK_SIZE[1] - 1)
                // self.BLOCK_SIZE[1],
            )
            scale_data = (
                torch.full(scale_shape, float("nan"), dtype=params_dtype)
                if self.force_dequant
                else torch.empty(scale_shape, dtype=params_dtype)
            )
            weight_scale = BlockQuantScaleParameter(
                data=scale_data,
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            )
        else:
            scale_data = (
                torch.full(
                    (output_size_per_partition,), float("nan"), dtype=params_dtype
                )
                if self.force_dequant
                else torch.empty(output_size_per_partition, dtype=params_dtype)
            )
            weight_scale = ChannelQuantScaleParameter(
                data=scale_data,
                output_dim=0,
                weight_loader=weight_loader,
            )
        layer.register_parameter("weight_scale_inv", weight_scale)
        set_weight_attrs(weight_scale, parameter_attrs)
        if self.force_dequant:
            # Native BF16 wo_a tensors deliberately have no checkpoint scale;
            # the registered NaN scale is runtime state used to distinguish
            # them from legacy INT8+scale checkpoints. Completeness validators
            # must still require the source when an indexed legacy checkpoint
            # advertises one, but must not require this sentinel on its own.
            weight_scale.is_checkpoint_optional = True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_dsv4_int_dequanted", False) or getattr(
            layer, "_dsv4_int_allspark", False
        ):
            return
        if self.force_dequant:
            # WO_A. The scale param keeps its NaN sentinel when the checkpoint
            # did not carry a scale, i.e. it is a native BF16 wo_a: the weight is
            # already the correct BF16 tensor, so skip both AllSpark and the
            # INT8 dequant entirely (no accuracy loss). Legacy checkpoints
            # (INT8/UINT8 codes + scale) fall through to the historical
            # dequantize-at-load behaviour.
            scale = layer.weight_scale_inv.data
            if torch.isnan(scale).all():
                layer._dsv4_int_dequanted = True
                _dsv4_log_path("native_bf16_wo_a")
                return
            if self.strategy == "channel":
                weight = dequantize_allspark_uint8_w8a16(layer.weight.data, scale)
                path = "dequant_channel_bf16_wo_a"
            else:
                weight = dequantize_int8_w8a16(
                    layer.weight.data, scale, block_size=self.BLOCK_SIZE
                )
                path = "dequant_block_bf16_wo_a"
            replace_parameter(layer, "weight", weight.contiguous())
            layer._dsv4_int_dequanted = True
            _dsv4_log_path(path)
            return
        if self.strategy == "channel":
            # AllSpark: 2-5x faster than a Triton channel kernel at every M
            # on Ampere, same %16 alignment gate. Layers it cannot take (op
            # unavailable, unaligned dims) fall through to the bf16 dequant.
            if self._try_process_allspark(layer):
                _dsv4_log_path("allspark")
                return
            weight = dequantize_allspark_uint8_w8a16(
                layer.weight.data,
                layer.weight_scale_inv.data,
            )
            replace_parameter(layer, "weight", weight.contiguous())
            layer._dsv4_int_dequanted = True
            _dsv4_log_path("dequant_channel_bf16")
            return

        weight = dequantize_int8_w8a16(
            layer.weight.data,
            layer.weight_scale_inv.data,
            block_size=self.BLOCK_SIZE,
        )
        replace_parameter(layer, "weight", weight.contiguous())
        layer._dsv4_int_dequanted = True
        _dsv4_log_path("dequant_block_bf16")

    def _try_process_allspark(self, layer: torch.nn.Module) -> bool:
        if not layer.weight.is_cuda:
            return False
        if not hasattr(torch.ops, "_C") or not hasattr(
            torch.ops._C, "allspark_w8a16_gemm"
        ):
            return False

        device = layer.weight.device
        device_index = device.index
        if device_index is None:
            device_index = torch.accelerator.current_device_index()
        properties = torch.cuda.get_device_properties(device_index)
        sm_version = properties.major * 10 + properties.minor
        if not _dsv4_allspark_supported_device_capability(sm_version):
            return False
        if (
            layer.input_size_per_partition % 16 != 0
            or layer.output_size_per_partition % 16 != 0
        ):
            return False

        qweight_kn = layer.weight.data.t().contiguous()
        scales_1n = layer.weight_scale_inv.data.reshape(1, -1).contiguous()
        qweight_reorder, scale_reorder, _ = ops.allspark_repack_weight(
            qweight_kn,
            scales_1n,
            None,
            False,
        )
        replace_parameter(layer, "weight", qweight_reorder)
        replace_parameter(layer, "weight_scale_inv", scale_reorder)
        layer._dsv4_int_allspark = True
        layer._dsv4_int_allspark_args = {
            "sm_count": num_compute_units(device_index),
            "sm_version": sm_version,
            "cublas_m_threshold": _dsv4_allspark_cublas_m_threshold(sm_version),
        }
        return True

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if getattr(layer, "_dsv4_int_allspark", False):
            reshaped_x = x.reshape(-1, x.shape[-1]).contiguous()
            args = layer._dsv4_int_allspark_args
            output = ops.allspark_w8a16_gemm(
                a=reshaped_x,
                b_qweight=layer.weight,
                b_scales=layer.weight_scale_inv,
                b_qzeros=None,
                n=layer.output_size_per_partition,
                group_size=-1,
                sm_count=args["sm_count"],
                sm_version=args["sm_version"],
                CUBLAS_M_THRESHOLD=args["cublas_m_threshold"],
                has_zp=False,
                n32k16_reorder=True,
            )
            if bias is not None:
                output.add_(bias)
            return output.reshape(x.shape[:-1] + (layer.output_size_per_partition,))
        return F.linear(x, layer.weight, bias)


class _Dsv4Int4HummingWeightSchema:
    """Adapter from DSV4's packed INT4 (biased uint4 nibble pairs) to Humming."""

    def __init__(self, group_size: int) -> None:
        self.group_size = group_size

    def convert_humming(
        self,
        tensors: dict[str, torch.Tensor],
        shape_n_stacks: list[int],
        shape_k_stacks: list[int],
        param_dtype: torch.dtype,
        num_experts: int | None = None,
    ) -> tuple[Any, dict[str, torch.Tensor]]:
        del shape_n_stacks, shape_k_stacks, num_experts
        from vllm.utils.humming import HummingWeightSchema, dtypes

        schema = HummingWeightSchema(
            b_dtype=dtypes.uint4,
            weight_scale_group_size=self.group_size,
        )
        weight = tensors["weight"].contiguous().view(torch.int32)
        weight_scale = tensors["weight_scale"].to(param_dtype)
        return schema, {"weight": weight, "weight_scale": weight_scale}


class Dsv4Int4MoEMethod(FusedMoEMethodBase):
    """Routed expert INT4 method (Marlin for W4A16, Humming for W4A8 INT8)."""

    GROUP_SIZE = 32

    def __init__(self, quant_config: Dsv4IntConfig, moe: FusedMoEConfig) -> None:
        super().__init__(moe)
        self.quant_config = quant_config
        self.num_experts = 0
        self.hidden_size = 0
        self.intermediate_size = 0
        self.input_dtype = quant_config.resolve_marlin_input_dtype()
        self.humming_configs: dict[str, Any] | None = None
        self.moe_kernel: Any = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size_per_partition
        layer.num_experts = num_experts
        layer.params_dtype = params_dtype

        w13 = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // 2,
                dtype=torch.int8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13)
        set_weight_attrs(w13, extra_weight_attrs)

        w13_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // self.GROUP_SIZE,
                dtype=torch.bfloat16,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_scale)
        set_weight_attrs(w13_scale, extra_weight_attrs)
        w13_scale.quant_method = "block"

        w2 = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // 2,
                dtype=torch.int8,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2)
        set_weight_attrs(w2, extra_weight_attrs)

        w2_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // self.GROUP_SIZE,
                dtype=torch.bfloat16,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_scale)
        set_weight_attrs(w2_scale, extra_weight_attrs)
        w2_scale.quant_method = "block"

    @staticmethod
    def _repack_int4_for_marlin(
        weight: torch.Tensor,
        *,
        size_n: int,
        size_k: int,
    ) -> torch.Tensor:
        """Repack checkpoint-layout int4 experts into Marlin layout.

        CONSUMES `weight`: the returned tensor aliases its storage and the
        original payload is overwritten (see the storage-reuse note below).
        Callers must treat the input as dead, as
        process_weights_after_loading does via replace_parameter.
        """
        num_experts = weight.shape[0]

        def pack_one(expert_weight: torch.Tensor) -> torch.Tensor:
            gptq_weight = expert_weight.view(torch.uint8).view(torch.int32)
            gptq_weight = gptq_weight.t().contiguous()
            return ops.gptq_marlin_repack(
                gptq_weight,
                size_k,
                size_n,
                4,
            )

        first = pack_one(weight[0])
        # The repacked payload is a permutation of the same 4-bit data, so it
        # has identical bytes per expert. Reuse the source tensor's storage as
        # the output instead of allocating a second full tensor: the peak
        # extra memory is one expert's scratch, not another ~2 GiB, which is
        # the difference between fitting and OOM when the DSpark draft loads
        # next to the target on the last PP rank. Safe because expert e's
        # slot is only overwritten after pack_one has copied it out.
        assert first.nbytes == weight[0].nbytes, (
            f"marlin repack changed payload size: {first.nbytes} != {weight[0].nbytes}"
        )
        storage = weight.view(num_experts, -1).view(first.dtype)
        storage[0].copy_(first.view(-1))
        for expert in range(1, num_experts):
            storage[expert].copy_(pack_one(weight[expert]).view(-1))
        return storage.view(num_experts, *first.shape)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.input_dtype == torch.int8:
            from vllm.model_executor.layers.quantization.utils.humming import (
                convert_to_humming_moe_kernel_format,
                get_humming_moe_quant_config,
                make_humming_moe_kernel,
                quant_key_to_input_schema,
                select_humming_moe_experts,
            )

            assert isinstance(layer, RoutedExperts)
            weight_key = QuantKey(INT4_DTYPE, kInt4Static32GroupScale)
            activation_key = kInt8DynamicTokenSym
            experts_cls = select_humming_moe_experts(
                self.moe, weight_key, activation_key
            )
            if experts_cls is None:
                raise RuntimeError(
                    "Humming MoE backend is unavailable for DSV4 INT4+INT8 experts"
                )
            self.humming_configs = convert_to_humming_moe_kernel_format(
                layer,
                weight_schema=_Dsv4Int4HummingWeightSchema(self.GROUP_SIZE),
                input_schema=quant_key_to_input_schema(activation_key),
                allow_input_schema_fallback=False,
            )
            self.moe_quant_config = get_humming_moe_quant_config(
                layer, self.humming_configs
            )
            self.moe_kernel = make_humming_moe_kernel(
                self.moe_quant_config,
                self.moe,
                experts_cls,
                routing_tables=layer._expert_routing_tables(),
            )
            return

        hidden_size = self.hidden_size
        intermediate = self.intermediate_size
        device = layer.w13_weight.device

        w13 = self._repack_int4_for_marlin(
            layer.w13_weight.data,
            size_n=2 * intermediate,
            size_k=hidden_size,
        )
        replace_parameter(layer, "w13_weight", w13)

        w2 = self._repack_int4_for_marlin(
            layer.w2_weight.data,
            size_n=hidden_size,
            size_k=intermediate,
        )
        replace_parameter(layer, "w2_weight", w2)

        w13_scale = layer.w13_weight_scale.data.transpose(1, 2).contiguous()
        w13_scale = marlin_moe_permute_scales(
            w13_scale,
            size_k=hidden_size,
            size_n=2 * intermediate,
            group_size=self.GROUP_SIZE,
        )
        w2_scale = layer.w2_weight_scale.data.transpose(1, 2).contiguous()
        w2_scale = marlin_moe_permute_scales(
            w2_scale,
            size_k=intermediate,
            size_n=hidden_size,
            group_size=self.GROUP_SIZE,
        )

        replace_parameter(layer, "w13_weight_scale", w13_scale)
        replace_parameter(layer, "w2_weight_scale", w2_scale)

        layer.workspace = marlin_make_workspace_new(device, 4)
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        if self.input_dtype == torch.int8:
            from vllm.model_executor.layers.quantization.utils.humming import (
                get_humming_moe_quant_config,
            )

            assert isinstance(layer, RoutedExperts)
            return get_humming_moe_quant_config(layer, self.humming_configs)
        return int4_w4a16_moe_quant_config(
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            w1_zp=None,
            w2_zp=None,
            block_shape=[0, self.GROUP_SIZE],
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.moe_kernel is not None:
            return self.moe_kernel.apply(
                hidden_states=x,
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                activation=layer.activation,
                global_num_experts=layer.global_num_experts,
                expert_map=layer.expert_map,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )
        del shared_experts, shared_experts_input
        return fused_marlin_moe(
            x,
            layer.w13_weight,
            layer.w2_weight,
            None,
            None,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            topk_weights,
            topk_ids,
            quant_type_id=scalar_types.uint4b8.id,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            global_num_experts=layer.global_num_experts,
            activation=layer.activation,
            expert_map=layer.expert_map,
            workspace=layer.workspace,
        )
