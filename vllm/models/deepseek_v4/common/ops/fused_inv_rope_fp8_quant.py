# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused inverse RoPE + block-scaled FP8 quantization kernel for DeepseekV4 attention.

Output scale format is pre-transformed (MN-major TMA-aligned; FP32 on SM90,
INT32-packed UE8M0 on SM100) so fp8_einsum skips transform_sf_into_required_layout.
"""

import math
from dataclasses import dataclass
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup import WarmupChoices, kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.models.deepseek_v4.common.ops.fp8e4m3_arith import (
    cuda_supports_fp8e4nv_in_triton,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)


def _heads_per_program(heads_per_group: int) -> int:
    """Heads one program rotates and quantizes; they must share an output group.

    One 512-dim head is only 1 KiB of bf16, so a program per (token, head) keeps
    too few bytes in flight to saturate HBM on large prefills.
    """
    return math.gcd(heads_per_group, 4)


class FusedInvRopeFP8QuantKernel(
    VllmTritonJitKernel["FusedInvRopeFP8QuantKernel.CompileKey"]
):
    @dataclass(frozen=True, slots=True)
    class CompileKey:
        heads_per_group: int
        fp8_max: float
        quant_group_size: int
        chunks_per_head: int
        nope_dim: int
        half_rope: int
        tma_aligned_scales: bool
        launch_pdl: bool
        quantize: bool
        num_warps: int

    @staticmethod
    # scale_stride_k = align(num_tokens, 4) is only 4-aligned, so its Triton int
    # class varies with batch size; not specialized so one warmup key covers all
    # (int64-cast, so perf-neutral).
    @triton.jit(do_not_specialize=["num_tokens", "scale_stride_k"])
    def kernel(
        o_ptr,
        positions_ptr,
        cos_sin_cache_ptr,
        out_ptr,
        scale_ptr,
        num_tokens,
        heads_per_group: tl.constexpr,
        o_stride_token,
        o_stride_head,
        cache_stride_pos,
        out_stride_group,
        out_stride_token,
        scale_stride_group,
        scale_stride_k,
        fp8_max: tl.constexpr,
        eps: tl.constexpr,
        QUANT_GROUP_SIZE: tl.constexpr,
        CHUNKS_PER_HEAD: tl.constexpr,
        NOPE_DIM: tl.constexpr,
        HALF_ROPE: tl.constexpr,
        QUANTIZE: tl.constexpr,
        TMA_ALIGNED_SCALES: tl.constexpr,
        BLOCK_H: tl.constexpr,
        launch_pdl: tl.constexpr,
    ):
        # Cast every stride to int64 — without this, Python-int strides are
        # inferred as int32 and `pid_token(int64) × stride(int32)` can lower to
        # int32 arithmetic, wrapping past 2³¹ for large prefill batches → IMA.
        pid_token = tl.program_id(0).to(tl.int64)
        pid_hb = tl.program_id(1).to(tl.int64)
        o_stride_token = o_stride_token.to(tl.int64)
        o_stride_head = o_stride_head.to(tl.int64)
        cache_stride_pos = cache_stride_pos.to(tl.int64)
        out_stride_group = out_stride_group.to(tl.int64)
        out_stride_token = out_stride_token.to(tl.int64)
        scale_stride_group = scale_stride_group.to(tl.int64)
        scale_stride_k = scale_stride_k.to(tl.int64)

        # This program handles BLOCK_H consecutive heads; BLOCK_H divides
        # heads_per_group, so they all land in group g.
        first_head = pid_hb * BLOCK_H
        g = first_head // heads_per_group
        head_in_group = first_head % heads_per_group + tl.arange(0, BLOCK_H)
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()
            tl.extra.cuda.gdc_wait()
        # Padding rows in the TMA-aligned scale buffer: fill with zero and skip quant.
        if pid_token >= num_tokens:
            if not QUANTIZE:
                return
            if TMA_ALIGNED_SCALES:
                packed_offsets = tl.arange(0, CHUNKS_PER_HEAD // 4)
                scale_addr = (
                    scale_ptr
                    + g * scale_stride_group
                    + pid_token
                    + (
                        head_in_group[:, None] * (CHUNKS_PER_HEAD // 4)
                        + packed_offsets[None, :]
                    )
                    * scale_stride_k
                )
                tl.store(
                    scale_addr,
                    tl.zeros((BLOCK_H, CHUNKS_PER_HEAD // 4), dtype=tl.int32),
                )
            else:
                block_offsets = tl.arange(0, CHUNKS_PER_HEAD)
                scale_addrs = (
                    scale_ptr
                    + g * scale_stride_group
                    + pid_token
                    + (
                        head_in_group[:, None] * CHUNKS_PER_HEAD
                        + block_offsets[None, :]
                    )
                    * scale_stride_k
                )
                tl.store(
                    scale_addrs, tl.zeros((BLOCK_H, CHUNKS_PER_HEAD), dtype=tl.float32)
                )
            return

        HEAD_DIM: tl.constexpr = CHUNKS_PER_HEAD * QUANT_GROUP_SIZE
        offsets = tl.arange(0, HEAD_DIM)
        input_base = (
            o_ptr
            + pid_token * o_stride_token
            + (first_head + tl.arange(0, BLOCK_H))[:, None] * o_stride_head
        )
        x = tl.load(input_base + offsets[None, :]).to(tl.float32)

        # GPT-J inverse RoPE on (even, odd) pairs, swapped in registers rather
        # than re-loading each element's partner from global memory.
        pos = tl.load(positions_ptr + pid_token)
        cache_base = cos_sin_cache_ptr + pos * cache_stride_pos
        pair = tl.arange(0, HEAD_DIM // 2)
        is_rope_pair = pair >= NOPE_DIM // 2
        cs_idx = tl.maximum(pair - NOPE_DIM // 2, 0)
        cos_v = tl.load(cache_base + cs_idx, mask=is_rope_pair, other=1.0)[None, :]
        sin_v = tl.load(cache_base + HALF_ROPE + cs_idx, mask=is_rope_pair, other=0.0)[
            None, :
        ]
        even, odd = tl.split(tl.reshape(x, (BLOCK_H, HEAD_DIM // 2, 2)))
        rope = is_rope_pair[None, :]
        rot_even = tl.where(rope, even * cos_v + odd * sin_v, even)
        rot_odd = tl.where(rope, odd * cos_v - even * sin_v, odd)
        x = tl.reshape(tl.join(rot_even, rot_odd), (BLOCK_H, HEAD_DIM))

        out_ptrs = (
            out_ptr
            + g * out_stride_group
            + pid_token * out_stride_token
            + head_in_group[:, None] * HEAD_DIM
            + offsets[None, :]
        )
        if not QUANTIZE:
            tl.store(out_ptrs, x)
            return

        x_3d = tl.reshape(tl.abs(x), (BLOCK_H, CHUNKS_PER_HEAD, QUANT_GROUP_SIZE))
        block_absmax = tl.maximum(tl.max(x_3d, axis=2), eps)
        scale_raw = block_absmax * (1.0 / fp8_max)
        scales = tl.math.exp2(tl.ceil(tl.log2(scale_raw)))

        scales_exp = tl.reshape(
            tl.broadcast_to(
                tl.reshape(scales, (BLOCK_H, CHUNKS_PER_HEAD, 1)),
                (BLOCK_H, CHUNKS_PER_HEAD, QUANT_GROUP_SIZE),
            ),
            (BLOCK_H, HEAD_DIM),
        )
        x_quant = tl.clamp(x / scales_exp, -fp8_max, fp8_max).to(tl.float8e4nv)
        tl.store(out_ptrs, x_quant)

        if TMA_ALIGNED_SCALES:
            scale_bits = scales.to(tl.int32, bitcast=True)
            ue8m0_bytes = (scale_bits >> 23) & 0xFF
            packed_val = tl.sum(
                tl.reshape(ue8m0_bytes, (BLOCK_H, CHUNKS_PER_HEAD // 4, 4))
                << (tl.arange(0, 4)[None, None, :] * 8),
                axis=2,
            )
            packed_offsets = tl.arange(0, CHUNKS_PER_HEAD // 4)
            scale_addr = (
                scale_ptr
                + g * scale_stride_group
                + pid_token
                + (
                    head_in_group[:, None] * (CHUNKS_PER_HEAD // 4)
                    + packed_offsets[None, :]
                )
                * scale_stride_k
            )
            tl.store(scale_addr, packed_val)
        else:
            block_offsets = tl.arange(0, CHUNKS_PER_HEAD)
            scale_addrs = (
                scale_ptr
                + g * scale_stride_group
                + pid_token
                + (head_in_group[:, None] * CHUNKS_PER_HEAD + block_offsets[None, :])
                * scale_stride_k
            )
            tl.store(scale_addrs, scales)

    def dispatch(
        self,
        *,
        heads_per_group: int,
        head_dim: int,
        nope_dim: int,
        rope_dim: int,
        quant_group_size: int,
        num_warps: int,
        runtime_fp8_max: float | None = None,
        runtime_chunks_per_head: int | None = None,
        runtime_nope_dim: int | None = None,
        runtime_half_rope: int | None = None,
        **compile_key_fields: bool,
    ) -> CompileKey:
        fp8_max = (
            runtime_fp8_max
            if runtime_fp8_max is not None
            else torch.finfo(torch.float8_e4m3fn).max
        )
        chunks_per_head = (
            runtime_chunks_per_head
            if runtime_chunks_per_head is not None
            else head_dim // quant_group_size
        )
        nope_dim = runtime_nope_dim if runtime_nope_dim is not None else nope_dim
        half_rope = (
            runtime_half_rope if runtime_half_rope is not None else rope_dim // 2
        )
        return self.CompileKey(
            **compile_key_fields,
            heads_per_group=heads_per_group,
            fp8_max=fp8_max,
            quant_group_size=quant_group_size,
            chunks_per_head=chunks_per_head,
            nope_dim=nope_dim,
            half_rope=half_rope,
            num_warps=num_warps,
        )

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        hf_config = vllm_config.model_config.hf_config
        if hf_config is None:
            return []

        tp_size = vllm_config.parallel_config.tensor_parallel_size
        num_heads = int(getattr(hf_config, "num_attention_heads", 0) or 0)
        num_groups = int(getattr(hf_config, "o_groups", 0) or 0)
        if num_heads <= 0 or num_groups <= 0:
            return []

        local_heads = num_heads // tp_size
        local_groups = num_groups // tp_size
        if local_groups <= 0:
            return []

        capability = current_platform.get_device_capability()
        if capability is None:
            return []
        # Below SM89 no variant of this kernel compiles (the fp8e4nv cast is
        # visited even for QUANTIZE=False) and the wrapper routes the call to
        # the torch fallback instead.
        if not _supports_fp8e4nv_in_triton():
            return []

        head_dim = int(getattr(hf_config, "head_dim", 512) or 512)
        rope_dim = int(getattr(hf_config, "qk_rope_head_dim", 64) or 64)
        return self._trace_dispatch(self.dispatch)(
            heads_per_group=local_heads // local_groups,
            head_dim=head_dim,
            nope_dim=head_dim - rope_dim,
            rope_dim=rope_dim,
            quant_group_size=128,
            tma_aligned_scales=capability.major >= 10,
            launch_pdl=current_platform.is_arch_support_pdl(),
            quantize=True,
            num_warps=WarmupChoices(1, 4),
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        head_dim = compile_key.chunks_per_head * compile_key.quant_group_size
        out_dim = compile_key.heads_per_group * head_dim
        scale_dtype = torch.int32 if compile_key.tma_aligned_scales else torch.float32
        return dict(
            o=TritonWarmupTensor(
                torch.bfloat16,
                shape=(1, compile_key.heads_per_group, head_dim),
            ),
            positions=TritonWarmupTensor(torch.int64),
            cos_sin_cache=TritonWarmupTensor(
                torch.float32,
                shape=(1, compile_key.half_rope * 2),
            ),
            out_buf=TritonWarmupTensor(
                torch.float8_e4m3fn if compile_key.quantize else torch.bfloat16,
                shape=(compile_key.heads_per_group, 1, out_dim),
                strides=(out_dim, out_dim, 1),
            ),
            scale_buf=TritonWarmupTensor(
                scale_dtype,
                shape=(compile_key.heads_per_group, 1, 16),
                strides=(16, 16, 16),
            ),
            num_tokens=1,
            heads_per_group=compile_key.heads_per_group,
            quant_group_size=compile_key.quant_group_size,
            chunks_per_head=compile_key.chunks_per_head,
            nope_dim=compile_key.nope_dim,
            half_rope=compile_key.half_rope,
            tma_aligned_scales=compile_key.tma_aligned_scales,
            quantize=compile_key.quantize,
            fp8_max=compile_key.fp8_max,
            launch_pdl=compile_key.launch_pdl,
            num_warps=compile_key.num_warps,
            grid=(
                1,
                compile_key.heads_per_group
                // _heads_per_program(compile_key.heads_per_group),
            ),
        )

    @kernel_launcher
    def __call__(
        self,
        o: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        out_buf: torch.Tensor,
        scale_buf: torch.Tensor,
        num_tokens: int,
        *,
        heads_per_group: int,
        quant_group_size: int,
        chunks_per_head: int,
        nope_dim: int,
        half_rope: int,
        tma_aligned_scales: bool,
        quantize: bool,
        fp8_max: float,
        launch_pdl: bool,
        num_warps: int,
        grid: tuple[int, int],
    ) -> LaunchSpec:
        return grid, dict(
            out_ptr=out_buf,
            scale_ptr=scale_buf,
            o_stride_token=o.stride(0),
            o_stride_head=o.stride(1),
            cache_stride_pos=cos_sin_cache.stride(0),
            out_stride_group=out_buf.stride(0),
            out_stride_token=out_buf.stride(1),
            scale_stride_group=scale_buf.stride(0) if quantize else 0,
            scale_stride_k=scale_buf.stride(2) if quantize else 0,
            eps=1e-10,
            QUANT_GROUP_SIZE=quant_group_size,
            CHUNKS_PER_HEAD=chunks_per_head,
            NOPE_DIM=nope_dim,
            HALF_ROPE=half_rope,
            QUANTIZE=quantize,
            TMA_ALIGNED_SCALES=tma_aligned_scales,
            BLOCK_H=_heads_per_program(heads_per_group),
            launch_pdl=launch_pdl,
            num_stages=1,
            num_warps=num_warps,
        )


def fused_inv_rope_fp8_quant(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    n_groups: int,
    heads_per_group: int,
    nope_dim: int = 448,
    rope_dim: int = 64,
    quant_group_size: int = 128,
    tma_aligned_scales: bool = False,
    quantize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused inverse RoPE + block-scaled FP8 quantization.

    Args:
        o: Attention output [num_tokens, num_heads, head_dim] bf16.
        positions: Token positions [num_tokens] int64.
        cos_sin_cache: Precomputed [max_pos, rope_dim] with cos||sin.
        n_groups: Number of output groups.
        heads_per_group: Heads per group.
        nope_dim: Non-RoPE dimensions per head (default 448).
        rope_dim: RoPE dimensions per head (default 64).
        quant_group_size: FP8 quantization block size (default 128).
        tma_aligned_scales: Output INT32 packed UE8M0 for SM100 (True)
                            or FP32 for SM90 (False).
        quantize: Quantize the rotated output to FP8 and return its scales.

    Returns:
        Rotated output in [T, G, D] and its FP8 scales. The scale tensor is
        empty when quantization is disabled.

    """
    from vllm.utils.deep_gemm import get_tma_aligned_size

    num_tokens, num_heads, head_dim = o.shape
    assert num_heads == n_groups * heads_per_group
    assert head_dim == nope_dim + rope_dim
    assert head_dim % quant_group_size == 0
    assert rope_dim % 2 == 0
    assert cos_sin_cache.shape[-1] == rope_dim
    assert cos_sin_cache.dtype == torch.float32

    d = heads_per_group * head_dim
    num_scale_blocks = d // quant_group_size
    chunks_per_head = head_dim // quant_group_size

    fp8_dtype = torch.float8_e4m3fn
    fp8_max = torch.finfo(fp8_dtype).max

    tma_aligned_T = get_tma_aligned_size(num_tokens, 4) if quantize else num_tokens
    if quantize and tma_aligned_scales:
        assert chunks_per_head % 4 == 0
        packed_sf_k = (num_scale_blocks + 3) // 4
        scale_inner = packed_sf_k
    elif quantize:
        scale_inner = num_scale_blocks
    else:
        scale_inner = 0

    # Run kernel through a custom op so inductor sees an opaque boundary.
    # It's a pytorch bug, see https://github.com/vllm-project/vllm/issues/41106
    out_buf, scale_buf = torch.ops.vllm.fused_inv_rope_fp8_quant_kernel(
        o,
        positions,
        cos_sin_cache,
        heads_per_group,
        quant_group_size,
        chunks_per_head,
        nope_dim,
        rope_dim // 2,
        tma_aligned_scales,
        fp8_max,
        tma_aligned_T,
        num_tokens,
        n_groups,
        d,
        scale_inner,
        quantize,
    )
    output = out_buf.transpose(0, 1)
    scales = scale_buf.transpose(0, 1) if quantize else scale_buf
    return output, scales


def _supports_fp8e4nv_in_triton() -> bool:
    """Whether the fused Triton quant kernel can run here.

    ROCm / XPU keep their native casts. On CUDA the floor is sm_89; below it
    the caller uses a torch-only implementation (bit-correct via PyTorch's
    software-emulated `torch.float8_e4m3fn` cast, but slower).
    """
    if not current_platform.is_cuda():
        return True
    return cuda_supports_fp8e4nv_in_triton(unknown=True)


def _fused_inv_rope_fp8_quant_torch(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    heads_per_group: int,
    quant_group_size: int,
    chunks_per_head: int,
    nope_dim: int,
    half_rope: int,
    tma_aligned_scales: bool,
    fp8_max: float,
    tma_aligned_T: int,
    num_tokens: int,
    n_groups: int,
    d: int,
    scale_inner: int,
    quantize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-torch fallback for sm_8x (no native fp8e4nv cast).

    Mirrors `_fused_inv_rope_fp8_quant_per_head` step-for-step:
      1. Inverse RoPE on the trailing rope_dim elements of each head.
      2. Block absmax over `quant_group_size` chunks,
         scale = 2^ceil(log2(amax/fp8_max)).
      3. Cast clamped (x / scale) to torch.float8_e4m3fn.
      4. Pack scales: TMA-aligned UE8M0 bytes -> int32 (tma_aligned_scales=True),
         or per-block fp32 (tma_aligned_scales=False).

    Layout matches the Triton kernel: fp8_buf (n_groups, T, d),
    scale_buf with stride (scale_inner * tma_aligned_T, 1, tma_aligned_T).
    """
    head_dim = chunks_per_head * quant_group_size
    rope_dim = half_rope * 2
    assert nope_dim == head_dim - rope_dim

    num_heads = o.shape[1]
    assert num_heads == n_groups * heads_per_group
    assert o.shape[-1] == head_dim

    # 1. Inverse RoPE on the rope_dim trailing elements.
    safe_positions = positions.clamp(0, cos_sin_cache.shape[0] - 1)
    cos_sin = cos_sin_cache[safe_positions].to(torch.float32)
    cos = cos_sin[:, :half_rope]
    sin = cos_sin[:, half_rope:]
    o_f32 = o.to(torch.float32)
    nope = o_f32[..., :nope_dim]
    rope = o_f32[..., nope_dim:]
    r_even = rope[..., 0::2]
    r_odd = rope[..., 1::2]
    cos_b = cos[:, None, :]
    sin_b = sin[:, None, :]
    new_even = r_even * cos_b + r_odd * sin_b
    new_odd = -r_even * sin_b + r_odd * cos_b
    rope_rotated = torch.empty_like(rope)
    rope_rotated[..., 0::2] = new_even
    rope_rotated[..., 1::2] = new_odd
    x = torch.cat([nope, rope_rotated], dim=-1)
    # x: (T, num_heads, head_dim) fp32
    scale_buf_dtype = torch.int32 if tma_aligned_scales else torch.float32
    if not quantize:
        out_buf = (
            x.to(o.dtype).view(num_tokens, n_groups, d).transpose(0, 1).contiguous()
        )
        return out_buf, torch.empty(0, dtype=scale_buf_dtype, device=o.device)

    # 2. Block-scaled absmax. Group head_dim into chunks_per_head blocks.
    x_g = x.view(
        num_tokens, n_groups, heads_per_group, chunks_per_head, quant_group_size
    )
    absmax = x_g.abs().amax(dim=-1).clamp_min(1e-10)  # (T, G, H_g, chunks)
    scale_raw = absmax / fp8_max
    log2_scale = torch.ceil(torch.log2(scale_raw))
    scale = torch.pow(2.0, log2_scale).to(torch.float32)  # power-of-2 fp32 scale

    # 3. Clamp + scale + cast.
    scale_e = scale.unsqueeze(-1).expand_as(x_g)
    x_q = (x_g / scale_e).clamp(-fp8_max, fp8_max)
    fp8_grouped = x_q.to(torch.float8_e4m3fn)  # software cast on Ampere
    # (T, G, H_g, chunks, qgroup) -> (T, G, H_g * head_dim) -> (G, T, d)
    fp8_buf = fp8_grouped.view(num_tokens, n_groups, d).transpose(0, 1).contiguous()

    # 4. Pack scales. The kernel writes scale_buf with stride layout:
    #    (scale_inner * tma_aligned_T, 1, tma_aligned_T): this is "scale-major"
    #    along the token axis. We allocate the same flat buffer, fill it via
    #    the same as_strided, and write into the (G, T, scale_inner) view.
    scale_buf_dtype = torch.int32 if tma_aligned_scales else torch.float32
    scale_buf_flat = torch.empty(
        n_groups * scale_inner * tma_aligned_T,
        dtype=scale_buf_dtype,
        device=o.device,
    )
    scale_buf = scale_buf_flat.as_strided(
        (n_groups, num_tokens, scale_inner),
        (scale_inner * tma_aligned_T, 1, tma_aligned_T),
    )

    # scale shape: (T, G, H_g, chunks). Need to lay out as (G, T, scale_inner)
    # with scale_inner = packed_sf_k or num_scale_blocks.
    if tma_aligned_scales:
        # UE8M0 packed: extract biased fp32 exponent byte, pack 4 per int32.
        scale_bits = scale.view(torch.int32)
        ue8m0 = (scale_bits >> 23) & 0xFF  # (T, G, H_g, chunks) int32
        # Per (token, head_in_group), pack `chunks_per_head` ue8m0 bytes into
        # ceil(chunks_per_head / 4) int32 words. The kernel stores these at
        # `scale_addr = scale_ptr + g*sg + pid_token + head_in_group*ssk`,
        # which means scale_inner = packed_sf_k * heads_per_group only when
        # chunks_per_head == 4, see the kernel for the exact layout.
        # In the typical V4 config (chunks_per_head=4), each head produces
        # exactly one int32 packed word per (token, head_in_group).
        assert chunks_per_head == 4, (
            f"torch fallback only validated for chunks_per_head=4 "
            f"(got {chunks_per_head}). Other shapes need explicit packing."
        )
        packed = (
            ue8m0[..., 0]
            | (ue8m0[..., 1] << 8)
            | (ue8m0[..., 2] << 16)
            | (ue8m0[..., 3] << 24)
        )  # (T, G, H_g)
        # Layout into (G, T, heads_per_group) with the kernel's stride.
        for g in range(n_groups):
            for h in range(heads_per_group):
                scale_buf[g, :, h] = packed[:, g, h]
    else:
        # Per-chunk fp32. scale_inner = heads_per_group * chunks_per_head.
        # Kernel writes scale[g, pid_token, qb_indices] where
        # qb_indices = head_in_group * chunks_per_head + arange(chunks_per_head).
        scale_per_token = scale.transpose(0, 1).reshape(
            n_groups, num_tokens, scale_inner
        )
        scale_buf.copy_(scale_per_token)

    return fp8_buf, scale_buf


def _fused_inv_rope_fp8_quant_kernel_impl(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    heads_per_group: int,
    quant_group_size: int,
    chunks_per_head: int,
    nope_dim: int,
    half_rope: int,
    tma_aligned_scales: bool,
    fp8_max: float,
    tma_aligned_T: int,
    num_tokens: int,
    n_groups: int,
    d: int,
    scale_inner: int,
    quantize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not _supports_fp8e4nv_in_triton():
        if quantize:
            logger.warning_once(
                "Fused inverse-RoPE + FP8 quant Triton kernel unavailable "
                "(tl.float8e4nv needs sm_89+); using the slower torch "
                "implementation."
            )
        return _fused_inv_rope_fp8_quant_torch(
            o,
            positions,
            cos_sin_cache,
            heads_per_group,
            quant_group_size,
            chunks_per_head,
            nope_dim,
            half_rope,
            tma_aligned_scales,
            fp8_max,
            tma_aligned_T,
            num_tokens,
            n_groups,
            d,
            scale_inner,
            quantize=quantize,
        )
    scale_dtype = torch.int32 if tma_aligned_scales else torch.float32
    out_buf = torch.empty(
        (n_groups, num_tokens, d),
        dtype=torch.float8_e4m3fn if quantize else o.dtype,
        device=o.device,
    )
    if quantize:
        scale_buf = torch.empty(
            n_groups * scale_inner * tma_aligned_T,
            dtype=scale_dtype,
            device=o.device,
        ).as_strided(
            (n_groups, num_tokens, scale_inner),
            (scale_inner * tma_aligned_T, 1, tma_aligned_T),
        )
    else:
        scale_buf = torch.empty(0, dtype=scale_dtype, device=o.device)
    grid = (
        tma_aligned_T,
        n_groups * heads_per_group // _heads_per_program(heads_per_group),
    )
    # Few programs (decode): more warps per program for latency. Many (prefill):
    # one warp each, so more programs stay resident and keep HBM busy.
    num_warps = 4 if grid[0] * grid[1] < 2048 else 1
    launch_pdl = current_platform.is_arch_support_pdl()
    _FUSED_INV_ROPE_FP8_QUANT_KERNEL(
        o,
        positions,
        cos_sin_cache,
        out_buf,
        scale_buf,
        num_tokens,
        heads_per_group=heads_per_group,
        quant_group_size=quant_group_size,
        chunks_per_head=chunks_per_head,
        nope_dim=nope_dim,
        half_rope=half_rope,
        tma_aligned_scales=tma_aligned_scales,
        quantize=quantize,
        fp8_max=fp8_max,
        launch_pdl=launch_pdl,
        num_warps=num_warps,
        grid=grid,
    )
    return out_buf, scale_buf


def _fused_inv_rope_fp8_quant_kernel_fake(
    o: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    heads_per_group: int,
    quant_group_size: int,
    chunks_per_head: int,
    nope_dim: int,
    half_rope: int,
    tma_aligned_scales: bool,
    fp8_max: float,
    tma_aligned_T: int,
    num_tokens: int,
    n_groups: int,
    d: int,
    scale_inner: int,
    quantize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    scale_dtype = torch.int32 if tma_aligned_scales else torch.float32
    out_buf = torch.empty(
        (n_groups, num_tokens, d),
        dtype=torch.float8_e4m3fn if quantize else o.dtype,
        device=o.device,
    )
    if not quantize:
        return out_buf, torch.empty(0, dtype=scale_dtype, device=o.device)
    scale_buf = torch.empty(
        n_groups * scale_inner * tma_aligned_T,
        dtype=scale_dtype,
        device=o.device,
    ).as_strided(
        (n_groups, num_tokens, scale_inner),
        (scale_inner * tma_aligned_T, 1, tma_aligned_T),
    )
    return out_buf, scale_buf


direct_register_custom_op(
    op_name="fused_inv_rope_fp8_quant_kernel",
    op_func=_fused_inv_rope_fp8_quant_kernel_impl,
    fake_impl=_fused_inv_rope_fp8_quant_kernel_fake,
)


_FUSED_INV_ROPE_FP8_QUANT_KERNEL = FusedInvRopeFP8QuantKernel()
