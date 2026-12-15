# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.v1.core.kv_cache_planning import _promote_local_kv_cache_specs
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    KVQuantMode,
    MLAAttentionSpec,
)


def _packed_dsv4_swa_spec(
    cache_dtype: str,
) -> MLAAttentionSpec:
    is_fp8 = cache_dtype == "fp8_ds_mla"
    return MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=512,
        dtype=torch.uint8,
        kv_quant_mode=(KVQuantMode.FP8_PER_TENSOR if is_fp8 else KVQuantMode.NONE),
        cache_dtype_str=cache_dtype,
        state_content_bytes=584 if is_fp8 else 528,
        alignment=576 if is_fp8 else 528,
        tokens_per_state=1,
        model_version="deepseek_v4",
    )


@pytest.mark.parametrize(
    ("cache_dtype", "quant_mode", "bytes_per_token"),
    [
        ("fp8_ds_mla", KVQuantMode.FP8_PER_TENSOR, 584),
        ("int8_ds_mla", KVQuantMode.NONE, 528),
    ],
)
def test_dsv4_packed_swa_spec_preserves_quantized_shape_selection(
    cache_dtype: str,
    quant_mode: KVQuantMode,
    bytes_per_token: int,
):
    spec = _packed_dsv4_swa_spec(cache_dtype)

    assert spec.kv_quant_mode == quant_mode
    assert spec.cache_dtype_str == cache_dtype
    assert spec.real_page_size_bytes == 64 * bytes_per_token


@pytest.mark.parametrize(
    ("cache_dtype", "quant_mode", "alignment", "bytes_per_token"),
    [
        ("fp8_ds_mla", KVQuantMode.FP8_PER_TENSOR, 576, 584),
        ("int8_ds_mla", KVQuantMode.NONE, 528, 528),
    ],
)
def test_dsv4_packed_swa_promotion_preserves_quantized_shape_selection(
    cache_dtype: str,
    quant_mode: KVQuantMode,
    alignment: int,
    bytes_per_token: int,
):
    swa = _packed_dsv4_swa_spec(cache_dtype)
    full = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        max_tp_shards=1,
        head_size=512,
        dtype=torch.uint8,
        kv_quant_mode=quant_mode,
        cache_dtype_str=cache_dtype,
        state_content_bytes=bytes_per_token,
        alignment=alignment,
        tokens_per_state=4,
        model_version="deepseek_v4",
    )

    promoted = _promote_local_kv_cache_specs(
        {
            "swa": SlidingWindowManager.layer_config(swa, sliding_window=128),
            "full": FullAttentionManager.layer_config(full),
        }
    )["swa"].spec

    assert isinstance(promoted, MLAAttentionSpec)
    assert promoted.kv_quant_mode == quant_mode
    assert promoted.cache_dtype_str == cache_dtype
    assert promoted.alignment == alignment
    assert promoted.real_page_size_bytes == 256 * bytes_per_token
