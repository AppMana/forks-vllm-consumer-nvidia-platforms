# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from tests.v1.core.utils import full_layer, plan_kv_cache
from vllm.config import ModelConfig, VllmConfig
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode


def _attention_spec(dtype: torch.dtype) -> AttentionSpec:
    quant_mode = (
        KVQuantMode.FP8_PER_TENSOR if dtype == torch.float8_e4m3fn else KVQuantMode.NONE
    )
    return AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=128,
        dtype=dtype,
        kv_quant_mode=quant_mode,
    )


def test_packed_mixed_precision_cache_requires_block_zeroing():
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    vllm_config.cache_config.kv_cache_layout = "BLNHC"
    layers = {
        "fp8_layer": full_layer(_attention_spec(torch.float8_e4m3fn)),
        "bf16_layer": full_layer(_attention_spec(torch.bfloat16)),
    }
    sched_config, [worker_config] = plan_kv_cache(vllm_config, [layers], [10 << 20])

    assert worker_config.has_mixed_precision_kv_cache
    assert worker_config.needs_kv_cache_zeroing
    assert sched_config.needs_kv_cache_zeroing
