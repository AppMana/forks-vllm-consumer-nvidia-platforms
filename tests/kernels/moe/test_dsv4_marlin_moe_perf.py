# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct W4A16 Marlin vs W4A8 Humming comparison at DSV4 TP=2 prefill shapes."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization.dsv4_int import (
    Dsv4Int4MoEMethod,
    Dsv4IntConfig,
)
from vllm.transformers_utils.configs.dsv4.kernel_config import (
    DENSE_EXPERTS_INT8_ACTIVATION,
)
from vllm.utils.import_utils import has_humming

HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 2048
GROUP_SIZE = 32
TOPK = 8

pytestmark = pytest.mark.skipif(
    os.environ.get("DSV4_RUN_PERF_TESTS") != "1",
    reason="set DSV4_RUN_PERF_TESTS=1 for the allocation-heavy performance probe",
)


def _elapsed_ms(call, iterations: int = 3) -> float:
    call()
    torch.accelerator.synchronize()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(iterations):
        call()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / iterations


def _make_layer(
    w13_source: torch.Tensor,
    w2_source: torch.Tensor,
    w13_scale_source: torch.Tensor,
    w2_scale_source: torch.Tensor,
    *,
    int8_activations: bool,
) -> tuple[RoutedExperts, Dsv4Int4MoEMethod]:
    device = w13_source.device
    experts = w13_source.shape[0]
    quant_cfg = Dsv4IntConfig(
        config_groups={
            "experts_w4a16": {"weights": {"num_bits": 4, "type": "int"}},
            "linears_w8a16": {"weights": {"num_bits": 8, "type": "int"}},
        },
        vllm={"kernels": [DENSE_EXPERTS_INT8_ACTIVATION] if int8_activations else []},
    )
    moe_cfg = make_dummy_moe_config(
        num_experts=experts,
        hidden_dim=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        experts_per_token=TOPK,
        in_dtype=torch.bfloat16,
    )
    layer = RoutedExperts(
        "model.layers.0.mlp.experts",
        torch.bfloat16,
        moe_cfg,
        quant_cfg,
        expert_map_manager=SimpleNamespace(
            local_num_experts=experts,
            num_fused_shared_experts=0,
            placement_strategy="linear",
            expert_map=None,
            expert_mask=None,
            routing_tables=None,
            map_global_to_local=lambda index: index,
        ),
    ).to(device)
    layer.w13_weight.data.copy_(w13_source)
    layer.w2_weight.data.copy_(w2_source)
    layer.w13_weight_scale.data.copy_(w13_scale_source)
    layer.w2_weight_scale.data.copy_(w2_scale_source)
    method = layer.quant_method
    assert isinstance(method, Dsv4Int4MoEMethod)
    method.process_weights_after_loading(layer)
    return layer, method


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.skipif(not has_humming(), reason="requires humming for W4A8")
@pytest.mark.parametrize("tokens", [1024, 8192])
def test_dsv4_marlin_prefill_w4a16_vs_w4a8(tokens: int) -> None:
    from vllm.v1.worker.workspace import init_workspace_manager

    torch.manual_seed(121 + tokens)
    device = torch.device("cuda")
    init_workspace_manager(device)
    experts = 16
    w13_source = torch.randint(
        -128,
        128,
        (experts, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE // 2),
        dtype=torch.int8,
        device=device,
    )
    w2_source = torch.randint(
        -128,
        128,
        (experts, HIDDEN_SIZE, INTERMEDIATE_SIZE // 2),
        dtype=torch.int8,
        device=device,
    )
    w13_scales = (
        torch.rand(
            experts,
            2 * INTERMEDIATE_SIZE,
            HIDDEN_SIZE // GROUP_SIZE,
            dtype=torch.float32,
            device=device,
        )
        * 0.02
        + 0.001
    ).to(torch.bfloat16)
    w2_scales = (
        torch.rand(
            experts,
            HIDDEN_SIZE,
            INTERMEDIATE_SIZE // GROUP_SIZE,
            dtype=torch.float32,
            device=device,
        )
        * 0.02
        + 0.001
    ).to(torch.bfloat16)
    variants = {
        "w4a16": _make_layer(
            w13_source,
            w2_source,
            w13_scales,
            w2_scales,
            int8_activations=False,
        ),
        "w4a8": _make_layer(
            w13_source,
            w2_source,
            w13_scales,
            w2_scales,
            int8_activations=True,
        ),
    }
    del w13_source, w2_source, w13_scales, w2_scales
    x = torch.randn(tokens, HIDDEN_SIZE, dtype=torch.bfloat16, device=device)
    scores = torch.rand(tokens, TOPK, dtype=torch.float32, device=device)
    topk_weights = scores / scores.sum(dim=-1, keepdim=True)
    topk_ids = torch.randint(
        0, experts, (tokens, TOPK), dtype=torch.int32, device=device
    )

    def call(name: str):
        from vllm.config import VllmConfig
        from vllm.forward_context import (
            is_forward_context_available,
            set_forward_context,
        )

        layer, method = variants[name]
        if is_forward_context_available():
            return method.apply(layer, x, topk_weights, topk_ids)
        with set_forward_context(None, VllmConfig()):
            return method.apply(layer, x, topk_weights, topk_ids)

    outputs = {name: call(name) for name in variants}
    for name, output in outputs.items():
        assert output.shape == x.shape, name
        assert torch.isfinite(output).all(), name
    w4a16_ms = _elapsed_ms(lambda: call("w4a16"), iterations=1)
    w4a8_ms = _elapsed_ms(lambda: call("w4a8"), iterations=1)
    print(
        f"tokens={tokens} hidden={HIDDEN_SIZE} intermediate={INTERMEDIATE_SIZE} "
        f"topk={TOPK} w4a16_ms={w4a16_ms:.3f} w4a8_ms={w4a8_ms:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    for token_count in (1024, 8192):
        test_dsv4_marlin_prefill_w4a16_vs_w4a8(token_count)
