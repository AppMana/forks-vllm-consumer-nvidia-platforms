# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import types
from types import SimpleNamespace

import torch

from vllm.model_executor.warmup.deepseek_v4_mhc_warmup import (
    _find_first_mhc_layer,
    _select_mhc_warmup_token_sizes,
    _warmup_layer_mhc,
)


class FakeMHCLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden_size = 8
        self.hc_mult = 2
        self.rms_norm_eps = 1e-6
        self.hc_eps = 1e-6
        self.hc_post_alpha = 1.0
        self.hc_sinkhorn_iters = 2
        self.hc_attn_fn = torch.empty(8, 16, dtype=torch.float32)
        self.hc_attn_scale = torch.empty(3, dtype=torch.float32)
        self.hc_attn_base = torch.empty(8, dtype=torch.float32)
        self.hc_ffn_fn = torch.empty(8, 16, dtype=torch.float32)
        self.hc_ffn_scale = torch.empty(3, dtype=torch.float32)
        self.hc_ffn_base = torch.empty(8, dtype=torch.float32)
        self.pre_calls: list[tuple[int, torch.Tensor]] = []
        self.fused_calls: list[tuple[int, torch.Tensor, int]] = []
        self.fused_norms: list[torch.Tensor | None] = []

    def hc_pre(
        self,
        residual: torch.Tensor,
        fn: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del scale, base
        self.pre_calls.append((residual.shape[0], fn))
        post_mix = torch.empty(residual.shape[0], self.hc_mult, 1, dtype=torch.float32)
        comb_mix = torch.empty(
            residual.shape[0], self.hc_mult, self.hc_mult, dtype=torch.float32
        )
        layer_input = torch.empty(
            residual.shape[0], self.hidden_size, dtype=residual.dtype
        )
        return layer_input, post_mix, comb_mix

    def mhc_fused_post_pre(
        self,
        layer_input: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        fn: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        rms_norm_eps: float,
        hc_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_alpha: float,
        hc_sinkhorn_iters: int,
        n_splits: int,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del layer_input, post_mix, comb_mix, scale, base
        assert rms_norm_eps == self.rms_norm_eps
        assert hc_eps == self.hc_eps
        assert hc_sinkhorn_eps == self.hc_eps
        assert hc_post_alpha == self.hc_post_alpha
        assert hc_sinkhorn_iters == self.hc_sinkhorn_iters
        self.fused_calls.append((residual.shape[0], fn, n_splits))
        self.fused_norms.append(kwargs.get("norm_weight"))
        return (
            torch.empty_like(residual),
            torch.empty(residual.shape[0], self.hc_mult, 1, dtype=torch.float32),
            torch.empty(
                residual.shape[0], self.hc_mult, self.hc_mult, dtype=torch.float32
            ),
            torch.empty(residual.shape[0], self.hidden_size, dtype=residual.dtype),
        )


def test_mhc_warmup_covers_every_decode_token_count() -> None:
    token_sizes = _select_mhc_warmup_token_sizes(
        max_tokens=16_384,
        cudagraph_capture_sizes=[],
    )

    assert set(range(1, 17)).issubset(token_sizes)


def test_mhc_warmup_covers_parallel_draft_scheduler_budget() -> None:
    from vllm.config import VllmConfig

    config = SimpleNamespace(
        num_lookahead_tokens=0,
        speculative_config=SimpleNamespace(
            max_num_new_slots_for_drafting=4,
            use_dflash=lambda: False,
            use_dspark=lambda: False,
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=1024,
            max_num_scheduled_tokens=None,
            max_num_seqs=32,
        ),
    )
    VllmConfig._set_max_num_scheduled_tokens(config)

    assert config.scheduler_config.max_num_scheduled_tokens == 1024
    token_sizes = _select_mhc_warmup_token_sizes(
        max_tokens=config.scheduler_config.max_num_batched_tokens,
        additional_token_sizes=[
            config.scheduler_config.max_num_batched_tokens
            - config.speculative_config.max_num_new_slots_for_drafting
        ],
        cudagraph_capture_sizes=[],
    )

    assert 1020 in token_sizes


def test_mhc_warmup_exercises_fused_post_pre() -> None:
    layer = FakeMHCLayer()

    _warmup_layer_mhc(layer, [1, 2, 4])

    expected_sizes = [1, 1, 2, 2, 4, 4]
    assert [size for size, _ in layer.pre_calls] == expected_sizes
    assert [size for size, _, _ in layer.fused_calls] == expected_sizes
    assert [n_splits for _, _, n_splits in layer.fused_calls] == [1] * 6
    expected_fns = [
        layer.hc_attn_fn,
        layer.hc_ffn_fn,
        layer.hc_attn_fn,
        layer.hc_ffn_fn,
        layer.hc_attn_fn,
        layer.hc_ffn_fn,
    ]
    assert all(
        actual is expected
        for actual, expected in zip(
            [fn for _, fn, _ in layer.fused_calls], expected_fns
        )
    )


def test_mhc_layer_discovery_matches_live_deepseek_v4_layer_shape() -> None:
    model = torch.nn.Module()
    model.config = types.SimpleNamespace(model_type="deepseek_v4")
    model.layer = FakeMHCLayer()

    assert _find_first_mhc_layer(model) is model.layer


def test_sparkinfer_warmup_exercises_broadcast_and_fused_norm(
    monkeypatch,
) -> None:
    from vllm.models.deepseek_v4.nvidia_sm12x import mhc as adapter

    layer = FakeMHCLayer()
    layer.use_sparkinfer_mhc = True
    layer.hc_attn_fn_broadcast = torch.empty(8, 8, dtype=torch.float32)
    layer.attn_norm = SimpleNamespace(weight=torch.ones(8), variance_epsilon=1.0e-6)
    layer.ffn_norm = SimpleNamespace(weight=torch.ones(8), variance_epsilon=1.0e-6)
    broadcast_sizes = []

    def fake_broadcast(x, *args, **kwargs):
        assert x.is_contiguous()
        broadcast_sizes.append(x.shape[0])
        residual = x[:, None, :].expand(-1, 2, -1).contiguous()
        return (
            residual,
            torch.empty(x.shape[0], 2, 1),
            torch.empty(x.shape[0], 2, 2),
            x,
        )

    monkeypatch.setattr(adapter, "sparkinfer_mhc_pre_broadcast", fake_broadcast)

    _warmup_layer_mhc(layer, [1, 4])

    assert broadcast_sizes == [1, 4]
    assert layer.fused_norms == [
        layer.attn_norm.weight,
        layer.ffn_norm.weight,
        layer.attn_norm.weight,
        layer.ffn_norm.weight,
    ]
