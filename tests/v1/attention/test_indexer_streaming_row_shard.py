# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Streaming indexer scoring under ShardQ must carry each TP-local row's weights."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.layers.sparse_attn_indexer as indexer
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata


@pytest.mark.parametrize("rank", [0, 1, 2])
@pytest.mark.parametrize("streaming", [False, True])
def test_streaming_scores_use_matching_query_and_weight_rows(
    monkeypatch, rank, streaming
):
    sizes = [3, 2, 3]
    start, end = sum(sizes[:rank]), sum(sizes[: rank + 1])
    local_count = end - start
    gather_indices = torch.arange(start, end, dtype=torch.int64)
    chunks = [
        SimpleNamespace(
            token_start=chunk_start,
            token_end=chunk_end,
            cu_seqlen_ks=torch.zeros(chunk_end - chunk_start, dtype=torch.int32),
            cu_seqlen_ke=torch.arange(
                start + chunk_start + 1, start + chunk_end + 1, dtype=torch.int32
            ),
            local_cu_seq_lens=torch.tensor([0, 8], dtype=torch.int32),
            local_total_seq_lens=8,
            max_local_total_seq_lens=8,
            max_seqlen_k=8,
            skip_kv_gather=True,
            pcp_deinterleave_idx=None,
        )
        for chunk_start, chunk_end in [(0, 1), (1, local_count)]
    ]
    metadata = DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([8], dtype=torch.int32),
        max_seq_len=8,
        slot_mapping=torch.arange(8),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        num_prefill_tokens=8,
        prefill=SimpleNamespace(
            chunks=chunks,
            shardq_gather_indices=gather_indices,
            shardq_split=None,
        ),
    )
    monkeypatch.setattr(
        indexer,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={"indexer": metadata},
            cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
        ),
    )
    monkeypatch.setattr(
        indexer, "get_tensor_model_parallel_rank", lambda: rank, raising=False
    )
    monkeypatch.setattr(indexer, "_merge_dcp_topk_global", lambda *args, **kw: None)
    monkeypatch.setattr(
        indexer, "indexer_streaming_topk_prefill_enabled", lambda: streaming
    )
    monkeypatch.setattr(indexer, "_resolved_prefill_topk_slab_rows", lambda: 4)
    monkeypatch.setattr(
        indexer,
        "current_platform",
        SimpleNamespace(
            is_cuda=lambda: True,
            is_xpu=lambda: False,
            fp8_dtype=lambda: torch.float8_e4m3fn,
            get_device_capability=lambda: SimpleNamespace(major=8, minor=6),
            is_device_capability_family=lambda fam: fam == 80,
        ),
    )
    monkeypatch.setattr(
        indexer,
        "current_workspace_manager",
        lambda: SimpleNamespace(
            get_simultaneous=lambda *specs: [
                torch.zeros(shape, dtype=dtype) for shape, dtype in specs
            ]
        ),
    )
    calls = []

    def score(q, kv, weights, starts, ends, out, topk, **kwargs):
        row_ids = q[:, 0, 0].float()
        torch.testing.assert_close(weights[:, 0], row_ids + 100)
        torch.testing.assert_close(ends, row_ids.to(torch.int32) + 1)
        out.copy_(weights.to(torch.int32).expand(-1, topk))
        calls.extend(row_ids.tolist())

    monkeypatch.setattr(indexer, "streaming_prefill_topk", score)

    class DensePathSelected(Exception):
        pass

    def dense_score(*args, **kwargs):
        raise DensePathSelected

    monkeypatch.setattr(indexer, "fp8_fp4_mqa_logits", dense_score)
    q = torch.arange(8, dtype=torch.float32).reshape(8, 1, 1)
    weights = torch.arange(100, 108, dtype=torch.float32).reshape(8, 1)
    out = torch.full((8, 2), -7, dtype=torch.int32)
    with nullcontext() if streaming else pytest.raises(DensePathSelected):
        indexer.sparse_attn_indexer(
            hidden_states=torch.empty(8, 1),
            k_cache_prefix="indexer",
            kv_cache=torch.empty(0),
            q_quant=q,
            q_scale=None,
            k=None,
            weights=weights,
            quant_block_size=128,
            scale_fmt="ue8m0",
            topk_tokens=2,
            head_dim=128,
            max_model_len=8,
            total_seq_lens=8,
            topk_indices_buffer=out,
            skip_k_cache_insert=True,
            use_pcp=False,
            pcp_shard_decode_requests=False,
            dense_mha_metadata_layer_name="",
        )
    if not streaming:
        assert calls == []
        return
    assert calls == list(range(start, end))
    torch.testing.assert_close(
        out[:local_count], weights[start:end].to(torch.int32).expand(-1, 2)
    )
    assert torch.all(out[local_count:] == -1)
