# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import os
import sys
from collections.abc import Callable, Generator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any

import numpy as np
import torch

from vllm import PoolingParams, SamplingParams
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.sparse_attn_indexer import (
    warmup_indexer_prefill_gather_kernel,
    warmup_indexer_prefill_logits_kernel,
    warmup_indexer_prefill_topk_kernel,
    warmup_indexer_streaming_topk_kernels,
)
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.triton_utils import HAS_TRITON
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.mla.indexer import (
    warmup_prefill_chunk_metadata_kernel,
)
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    CrossAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.request import Request
from vllm.v1.worker.extensible_kv_cache import (
    ensure_kv_cache_blocks,
    num_committable_kv_blocks,
)
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)

if HAS_TRITON:
    from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample


def _pp_size(model_runner: GPUModelRunner) -> int:
    return int(
        getattr(
            getattr(model_runner, "parallel_config", None),
            "pipeline_parallel_size",
            1,
        )
        or 1
    )


def pp_ranks_all_agree(model_runner: GPUModelRunner, local_ok: bool, what: str) -> bool:
    """Reduce a per-rank decision to one answer shared by every PP rank.

    Every warmup step that goes through `worker_execute_model` is
    collectively coupled. For a batch with scheduled tokens,
    `GPUWorker.execute_model` posts an UNBOUNDED, BLOCKING metadata
    rendezvous on both sides of each pipeline hop:
    `isend_tensor_dict` -> `send_object` -> `torch.distributed.send` and
    `irecv_tensor_dict` -> `recv_object` -> `torch.distributed.recv`
    (parallel_state.py:1062/852 and 1160/872). "isend" is a misnomer: only
    the payload tensors are async, the metadata handshake is not.

    So a rank that decides on its own to skip a warmup sequence does not
    just lose the warmup, it strands its neighbours forever. Any gate that
    reads RANK-LOCAL state (KV block counts, per-rank projected cache
    groups, anything sized from this rank's own memory) must therefore be
    reduced here, so all ranks either run the sequence or all skip it.

    Gates computed from configuration that is identical in every worker
    process do not need this and must not use it: a rank returning on such
    a gate is guaranteed to have every peer return with it, and routing it
    through a collective would itself be a place to hang. For the same
    reason, everything a caller evaluates before reaching this call must be
    plain attribute reads and arithmetic over state that already exists --
    a rank that raises on the way here strands the ranks that arrived.
    """
    if _pp_size(model_runner) <= 1 or not torch.distributed.is_initialized():
        return local_ok

    flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.MIN, group=get_pp_group().cpu_group
    )
    agreed = bool(flag.item())
    if local_ok and not agreed:
        logger.info(
            "Skipping %s on every PP rank because at least one rank cannot run "
            "it. The warmup only pays off if all ranks participate; a partial "
            "run deadlocks the pipeline.",
            what,
        )
    return agreed


def run_pp_coupled(
    model_runner: GPUModelRunner, what: str, body: Callable[[], None]
) -> None:
    """Run a PP-coupled warmup sequence, failing fast instead of hanging.

    Once the first transfer of the sequence has been posted, this rank owes
    its neighbours an exact number of matching transfers. Unwinding the
    stack (which under the multiproc executor just returns the worker to
    `worker_busy_loop`'s dequeue, multiproc_executor.py:1021-1039) leaves
    them parked in a rendezvous nothing will ever match, and the engine
    leader blocks reading rank 0's response before it ever sees the
    failure -- the deployment wedges with no error anywhere. Dying is the
    only way to release a blocked peer: it drops the transport and the
    executor's worker monitor fails the engine promptly. Mirrors the same
    reasoning already applied in multiproc_executor.py:1040-1065.
    """
    try:
        body()
    except BaseException:
        if _pp_size(model_runner) <= 1:
            raise
        logger.exception(
            "%s failed after PP transfers were already posted. Peer ranks are "
            "blocked in an unbounded send/recv rendezvous this rank can no "
            "longer match; exiting so they fail fast instead of deadlocking.",
            what,
        )
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


def _is_deepseek_v4_model_runner(model_runner: GPUModelRunner) -> bool:
    model_config = getattr(model_runner, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    architectures = getattr(hf_config, "architectures", None) or ()
    return any("DeepseekV4" in arch or "DeepSeekV4" in arch for arch in architectures)


def _parallel_draft_query_len(model_runner: GPUModelRunner) -> int | None:
    vllm_config = getattr(model_runner, "vllm_config", None)
    speculative_config = getattr(vllm_config, "speculative_config", None)
    method = getattr(speculative_config, "method", None)
    if method not in ("dflash", "dspark"):
        return None

    num_speculative_tokens = int(
        getattr(
            speculative_config,
            "num_speculative_tokens",
            getattr(model_runner, "num_speculative_steps", 0),
        )
    )
    if num_speculative_tokens <= 0:
        return None
    if method == "dflash":
        return 1 + num_speculative_tokens

    draft_model_config = getattr(speculative_config, "draft_model_config", None)
    hf_config = getattr(draft_model_config, "hf_config", None)
    sample_from_anchor = getattr(hf_config, "sample_from_anchor", True)
    return num_speculative_tokens if sample_from_anchor else 1 + num_speculative_tokens


def _prepare_dflash_inputs_block_size(
    max_target_query_len: int, num_query_per_req: int
) -> int:
    span = max(1, max_target_query_len + num_query_per_req)
    return min(256, 1 << (span - 1).bit_length())


def _missing_dflash_prepare_warmup_sizes(
    model_runner: GPUModelRunner, max_tokens: int
) -> set[int]:
    num_query_per_req = _parallel_draft_query_len(model_runner)
    if num_query_per_req is None or max_tokens <= 0:
        return set()

    num_speculative_steps = int(
        getattr(model_runner, "num_speculative_steps", num_query_per_req)
    )
    covered_target_sizes = {
        min(max_tokens, 1 + num_speculative_steps),
        min(max_tokens, 15),
        max(1, max_tokens - 1),
    }
    covered_block_sizes = {
        _prepare_dflash_inputs_block_size(size, num_query_per_req)
        for size in covered_target_sizes
    }

    missing_sizes: set[int] = set()
    for block_size in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        first_span = 1 if block_size == 1 else block_size // 2 + 1
        target_size = max(1, first_span - num_query_per_req)
        if target_size > max_tokens:
            continue
        if (
            _prepare_dflash_inputs_block_size(target_size, num_query_per_req)
            == block_size
            and block_size not in covered_block_sizes
        ):
            missing_sizes.add(target_size)
    return missing_sizes


def warmup_topk_topp_sampler(model_runner: GPUModelRunner) -> bool:
    """Warm top-k/top-p and raw/processed-logit Gumbel sampling."""
    if not HAS_TRITON or not getattr(model_runner, "is_last_pp_rank", False):
        return False

    device = getattr(model_runner, "device", None)
    model_config = getattr(model_runner, "model_config", None)
    get_vocab_size = getattr(model_config, "get_vocab_size", None)
    if not isinstance(device, torch.device) or not callable(get_vocab_size):
        return False

    vocab_size = int(get_vocab_size())
    if vocab_size <= 0:
        return False
    batch_size = max(8, int(getattr(model_runner, "decode_query_len", 1)))
    logits = torch.zeros((batch_size, vocab_size), dtype=torch.float32, device=device)
    top_k = torch.full(
        (batch_size,), min(50, vocab_size), dtype=torch.int32, device=device
    )
    top_p = torch.full((batch_size,), 0.9, dtype=torch.float32, device=device)

    apply_top_k_top_p_triton(logits, None, top_p)
    apply_top_k_top_p_triton(logits, top_k, None)
    apply_top_k_top_p_triton(logits, top_k, top_p)
    # FlashInfer can handle every synthetic random-sampling request while
    # greedy requests later reach Gumbel with raw BF16 or processed FP32
    # logits. Neither dtype may depend on the first live request to compile.
    mapping = torch.arange(batch_size, dtype=torch.int64, device=device)
    temperature = torch.zeros(batch_size, dtype=torch.float32, device=device)
    seeds = torch.zeros(batch_size, dtype=torch.int64, device=device)
    positions = torch.zeros_like(seeds)
    sampler = getattr(model_runner, "sampler", None)
    for dtype in dict.fromkeys(
        (torch.float32, getattr(model_config, "dtype", torch.float32))
    ):
        gumbel_sample(
            logits.to(dtype),
            mapping,
            temperature,
            seeds,
            positions,
            apply_temperature=False,
            is_drafting=False,
            use_fp64=getattr(sampler, "use_fp64_gumbel", False),
        )
    torch.accelerator.synchronize()
    logger.info("Triton top-k/top-p sampler warmup completed.")
    return True


def _reserved_block_count(
    num_tokens: int,
    group: KVCacheGroup,
    *,
    vllm_config: VllmConfig,
    num_lookahead_tokens: int,
    max_model_len: int,
    max_encoder_len: int,
    dcp_world_size: int = 1,
) -> int:
    """Number of blocks the scheduler would hold for a request of `num_tokens`.

    Warmup hand-builds its `SchedulerOutput`s, so it must reserve what
    `KVCacheManager.allocate_slots` reserves: the token range plus
    `num_lookahead_tokens`, where the speculator writes the KV of its drafts.
    A DCP-sharded block holds `dcp_world_size` times its tokens.
    """
    if not hasattr(group, "manager_config"):
        spec = group.kv_cache_spec
        num_tokens = min(num_tokens + num_lookahead_tokens, max_model_len)
        return cdiv(num_tokens, spec.block_size)
    block_size = group.block_size
    config = group.manager_config
    if issubclass(config.manager_cls, CircularBufferManager):
        # Circular caches keep their ring blocks for the request lifetime.
        return getattr(config.params, "num_ring_blocks", 1)
    if issubclass(config.manager_cls, CrossAttentionManager):
        # Cross-attention blocks cover the encoder sequence only.
        return cdiv(max_encoder_len, block_size)
    num_speculative_blocks = 0
    if isinstance(config.params, MambaManager.Params):
        # MambaManager appends speculative running-state blocks either way;
        # with prefix caching it sizes from the uncapped, lookahead-free token
        # range.
        num_speculative_blocks = config.params.num_speculative_blocks
        if config.params.enable_prefix_caching:
            return cdiv(num_tokens, block_size) + num_speculative_blocks
    if group.dcp_sharded:
        block_size *= dcp_world_size
    num_tokens = min(num_tokens + num_lookahead_tokens, max_model_len)
    num_blocks = cdiv(num_tokens, block_size) + num_speculative_blocks
    if isinstance(config.params, MambaManager.Params):
        # MambaManager may hold more blocks than its block-table row length.
        return num_blocks
    return min(num_blocks, group.max_num_blocks_per_req(vllm_config, max_model_len))


def _warmup_token_ids(model_runner: GPUModelRunner, num_tokens: int) -> list[int]:
    """Distinct-looking prompt token ids that stay within the vocabulary, which
    can be smaller than a full-budget or full-length prompt."""
    get_vocab_size = getattr(
        getattr(model_runner, "model_config", None), "get_vocab_size", None
    )
    vocab_size = int(get_vocab_size()) if callable(get_vocab_size) else 0
    return (
        [i % vocab_size for i in range(num_tokens)]
        if vocab_size > 0
        else list(range(num_tokens))
    )


def _max_num_tokens(model_runner: GPUModelRunner) -> int:
    val = getattr(model_runner, "max_num_tokens", None)
    if val is not None:
        return int(val)
    return int(model_runner.scheduler_config.max_num_batched_tokens)


def _num_scheduled_spec_tokens(model_runner: GPUModelRunner) -> int:
    val = getattr(
        getattr(model_runner, "vllm_config", None), "num_scheduled_spec_tokens", None
    )
    if val is not None:
        return int(val)
    return int(getattr(model_runner, "num_speculative_steps", 0) or 0)


def _speculative_config(model_runner: GPUModelRunner) -> Any:
    spec_config = getattr(model_runner, "speculative_config", None)
    if spec_config is not None:
        return spec_config
    return getattr(
        getattr(model_runner, "vllm_config", None), "speculative_config", None
    )


def _warmup_block_counter(
    model_runner: GPUModelRunner,
) -> Callable[[int, KVCacheGroup], int]:
    """Bind `_reserved_block_count` to `model_runner`'s reservation policy."""
    vllm_config = getattr(model_runner, "vllm_config", None)
    num_lookahead_tokens = int(getattr(vllm_config, "num_lookahead_tokens", 0) or 0)
    max_model_len = int(
        getattr(model_runner, "max_model_len", None) or _max_num_tokens(model_runner)
    )
    max_encoder_len = getattr(
        getattr(model_runner, "model_state", None), "max_encoder_len", 0
    )
    parallel_config = getattr(vllm_config, "parallel_config", None) or getattr(
        model_runner, "parallel_config", None
    )
    dcp_world_size = int(
        getattr(parallel_config, "decode_context_parallel_size", 1) or 1
    )

    def block_count(num_tokens: int, group: KVCacheGroup) -> int:
        return _reserved_block_count(
            num_tokens,
            group,
            vllm_config=vllm_config,  # type: ignore[arg-type]
            num_lookahead_tokens=num_lookahead_tokens,
            max_model_len=max_model_len,
            max_encoder_len=max_encoder_len,
            dcp_world_size=dcp_world_size,
        )

    return block_count


def _num_draft_slots(model_runner: GPUModelRunner) -> int:
    """Token budget the scheduler reserves per request for drafting."""
    spec_config = _speculative_config(model_runner)
    return spec_config.max_num_new_slots_for_drafting if spec_config is not None else 0


def _cap_num_warmup_reqs(
    model_runner: GPUModelRunner, num_reqs: int, num_tokens_per_req: int
) -> int:
    """Limit synthetic requests to the scheduler's token budget."""
    return min(
        num_reqs,
        _max_num_tokens(model_runner)
        // (num_tokens_per_req + _num_draft_slots(model_runner)),
    )


def _run_step(
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any] | None,
    scheduler_output: SchedulerOutput,
) -> None:
    """Run one synthetic step and wait for the GPU to finish it.

    UvaBufferPool reuses a staging slot two writes later, which is safe in
    serving because the engine waits on each step's output. Warmup discards
    the outputs, so without this a slow GPU reads slots already overwritten.
    """
    worker_execute_model(scheduler_output)
    if worker_sample_tokens is not None:
        worker_sample_tokens(None)
    torch.accelerator.synchronize()


class _WarmupBlockIds:
    """Hands out block IDs within each KV block pool, from 1: block 0 is the
    null block. IDs wrap within the blocks warmup may address, so a request
    too large for a pool shares blocks rather than leaving it."""

    def __init__(self, model_runner: GPUModelRunner) -> None:
        kv_cache_config = model_runner.kv_cache_config
        self._pool_ids = getattr(kv_cache_config, "block_pool_ids", None) or (
            [0] * len(kv_cache_config.kv_cache_groups)
        )
        num_pools = max(self._pool_ids, default=0) + 1
        self._model_runner = model_runner
        self._capacities = [num_committable_kv_blocks(model_runner)] + [
            kv_cache_config.pool_num_blocks(pool_id) for pool_id in range(1, num_pools)
        ]
        self._num_allocated = [0] * num_pools

    def _blocks_per_pool(self, block_counts: Sequence[int]) -> list[int]:
        per_pool = [0] * len(self._capacities)
        for pool_id, num_blocks in zip(self._pool_ids, block_counts):
            per_pool[pool_id] += num_blocks
        return per_pool

    def num_reqs_fitting(self, block_counts: Sequence[int]) -> int:
        """Requests holding `block_counts` blocks that every pool can hold."""
        return min(
            (
                (capacity - 1) // num_blocks
                for capacity, num_blocks in zip(
                    self._capacities, self._blocks_per_pool(block_counts)
                )
                if num_blocks
            ),
            default=sys.maxsize,
        )

    def ensure(self, num_reqs: int, block_counts: Sequence[int]) -> None:
        """Commit the extensible KV cache blocks `num_reqs` requests address."""
        num_blocks = 1 + num_reqs * self._blocks_per_pool(block_counts)[0]
        ensure_kv_cache_blocks(self._model_runner, min(num_blocks, self._capacities[0]))

    def alloc(self, block_counts: Sequence[int]) -> tuple[list[int], ...]:
        block_ids = []
        for pool_id, num_blocks in zip(self._pool_ids, block_counts):
            num_usable = self._capacities[pool_id] - 1
            start = self._num_allocated[pool_id]
            self._num_allocated[pool_id] += num_blocks
            block_ids.append(
                [
                    1 + i % num_usable if num_usable else 0
                    for i in range(start, start + num_blocks)
                ]
            )
        return tuple(block_ids)


@contextmanager
def _fixed_draft_counts(model_runner: GPUModelRunner) -> Generator[None]:
    """Verify fixed draft counts: adaptive costs are calibrated during
    capture, after the warmups."""
    has_av = hasattr(model_runner, "adaptive_verification")
    adaptive_verification = getattr(model_runner, "adaptive_verification", None)
    if has_av:
        model_runner.adaptive_verification = None
    rejection_sampler = getattr(model_runner, "rejection_sampler", None)
    adaptive_sampling = (
        rejection_sampler is not None and rejection_sampler.enable_adaptive_verification
    )
    if adaptive_sampling:
        assert rejection_sampler is not None
        rejection_sampler.enable_adaptive_verification = False
    try:
        yield
    finally:
        if has_av:
            model_runner.adaptive_verification = adaptive_verification
        if adaptive_sampling:
            assert rejection_sampler is not None
            rejection_sampler.enable_adaptive_verification = True


def _pack_prefill_lens(num_tokens: int, num_prompts: int, max_len: int) -> list[int]:
    """Lengths of `num_prompts` prompts of at least one token each, the rest of
    `num_tokens` filling the first ones up to `max_len` each."""
    num_extra = num_tokens - num_prompts
    return [
        1 + min(max_len - 1, max(num_extra - i * (max_len - 1), 0))
        for i in range(num_prompts)
    ]


def run_mixed_prefill_decode_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    num_tokens: int,
    *,
    mixed_step_context: AbstractContextManager[object] | None = None,
    req_id_prefix: str = "_v2_mixed_warmup",
    prompt_logprobs: int | None = None,
    prefill_only_fallback: bool = False,
    spread_prefills: bool = False,
) -> bool:
    """Run a V2 mixed prefill+decode step through normal scheduler inputs,
    requesting prompt_logprobs on the prefill requests.

    Prefill tokens beyond what one request can hold (max_model_len - 1) are
    split across further prefill requests, up to max_num_reqs. If
    spread_prefills, as many prefill requests as the scheduler would admit
    hold a token each and the rest of the tokens fill the first ones; the step
    is skipped unless that is more requests than num_tokens splits into. If
    prefill_only_fallback, the prefills run alone when request slots rather
    than tokens limit them, including on a runner limited to one request.
    """
    with_decode = model_runner.max_num_reqs >= 2
    if model_runner.is_pooling_model or not (with_decode or prefill_only_fallback):
        return False

    max_num_tokens = _max_num_tokens(model_runner)
    max_model_len = int(getattr(model_runner, "max_model_len", None) or max_num_tokens)
    max_prefill_len = max(1, max_model_len - 1)
    # The decode request verifies a full set of drafts, as in serving: some
    # backends allocate their largest decode workspace only to verify.
    num_spec_steps = _num_scheduled_spec_tokens(model_runner)
    decode_query_len = (
        int(getattr(model_runner, "decode_query_len", 1 + num_spec_steps))
        if num_spec_steps
        else 1
    )
    num_draft_slots = _num_draft_slots(model_runner)
    if spread_prefills:
        num_requested = _cap_num_warmup_reqs(model_runner, model_runner.max_num_reqs, 1)
        if num_requested <= cdiv(num_tokens, max_prefill_len):
            return False
    else:
        num_requested = cdiv(num_tokens - decode_query_len, max_prefill_len)
    if with_decode and prefill_only_fallback:
        # The decode request takes a slot a further prefill could fill.
        with_decode = num_requested < model_runner.max_num_reqs
    num_decode_reqs = int(with_decode)
    decode_scheduled_tokens = num_decode_reqs * decode_query_len
    max_prefill_reqs = model_runner.max_num_reqs - num_decode_reqs
    if spread_prefills:
        # As the scheduler admits them: a token and its draft slots each.
        num_prefill_reqs = min(
            (max_num_tokens - num_decode_reqs * (decode_query_len + num_draft_slots))
            // (1 + num_draft_slots),
            max_prefill_reqs,
        )
    else:
        num_prefill_reqs = min(
            cdiv(num_tokens - decode_scheduled_tokens, max_prefill_len),
            max_prefill_reqs,
        )
    num_warmup_reqs = num_decode_reqs + num_prefill_reqs
    num_tokens = min(
        num_tokens, decode_scheduled_tokens + num_prefill_reqs * max_prefill_len
    )
    # This synthetic batch bypasses the scheduler's correction-slot reservation.
    if _speculative_config(model_runner) is not None:
        # Keep room for the draft slots of every request.
        num_tokens = min(
            num_tokens,
            max_num_tokens - num_warmup_reqs * num_draft_slots,
        )
    if num_tokens < 3:
        return False

    decode_req_id = f"{req_id_prefix}_decode_"
    decode_req_ids = [decode_req_id] if with_decode else []
    decode_prompt_len = 2
    total_prefill_len = num_tokens - decode_scheduled_tokens
    if not spread_prefills:
        # The draft slots may have trimmed the tokens to fewer prompts.
        num_prefill_reqs = cdiv(total_prefill_len, max_prefill_len)
    # Full-length prompts first, then the remainder.
    prefill_lens = _pack_prefill_lens(
        total_prefill_len, num_prefill_reqs, max_prefill_len
    )
    decode_token_ids = _warmup_token_ids(model_runner, decode_prompt_len)

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    block_count = _warmup_block_counter(model_runner)
    decode_prefill_block_counts = [
        block_count(decode_prompt_len, s) * num_decode_reqs for s in kv_cache_groups
    ]
    decode_block_counts = [
        block_count(decode_prompt_len + decode_scheduled_tokens, s) * num_decode_reqs
        for s in kv_cache_groups
    ]
    decode_block_deltas = [
        decode - prefill
        for decode, prefill in zip(decode_block_counts, decode_prefill_block_counts)
    ]
    prefill_block_counts = [
        [block_count(prefill_len, s) for s in kv_cache_groups]
        for prefill_len in prefill_lens
    ]
    blocks = _WarmupBlockIds(model_runner)

    def _required_block_counts() -> list[int]:
        return [
            sum(counts) for counts in zip(decode_block_counts, *prefill_block_counts)
        ]

    # Drop extra prefill requests the KV cache cannot hold.
    while (
        blocks.num_reqs_fitting(_required_block_counts()) < 1 and len(prefill_lens) > 1
    ):
        prefill_lens.pop()
        prefill_block_counts.pop()
    num_tokens = decode_scheduled_tokens + sum(prefill_lens)
    prefill_req_ids = (
        [f"{req_id_prefix}_prefill_"]
        if len(prefill_lens) == 1
        else [f"{req_id_prefix}_prefill_{i}_" for i in range(len(prefill_lens))]
    )
    required_block_counts = _required_block_counts()
    # RANK-LOCAL gate: kv_cache_config is this rank's own config (its
    # projected cache groups, its block budget). Deciding alone here would
    # strand every other rank in the pipeline, so agree first.
    has_blocks = blocks.num_reqs_fitting(required_block_counts) >= 1
    if not has_blocks:
        logger.warning(
            "Skipping V2 mixed prefill+decode warmup because the KV cache "
            "cannot hold its %d required warmup blocks.",
            sum(required_block_counts),
        )
    if not pp_ranks_all_agree(
        model_runner, has_blocks, "V2 mixed prefill+decode warmup"
    ):
        return False
    blocks.ensure(1, required_block_counts)

    sampling_params = SamplingParams(
        max_tokens=2,
        temperature=0.0,
        watermarking=False,
    )

    decode_prefill_output = SchedulerOutput.make_empty()
    decode_prefill_output.num_spec_tokens_to_schedule = num_spec_steps
    decode_prefill_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=decode_req_id,
            prompt_token_ids=decode_token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            block_ids=blocks.alloc(decode_prefill_block_counts),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=decode_token_ids,
        ),
    ]
    decode_prefill_output.num_scheduled_tokens = {
        decode_req_id: decode_prompt_len,
    }
    decode_prefill_output.total_num_scheduled_tokens = decode_prompt_len

    decode_new_blocks = blocks.alloc(decode_block_deltas)
    cached_decode_req = CachedRequestData.make_empty()
    cached_decode_req.req_ids = [decode_req_id]
    cached_decode_req.num_computed_tokens = [decode_prompt_len]
    cached_decode_req.num_output_tokens = [1]
    cached_decode_req.new_block_ids = [
        decode_new_blocks if any(decode_block_deltas) else None
    ]

    mixed_output = SchedulerOutput.make_empty()
    mixed_output.num_spec_tokens_to_schedule = num_spec_steps
    if with_decode:
        mixed_output.scheduled_cached_reqs = cached_decode_req
    prefill_sampling_params = SamplingParams(
        max_tokens=2,
        temperature=0.0,
        watermarking=False,
        prompt_logprobs=prompt_logprobs,
    )
    mixed_output.scheduled_new_reqs = []
    mixed_output.num_scheduled_tokens = dict.fromkeys(
        decode_req_ids, decode_scheduled_tokens
    )
    if num_spec_steps:
        mixed_output.scheduled_spec_decode_tokens = {
            req_id: [0] * num_spec_steps for req_id in decode_req_ids
        }
    for req_id, prefill_len, block_counts in zip(
        prefill_req_ids, prefill_lens, prefill_block_counts
    ):
        prefill_token_ids = _warmup_token_ids(model_runner, prefill_len)
        mixed_output.scheduled_new_reqs.append(
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=prefill_token_ids,
                mm_features=[],
                sampling_params=prefill_sampling_params,
                pooling_params=None,
                block_ids=blocks.alloc(block_counts),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=prefill_token_ids,
            )
        )
        mixed_output.num_scheduled_tokens[req_id] = prefill_len
    mixed_output.total_num_scheduled_tokens = num_tokens

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = {*decode_req_ids, *prefill_req_ids}

    context = mixed_step_context or nullcontext()
    pp_size = _pp_size(model_runner)
    fixed_drafts = (
        _fixed_draft_counts(model_runner) if num_spec_steps else nullcontext()
    )

    def _sequence() -> None:
        def _advance_deferred_state() -> None:
            if pp_size > 1:
                for _ in range(pp_size):
                    worker_execute_model(SchedulerOutput.make_empty())

        with fixed_drafts:
            if with_decode:
                worker_execute_model(decode_prefill_output)
                worker_sample_tokens(None)
                if pp_size <= 1:
                    torch.accelerator.synchronize()
                # The mixed step reuses the decode request. Match scheduler cadence:
                # its sampled state must traverse one pipeline depth first.
                _advance_deferred_state()
            with context:
                worker_execute_model(mixed_output)
                worker_sample_tokens(None)
                if pp_size <= 1:
                    torch.accelerator.synchronize()

            # Async PP defers sampled-token postprocessing by one pipeline depth.
            # Drain those slots before finishing the synthetic requests so the
            # deferred post_update path is JIT-warmed while request state is valid.
            _advance_deferred_state()

            worker_execute_model(cleanup_output)
            if pp_size <= 1:
                torch.accelerator.synchronize()

    model_runner.kv_connector.set_disabled(True)
    try:
        run_pp_coupled(model_runner, "V2 mixed prefill+decode warmup", _sequence)
    finally:
        model_runner.kv_connector.set_disabled(False)
    return True


def run_pure_prefill_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    num_tokens: int,
    *,
    req_id_prefix: str = "_v2_pure_prefill_warmup",
) -> bool:
    """Warm an intermediate single-request prefill chunk at an exact size."""
    if model_runner.is_pooling_model or num_tokens < 1:
        return False

    req_id = f"{req_id_prefix}_prefill_"
    # One unscheduled prompt token keeps this on the intermediate-prefill path,
    # matching a long request whose current chunk consumes the whole budget.
    prompt_token_ids = _warmup_token_ids(model_runner, num_tokens + 1)
    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    # Reserve what the scheduler would: a circular group holds its ring
    # blocks, not one block per block_size tokens.
    block_count = _warmup_block_counter(model_runner)
    block_counts = [block_count(num_tokens, group) for group in kv_cache_groups]
    required_blocks = sum(block_counts)
    has_blocks = model_runner.kv_cache_config.num_blocks > required_blocks
    if not has_blocks:
        logger.warning(
            "Skipping V2 pure prefill warmup because only %d KV blocks are "
            "available for %d required warmup blocks.",
            model_runner.kv_cache_config.num_blocks,
            required_blocks,
        )
    if not pp_ranks_all_agree(model_runner, has_blocks, "V2 pure prefill warmup"):
        return False

    next_block_id = 1
    block_ids = []
    for count in block_counts:
        block_ids.append(list(range(next_block_id, next_block_id + count)))
        next_block_id += count

    prefill_output = SchedulerOutput.make_empty()
    prefill_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=prompt_token_ids,
            mm_features=[],
            sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
            pooling_params=None,
            block_ids=tuple(block_ids),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=prompt_token_ids,
        )
    ]
    prefill_output.num_scheduled_tokens = {req_id: num_tokens}
    prefill_output.total_num_scheduled_tokens = num_tokens

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = {req_id}
    pp_size = _pp_size(model_runner)

    def _sequence() -> None:
        worker_execute_model(prefill_output)
        worker_sample_tokens(None)
        if pp_size > 1:
            for _ in range(pp_size):
                worker_execute_model(SchedulerOutput.make_empty())
        worker_execute_model(cleanup_output)

    model_runner.kv_connector.set_disabled(True)
    try:
        run_pp_coupled(model_runner, "V2 pure prefill warmup", _sequence)
    finally:
        model_runner.kv_connector.set_disabled(False)
    return True


def run_spec_verify_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    *,
    req_id_prefix: str = "_v2_spec_warmup",
) -> bool:
    """Run one prefill + both speculative verify shapes through the worker."""
    num_spec = model_runner.num_speculative_steps
    if num_spec <= 0 or model_runner.is_pooling_model:
        return False

    req_id = f"{req_id_prefix}_req_"
    prompt_len = 2
    prompt_token_ids = list(range(prompt_len))
    # Prefill + anchor + two rounds of drafts, with slack.
    max_len = prompt_len + 2 * (num_spec + 1)

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    # Circular groups claim their whole ring at the first allocation.
    ring_blocks = [
        (
            getattr(g.manager_config.params, "num_ring_blocks", 1)
            if issubclass(g.manager_config.manager_cls, CircularBufferManager)
            else None
        )
        if hasattr(g, "manager_config")
        else None
        for g in kv_cache_groups
    ]
    group_block_sizes = [
        g.block_size if hasattr(g, "block_size") else g.kv_cache_spec.block_size
        for g in kv_cache_groups
    ]
    prefill_block_counts = [
        ring or cdiv(prompt_len, bs) for ring, bs in zip(ring_blocks, group_block_sizes)
    ]
    full_block_counts = [
        ring or cdiv(max_len, bs) for ring, bs in zip(ring_blocks, group_block_sizes)
    ]
    block_deltas = [
        full - prefill for full, prefill in zip(full_block_counts, prefill_block_counts)
    ]
    has_blocks = model_runner.kv_cache_config.num_blocks > sum(full_block_counts)
    if not has_blocks:
        logger.warning(
            "Skipping V2 spec verify warmup: only %d KV blocks available for "
            "%d required warmup blocks.",
            model_runner.kv_cache_config.num_blocks,
            sum(full_block_counts),
        )
    if not pp_ranks_all_agree(model_runner, has_blocks, "V2 spec verify warmup"):
        return False

    next_block_id = 1

    def _alloc_blocks(num_blocks: int) -> list[int]:
        nonlocal next_block_id
        block_ids = list(range(next_block_id, next_block_id + num_blocks))
        next_block_id += num_blocks
        return block_ids

    # Use a nontrivial value: SamplingStates intentionally skips its Triton
    # temperature kernel when every request has temperature 0 or 1.
    sampling_params = SamplingParams(max_tokens=max_len, temperature=0.5)

    prefill_output = SchedulerOutput.make_empty()
    prefill_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=prompt_token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            block_ids=tuple(_alloc_blocks(n) for n in prefill_block_counts),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=prompt_token_ids,
        ),
    ]
    prefill_output.num_scheduled_tokens = {req_id: prompt_len}
    prefill_output.total_num_scheduled_tokens = prompt_len

    new_blocks = tuple(_alloc_blocks(n) for n in block_deltas)
    has_new_blocks = any(block_deltas)

    def _cached_step(
        num_computed: int, num_output: int, blocks_first: bool
    ) -> CachedRequestData:
        cached = CachedRequestData.make_empty()
        cached.req_ids = [req_id]
        cached.num_computed_tokens = [num_computed]
        cached.num_output_tokens = [num_output]
        cached.new_block_ids = [
            new_blocks if (has_new_blocks and blocks_first) else None
        ]
        return cached

    # First verify after prefill: anchor position + T drafts (1 + T tokens).
    first_verify = SchedulerOutput.make_empty()
    first_verify.scheduled_cached_reqs = _cached_step(prompt_len, 1, True)
    first_verify.num_scheduled_tokens = {req_id: 1 + num_spec}
    first_verify.total_num_scheduled_tokens = 1 + num_spec
    first_verify.scheduled_spec_decode_tokens = {req_id: [0] * num_spec}

    # Steady-state verify: anchor position + T drafts (1 + T tokens).
    steady_verify = SchedulerOutput.make_empty()
    steady_verify.scheduled_cached_reqs = _cached_step(prompt_len + 1, 2, False)
    steady_verify.num_scheduled_tokens = {req_id: 1 + num_spec}
    steady_verify.total_num_scheduled_tokens = 1 + num_spec
    steady_verify.scheduled_spec_decode_tokens = {req_id: [0] * num_spec}
    steady_verify.replayed_pp_anchor_req_ids = {req_id}

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = {req_id}

    pp_size = _pp_size(model_runner)

    def _sequence() -> None:
        def _advance_deferred_state() -> None:
            for _ in range(max(0, pp_size)):
                worker_execute_model(SchedulerOutput.make_empty())

        worker_execute_model(prefill_output)
        worker_sample_tokens(None)
        _advance_deferred_state()
        worker_execute_model(first_verify)
        worker_sample_tokens(None)
        _advance_deferred_state()
        worker_execute_model(steady_verify)
        worker_sample_tokens(None)
        _advance_deferred_state()
        worker_execute_model(cleanup_output)

    model_runner.kv_connector.set_disabled(True)
    try:
        run_pp_coupled(model_runner, "V2 spec verify warmup", _sequence)
    finally:
        model_runner.kv_connector.set_disabled(False)
    logger.info(
        "V2 spec verify warmup completed (first-verify %d tokens, steady %d tokens).",
        1 + num_spec,
        1 + num_spec,
    )
    return True


def warmup_long_prefill_kernels(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Warm kernels that only appear in long chunked-prefill batches."""
    if model_runner.is_pooling_model:
        return

    device = getattr(model_runner, "device", None)
    if isinstance(device, torch.device):
        # DeepSeek V4 indexer compresses context 4:1. Warming this directly
        # avoids first-request JIT even when a PP rank has no long prefill work.
        warmup_prefill_chunk_metadata_kernel(device, compress_ratio=4)
        warmup_indexer_prefill_gather_kernel(device)
        text_config = getattr(
            getattr(model_runner, "model_config", None), "hf_text_config", None
        )
        if text_config is not None and hasattr(text_config, "index_n_heads"):
            warmup_indexer_prefill_logits_kernel(
                device,
                num_heads=text_config.index_n_heads,
                head_dim=text_config.index_head_dim,
            )
        else:
            warmup_indexer_prefill_logits_kernel(device)
        candidate_topk = getattr(text_config, "candidate_topk_blocks", 0)
        if candidate_topk and text_config is not None:
            from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
                warmup_candidate_block_kernels,
            )

            warmup_candidate_block_kernels(
                device,
                topk_blocks=candidate_topk,
                block_size=text_config.candidate_block_size,
            )
        warmup_indexer_prefill_topk_kernel(device)
        warmup_indexer_streaming_topk_kernels(device)
        warmup_block_table_slot_mapping_kernel(model_runner, device)

    scheduler_config = model_runner.scheduler_config
    max_tokens = scheduler_config.max_num_batched_tokens
    # max_num_batched_tokens is a whole-batch budget and may exceed
    # max_model_len. The sequences below synthesize ONE request from it, and
    # a block-table row holds cdiv(max_model_len, block_size) blocks, so a
    # single request longer than max_model_len overflows its row. The mixed
    # step's prefill request carries num_tokens - 1 prompt tokens and the
    # pure-prefill request num_tokens + 1; cap each so the prompt fits.
    max_model_len = int(getattr(model_runner, "max_model_len", 0) or 0)
    if max_model_len > 0:
        max_tokens = min(max_tokens, max_model_len)
    mixed_token_sizes = {16, max_tokens}
    pure_prefill_token_sizes: set[int] = set()
    max_scheduled_tokens = getattr(scheduler_config, "max_num_scheduled_tokens", None)
    if max_scheduled_tokens is not None and max_scheduled_tokens != max_tokens:
        pure_prefill_token_sizes.add(max_scheduled_tokens)

    vllm_config = getattr(model_runner, "vllm_config", None)
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is not None:
        draft_slots = speculative_config.max_num_new_slots_for_drafting
        adaptive_budget = max_tokens - draft_slots
        if 0 < adaptive_budget < max_tokens:
            pure_prefill_token_sizes.add(adaptive_budget)
    pure_prefill_token_sizes.update(
        _missing_dflash_prepare_warmup_sizes(model_runner, max_tokens)
    )
    if max_model_len > 0:
        pure_prefill_token_sizes = {
            min(num_tokens, max_model_len - 1)
            for num_tokens in pure_prefill_token_sizes
        }

    warmed_mixed_sizes: list[int] = []
    for num_tokens in sorted(mixed_token_sizes):
        if num_tokens < 3:
            continue
        if run_mixed_prefill_decode_warmup(
            model_runner,
            worker_execute_model,
            worker_sample_tokens,
            num_tokens,
            req_id_prefix=f"_v2_long_prefill_warmup_{num_tokens}",
        ):
            warmed_mixed_sizes.append(num_tokens)

    warmed_pure_prefill_sizes: list[int] = []
    for num_tokens in sorted(pure_prefill_token_sizes):
        if run_pure_prefill_warmup(
            model_runner,
            worker_execute_model,
            worker_sample_tokens,
            num_tokens,
            req_id_prefix=f"_v2_long_prefill_boundary_warmup_{num_tokens}",
        ):
            warmed_pure_prefill_sizes.append(num_tokens)

    if warmed_mixed_sizes or warmed_pure_prefill_sizes:
        logger.info(
            "V2 long prefill kernel warmup completed with mixed scheduled "
            "tokens %s and pure-prefill scheduled tokens %s.",
            warmed_mixed_sizes,
            warmed_pure_prefill_sizes,
        )


def warmup_block_table_slot_mapping_kernel(
    model_runner: GPUModelRunner,
    device: torch.device,
) -> bool:
    input_batch = getattr(model_runner, "input_batch", None)
    block_tables = getattr(
        getattr(input_batch, "block_table", None), "block_tables", None
    )
    if not block_tables:
        return False

    max_tokens = int(model_runner.scheduler_config.max_num_batched_tokens)
    if max_tokens <= 0:
        return False

    assert input_batch is not None
    multi_group_block_table = input_batch.block_table

    # max_num_batched_tokens is a whole-BATCH token budget (possibly summed
    # across many concurrent requests) and is independent of max_model_len;
    # it can legitimately exceed max_model_len. The block-table row we are
    # about to synthesize below, however, represents a SINGLE request, whose
    # real on-GPU capacity (block_table.max_num_blocks_per_req, in
    # kernel-block units) was sized from max_model_len when the KV-cache
    # manager was built. In production configs max_model_len is large enough
    # that this never matters, but on deliberately small max_model_len
    # configs (testbed shrinks, unit tests) max_num_batched_tokens can be
    # larger than a single row's capacity, and writing
    # cdiv(max_num_batched_tokens, block_size) blocks into that row overflows
    # its backing buffer. Clamp the synthetic row to what each group's table
    # can actually hold; the goal here is only to JIT-warm the kernel, not to
    # exercise the full max_num_batched_tokens budget in one row.
    block_counts = []
    for block_table in block_tables:
        wanted = cdiv(max_tokens, block_table.block_size)
        # append_row() expands each pre-remap block id into
        # blocks_per_kv_block kernel-block ids for hybrid tables, so the
        # capacity ceiling on the PRE-remap count we pass to add_row() is
        # max_num_blocks_per_req // blocks_per_kv_block, not
        # max_num_blocks_per_req directly.
        capacity = max(
            1,
            block_table.max_num_blocks_per_req
            // max(1, block_table.blocks_per_kv_block),
        )
        block_counts.append(min(wanted, capacity))

    effective_tokens = min(
        max_tokens,
        min(
            count * block_table.block_size
            for count, block_table in zip(block_counts, block_tables)
        ),
    )
    if effective_tokens <= 0:
        return False

    query_start_loc = torch.tensor(
        [0, effective_tokens], dtype=torch.int32, device=device
    )
    positions = torch.arange(effective_tokens, dtype=torch.int64, device=device)

    try:
        block_ids = tuple(list(range(1, count + 1)) for count in block_counts)
        multi_group_block_table.add_row(block_ids, 0)
        multi_group_block_table.commit_block_table(1)
        multi_group_block_table.compute_slot_mapping(1, query_start_loc, positions)
        torch.accelerator.synchronize()
    finally:
        multi_group_block_table.clear_row(0)
        multi_group_block_table.commit_block_table(1)

    if effective_tokens < max_tokens:
        logger.info(
            "Block-table slot-mapping warmup completed with %d scheduled "
            "tokens (clamped from max_num_batched_tokens=%d to fit each "
            "group's block-table capacity).",
            effective_tokens,
            max_tokens,
        )
    else:
        logger.info(
            "Block-table slot-mapping warmup completed with %d scheduled tokens.",
            effective_tokens,
        )
    return True


def warmup_post_update_num_computed_tokens_kernel(
    model_runner: GPUModelRunner,
    device: torch.device,
) -> bool:
    """Force the first-ever compile of _post_update_num_computed_tokens_kernel
    during warmup, not mid-serving-step.

    Under pipeline_parallel_size > 1, postprocess_num_computed_tokens runs on
    every rank once per step (it's per-rank scheduling bookkeeping, not
    last-rank-only like sampling). If this kernel's first compile happens
    live -- interleaved with another rank's in-flight cross-process
    irecv_tensor_dict handoff for the SAME step -- it can wedge inside the
    CUDA driver's module-load call (triton/compiler/compiler.py:_init_handles
    -> driver.active.utils.load_binary) rather than the compile itself;
    compiling before entering the PP hot loop avoids that timing window
    entirely. Mirrors warmup_block_table_slot_mapping_kernel's synthetic-input
    pattern.
    """
    from vllm.v1.worker.gpu.input_batch import post_update_num_computed_tokens

    req_states = getattr(model_runner, "req_states", None)
    num_computed_tokens = getattr(req_states, "num_computed_tokens", None)
    num_computed_tokens_gpu = getattr(num_computed_tokens, "gpu", None)
    if num_computed_tokens_gpu is None:
        return False

    idx_mapping = torch.zeros(1, dtype=torch.int64, device=device)
    query_start_loc = torch.tensor([0, 0], dtype=torch.int32, device=device)

    post_update_num_computed_tokens(
        idx_mapping,
        num_computed_tokens_gpu,
        query_start_loc,
    )
    torch.accelerator.synchronize()

    logger.info("post_update_num_computed_tokens kernel warmup completed.")
    return True


def warmup_post_update_kernel(
    model_runner: GPUModelRunner,
    device: torch.device,
) -> bool:
    """Force the first-ever compile of _post_update_kernel during warmup.

    Same rationale as warmup_post_update_num_computed_tokens_kernel above:
    postprocess_sampled -> post_update runs on every PP rank once per step
    (accept/reject + all_token_ids bookkeeping), and a first compile
    interleaved with another rank's in-flight cross-process tensor-dict recv
    can wedge inside the CUDA driver's module-load call. Reuses the model
    runner's own real req_states buffers (matching production dtypes/shapes)
    so the compiled kernel is actually reused by the real call, not just a
    differently-specialized one.
    """
    from vllm.v1.worker.gpu.input_batch import post_update

    req_states = getattr(model_runner, "req_states", None)
    if req_states is None:
        return False
    num_computed_tokens_gpu = getattr(
        getattr(req_states, "num_computed_tokens", None), "gpu", None
    )
    all_token_ids_gpu = getattr(getattr(req_states, "all_token_ids", None), "gpu", None)
    total_len_gpu = getattr(getattr(req_states, "total_len", None), "gpu", None)
    last_sampled_tokens = getattr(req_states, "last_sampled_tokens", None)
    if any(
        t is None
        for t in (
            num_computed_tokens_gpu,
            all_token_ids_gpu,
            total_len_gpu,
            last_sampled_tokens,
        )
    ):
        return False

    num_speculative_steps = int(getattr(model_runner, "num_speculative_steps", 0) or 0)
    idx_mapping = torch.zeros(1, dtype=torch.int64, device=device)
    num_sampled = torch.zeros(1, dtype=torch.int32, device=device)
    num_rejected = torch.zeros(1, dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 0], dtype=torch.int32, device=device)

    sampler = getattr(model_runner, "sampler", None)
    penalties = getattr(sampler, "penalties_state", None)
    output_counts = getattr(penalties, "output_bin_counts", None)
    count_buffers = [None] if output_counts is None else [None, output_counts]
    # The initial prefill emits one token even when speculative decode emits
    # multiple tokens. Stride 1 has a different Triton specialization. Cover
    # the last rank's penalty buffer and absent query pointers as well.
    for width in sorted({1, num_speculative_steps + 1}):
        sampled_tokens = torch.zeros(1, width, dtype=torch.int64, device=device)
        for warm_query_start_loc in (query_start_loc, None):
            for counts in count_buffers:
                post_update(
                    idx_mapping,
                    num_computed_tokens_gpu,
                    last_sampled_tokens,
                    counts,
                    sampled_tokens,
                    num_sampled,
                    num_rejected,
                    warm_query_start_loc,
                    all_token_ids_gpu,
                    total_len_gpu,
                )
    torch.accelerator.synchronize()

    logger.info(
        "post_update kernel warmup completed (prefill and decode specializations)."
    )
    return True


def run_context_prefill_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    num_context_tokens: int,
) -> bool:
    """Run a prefill step over about `num_context_tokens` of cached context.

    MLA up-projects a prefix cache hit's context chunk by chunk, a transient
    that no step starting from an empty prefix reaches. The queries are kept
    short: the full-budget step already measured theirs.
    """
    query_len = model_runner.decode_query_len + 1
    # Leave room for a sampled token after the prompt; and no request needs
    # more context than the step does.
    context_len = min(model_runner.max_model_len - query_len - 1, num_context_tokens)
    if model_runner.is_pooling_model or context_len <= 0:
        return False

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    block_count = _warmup_block_counter(model_runner)
    block_counts = [block_count(context_len + query_len, g) for g in kv_cache_groups]
    blocks = _WarmupBlockIds(model_runner)
    num_reqs = min(
        cdiv(num_context_tokens, context_len),
        _cap_num_warmup_reqs(model_runner, model_runner.max_num_reqs, query_len),
        blocks.num_reqs_fitting(block_counts),
    )
    if num_reqs < 1:
        return False
    blocks.ensure(num_reqs, block_counts)

    req_ids = [f"_context_warmup_{i}_" for i in range(num_reqs)]
    token_ids = _warmup_token_ids(model_runner, context_len + query_len)
    sampling_params = SamplingParams(max_tokens=1, temperature=0.0)
    prefill_output = SchedulerOutput.make_empty()
    prefill_output.num_spec_tokens_to_schedule = _num_scheduled_spec_tokens(
        model_runner
    )
    prefill_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            block_ids=blocks.alloc(block_counts),
            num_computed_tokens=context_len,
            lora_request=None,
            prefill_token_ids=token_ids,
        )
        for req_id in req_ids
    ]
    prefill_output.num_scheduled_tokens = dict.fromkeys(req_ids, query_len)
    prefill_output.total_num_scheduled_tokens = num_reqs * query_len

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = set(req_ids)

    model_runner.kv_connector.set_disabled(True)
    try:
        _run_step(worker_execute_model, worker_sample_tokens, prefill_output)
        _run_step(worker_execute_model, None, cleanup_output)
    finally:
        model_runner.kv_connector.set_disabled(False)
    return True


@contextmanager
def _measure_sizing_step(model_runner: GPUModelRunner) -> Generator[None]:
    """Record how far a sizing step grows torch's reservation from an emptied
    cache, as serving starts once the cache is sized. Unlike the allocated
    peak, this includes fragmentation, e.g. a large per-layer workspace that
    no longer fits the segments freed around it. Allocations the step keeps
    are not counted."""
    kv_cache = model_runner.extensible_kv_cache
    if kv_cache is None:
        yield
        return
    device = model_runner.device
    kv_cache.record_transient_peak()
    gc.collect()
    torch.accelerator.empty_cache()
    torch.accelerator.reset_peak_memory_stats(device)
    stats = torch.accelerator.memory_stats(device)
    reserved_before = stats.get("reserved_bytes.all.current", 0)
    allocated_before = stats.get("allocated_bytes.all.current", 0)
    yield
    stats = kv_cache.record_transient_peak()
    left_allocated = max(
        stats.get("allocated_bytes.all.current", 0) - allocated_before, 0
    )
    kv_cache.torch_reserve_growth_bytes = max(
        kv_cache.torch_reserve_growth_bytes,
        stats.get("reserved_bytes.all.peak", 0) - reserved_before - left_allocated,
    )


@torch.inference_mode()
def run_kv_cache_sizing_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Run the steps an extensible KV cache measures its transient reserve on.
    These size rather than compile, so they run without JIT warmup.
    """
    if model_runner.is_encoder_decoder:
        return
    # Profiling skipped attention; measure it on the largest possible step,
    # split across requests when max_model_len < max_num_batched_tokens.
    max_logprobs = model_runner.model_config.max_logprobs
    prompt_logprobs = max_logprobs if max_logprobs != 0 else None
    max_num_tokens = model_runner.scheduler_config.max_num_batched_tokens
    max_prompt_len = min(max_num_tokens, model_runner.max_model_len)
    # Prompt logprobs are computed for every token of a step that requests
    # them, so request them on a single-prompt step: on the full budget,
    # max_logprobs=-1 would reserve full-vocab logprobs for every token.
    # Without room for a second prefill request the steps would be the same.
    if (
        prompt_logprobs is not None
        and max_prompt_len < max_num_tokens
        and model_runner.max_num_reqs > 1
    ):
        run_mixed_prefill_decode_warmup(
            model_runner,
            worker_execute_model,
            worker_sample_tokens,
            max_prompt_len,
            prompt_logprobs=prompt_logprobs,
            prefill_only_fallback=True,
            mixed_step_context=_measure_sizing_step(model_runner),
        )
        prompt_logprobs = None
    run_mixed_prefill_decode_warmup(
        model_runner,
        worker_execute_model,
        worker_sample_tokens,
        max_num_tokens,
        prompt_logprobs=prompt_logprobs,
        prefill_only_fallback=True,
        mixed_step_context=_measure_sizing_step(model_runner),
    )
    # The step above holds the fewest prompts. Per-sequence or per-chunk
    # state (linear attention, SSMs) peaks with a prompt in every slot.
    run_mixed_prefill_decode_warmup(
        model_runner,
        worker_execute_model,
        worker_sample_tokens,
        max_num_tokens,
        prefill_only_fallback=True,
        spread_prefills=True,
        mixed_step_context=_measure_sizing_step(model_runner),
    )
    if model_runner.model_config.use_mla:
        from vllm.model_executor.layers.attention.mla_attention import (
            MLACommonMetadataBuilder,
        )

        # Fill one chunked-context workspace, so the measured peak covers
        # up-projecting a prefix cache hit's context.
        workspace_size = (
            MLACommonMetadataBuilder.determine_chunked_prefill_workspace_size(
                model_runner.vllm_config
            )
        )
        with _measure_sizing_step(model_runner):
            run_context_prefill_warmup(
                model_runner, worker_execute_model, worker_sample_tokens, workspace_size
            )


@torch.inference_mode()
def warmup_kernels(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Run scheduler-realistic prefill and decode steps to JIT compile kernels.

    We must call the provided worker's execute_model for pipeline parallel
    coordination.
    """
    with _fixed_draft_counts(model_runner):
        _warmup_kernels(model_runner, worker_execute_model, worker_sample_tokens)
        # All PP ranks must run the same forwards to match sends and receives.
        if getattr(model_runner, "speculative_config", None) is not None:
            # Greedy batches skip logits processing, so rejection kernels
            # also see model-dtype logits instead of FP32.
            _warmup_kernels(
                model_runner, worker_execute_model, worker_sample_tokens, greedy=True
            )
    adaptive_verification = model_runner.adaptive_verification
    if adaptive_verification is not None:
        adaptive_verification.warmup_budget_kernel()
    acceptance_estimator = getattr(
        getattr(model_runner, "speculator", None), "acceptance_estimator", None
    )
    if acceptance_estimator is not None:
        acceptance_estimator.warmup()


def _warmup_kernels(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    greedy: bool = False,
) -> None:
    if model_runner.vllm_config.is_mm_encoder_only:
        return

    pp_size = _pp_size(model_runner)
    if _is_deepseek_v4_model_runner(model_runner) and pp_size > 1:
        logger.info(
            "Skipping generic V2 warmup_kernels for DeepSeek V4 with pipeline "
            "parallel size %d; direct DeepSeek V4 warmups cover the prefill "
            "specializations without startup PP tensor transport.",
            pp_size,
        )
        warmup_long_prefill_kernels(
            model_runner, worker_execute_model, worker_sample_tokens
        )
        # With a speculator, the verify shapes (anchor+drafts and drafts-only)
        # and the draft-propose stack otherwise JIT-compile on the first live
        # request (observed: 19 distinct kernels, ~20s of first-request TTFT).
        run_spec_verify_warmup(model_runner, worker_execute_model, worker_sample_tokens)
        warmup_topk_topp_sampler(model_runner)
        torch.accelerator.synchronize()
        return

    num_spec_steps = _num_scheduled_spec_tokens(model_runner)
    decode_query_len = model_runner.decode_query_len
    # Use decode_query_len + 1 tokens so the prefill batch's per-request query
    # length exceeds decode_query_len, preventing it from being misclassified as
    # a uniform decode batch.
    prompt_len = decode_query_len + 1
    if _is_deepseek_v4_model_runner(model_runner) and num_spec_steps > 0:
        # DFlash input preparation specializes on
        # next_power_of_2(scheduled_tokens + num_query_per_req), capped at
        # 256. Exercise the long-prefill (BLOCK_SIZE=256) compile key during
        # startup instead of compiling it in the first real prefill.
        prompt_len = min(256, model_runner.scheduler_config.max_num_batched_tokens)
    prompt_token_ids = list(range(prompt_len))
    # Upper bound on the decode steps built in `decode_steps` below.
    num_decode_steps = 1
    if not model_runner.is_pooling_model:
        num_decode_steps = 5 if num_spec_steps > 0 else 3
    # Size the block allocation for the worst case: every request advancing
    # decode_query_len tokens on every decode step.
    decode_len = prompt_len + num_decode_steps * decode_query_len

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups

    # Encoder-decoder models: give each warmup request a dummy encoder input so
    # cross-attention warms up over a realistic, non-empty key sequence.
    # The dummy mm_feature is registered in the encoder cache and only its encoder
    # length is read (not the inputs themselves); the encoder itself is not scheduled.
    max_encoder_len = getattr(model_runner.model_state, "max_encoder_len", 0)
    warmup_mm_features: list[MultiModalFeatureSpec] = []
    if model_runner.is_encoder_decoder and max_encoder_len:
        warmup_mm_features = [
            MultiModalFeatureSpec(
                data=None,
                modality="",
                identifier="_warmup_encoder",
                mm_position=PlaceholderRange(offset=0, length=max_encoder_len),
            )
        ]

    # Compute per-request block counts for each KV cache group.
    block_count = _warmup_block_counter(model_runner)
    prefill_block_counts = [block_count(prompt_len, s) for s in kv_cache_groups]
    decode_block_counts = [block_count(decode_len, s) for s in kv_cache_groups]
    blocks = _WarmupBlockIds(model_runner)

    num_reqs = _cap_num_warmup_reqs(
        model_runner,
        model_runner.scheduler_config.max_num_seqs,
        max(prompt_len, decode_query_len),
    )
    block_tables = getattr(model_runner, "block_tables", None)
    null_blocks = block_tables is not None and (
        block_tables.redirect_writes_to_null_block
    )
    if any(decode_block_counts) and not null_blocks:
        # Encoder-only models allocate no KV blocks, so this cap doesn't apply.
        num_reqs = min(num_reqs, max(1, blocks.num_reqs_fitting(decode_block_counts)))
        blocks.ensure(num_reqs, decode_block_counts)

    req_ids = [f"_warmup_{i}_" for i in range(num_reqs)]

    # SamplingParams exercising all sampling features.
    if model_runner.is_pooling_model:
        sampling_params = None
        pooling_task = model_runner.model_config.get_pooling_task(
            model_runner.get_supported_tasks()
        )
        pooling_params = PoolingParams(task=pooling_task)
        pooling_params.verify(model_runner.model_config)
    else:
        sampling_params = (
            SamplingParams(temperature=0)
            if greedy
            else SamplingParams.for_sampler_warmup()
        )
        if pp_size > 1 and num_spec_steps > 0:
            # The PP-deferred verifier does not support output logprobs.
            sampling_params.logprobs = None
        pooling_params = None

    # The KV-block zeroing kernel is driven by the scheduler's
    # new_block_ids_to_zero, so none of the steps below reach it.
    if model_runner.kv_block_zeroer is not None:
        model_runner.kv_block_zeroer.warmup(model_runner.kv_cache_config.num_blocks)

    # Step 1: Prefill all requests with 1 + decode_query_len prompt tokens each.
    new_reqs = [
        NewRequestData.from_request(
            Request(
                req_ids[i],
                prompt_token_ids,
                sampling_params,
                pooling_params,
                mm_features=warmup_mm_features,
            ),
            block_ids=blocks.alloc(prefill_block_counts),
            prefill_token_ids=prompt_token_ids,
        )
        for i in range(num_reqs)
    ]

    prefill_output = SchedulerOutput.make_empty()
    prefill_output.num_spec_tokens_to_schedule = num_spec_steps
    prefill_output.scheduled_new_reqs = new_reqs
    prefill_output.num_scheduled_tokens = {rid: prompt_len for rid in req_ids}
    prefill_output.total_num_scheduled_tokens = prompt_len * num_reqs

    # Disable KV connector for warmup run.
    model_runner.kv_connector.set_disabled(True)
    worker_execute_model(prefill_output)

    if not model_runner.is_pooling_model:
        # Warm up sampler and perform a decode step for non-pooling models.

        grammar_output = None
        if model_runner.is_last_pp_rank:
            # Build a GrammarOutput to exercise the structured output bitmask
            # kernel during the prefill step.
            vocab_size = model_runner.model_config.get_vocab_size()
            bitmask_width = (vocab_size + 31) // 32
            grammar_bitmask = np.full(
                (len(req_ids) * model_runner.decode_query_len, bitmask_width),
                fill_value=-1,
                dtype=np.int32,
            )
            grammar_output = GrammarOutput(
                structured_output_request_ids=req_ids, grammar_bitmask=grammar_bitmask
            )

        worker_sample_tokens(grammar_output)

        # Per-request state carried across the decode steps.
        req_computed = [prompt_len] * num_reqs
        req_blocks = [list(prefill_block_counts) for _ in range(num_reqs)]

        def _run_decode_step(indices: list[int], spec_flags: list[bool]) -> None:
            """Decode `indices`, spec-decoding the ones flagged in `spec_flags`."""
            cached_req_data = CachedRequestData.make_empty()
            cached_req_data.req_ids = [req_ids[i] for i in indices]
            cached_req_data.num_computed_tokens = [req_computed[i] for i in indices]
            cached_req_data.num_output_tokens = [1] * len(indices)
            cached_req_data.new_block_ids = []

            step_num_scheduled_tokens: dict[str, int] = {}
            step_spec_tokens: dict[str, list[int]] = {}
            for i, use_spec in zip(indices, spec_flags):
                num_tokens = decode_query_len if use_spec else 1
                after = req_computed[i] + num_tokens
                deltas = [
                    block_count(after, spec) - held
                    for spec, held in zip(kv_cache_groups, req_blocks[i])
                ]
                cached_req_data.new_block_ids.append(
                    blocks.alloc(deltas) if any(deltas) else None
                )
                req_blocks[i] = [
                    held + delta for held, delta in zip(req_blocks[i], deltas)
                ]
                step_num_scheduled_tokens[req_ids[i]] = num_tokens
                if use_spec:
                    step_spec_tokens[req_ids[i]] = [0] * num_spec_steps

            decode_output = SchedulerOutput.make_empty()
            decode_output.num_spec_tokens_to_schedule = num_spec_steps
            decode_output.scheduled_cached_reqs = cached_req_data
            decode_output.num_scheduled_tokens = step_num_scheduled_tokens
            decode_output.scheduled_spec_decode_tokens = step_spec_tokens
            decode_output.total_num_scheduled_tokens = sum(
                step_num_scheduled_tokens.values()
            )

            worker_execute_model(decode_output)
            worker_sample_tokens(None)

            for i, use_spec in zip(indices, spec_flags):
                req_computed[i] += decode_query_len if use_spec else 1

        all_indices = list(range(num_reqs))
        use_spec_decode = num_spec_steps > 0

        # Decode steps to warm, as (request indices, per-request spec flag).
        # Under spec decoding the scheduler drops requests the drafter proposed
        # nothing for, so warm each batch shape with and without draft tokens.
        decode_steps: list[tuple[list[int], list[bool]]] = [
            (all_indices, [use_spec_decode] * num_reqs),
        ]
        if num_reqs >= 2:
            # Mixed spec / non-spec: GDN and KDA reclassify the non-spec decode
            # as a prefill and split the batch into spec/non-spec token indices.
            decode_steps.append(([0, 1], [use_spec_decode, False]))
            if use_spec_decode:
                # Exercise the model paths that split a batch by whether each
                # request received draft tokens.
                decode_steps.append(([0, 1], [False, False]))
        if num_reqs > 1:
            decode_steps.append(([0], [use_spec_decode]))
            if use_spec_decode:
                decode_steps.append(([0], [False]))
        elif use_spec_decode:
            decode_steps.append(([0], [False]))

        for step_indices, step_spec_flags in decode_steps:
            _run_decode_step(step_indices, step_spec_flags)

    # The deferred PP update is disabled during synthetic broadcasts. Compile
    # its serving payload strides before a live NCCL receive can be in flight.
    if not model_runner.is_last_pp_rank and model_runner.pp_handler is not None:
        model_runner.warmup_pp_decode_update()

    # Clean up - process finish_req_ids.
    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = set(req_ids)
    worker_execute_model(cleanup_output)
    if model_runner.speculator is not None:
        # Reset state for drafters that learn across requests.
        model_runner.speculator.reset_state()
    model_runner.kv_connector.set_disabled(False)
    warmup_long_prefill_kernels(
        model_runner, worker_execute_model, worker_sample_tokens
    )
    if _is_deepseek_v4_model_runner(model_runner):
        warmup_topk_topp_sampler(model_runner)
    if model_runner.kv_block_zeroer is not None:
        model_runner.kv_block_zeroer.zero_block_ids([0])
    torch.accelerator.synchronize()
