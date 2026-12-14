# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark draft model for DeepSeek-V4 (semi-autoregressive speculative decoding).

See: qwen3_dspark.py for base architecture. This one is specialized to the DSV4 DSpark,
which reuses the target model's architecture similarly to MTP.

To implement non-causal attention, we leverage the sparse attention implementation to
include the future query tokens in the top-k indices for each query token.
"""

import json
import os
from collections.abc import Iterable

import regex as re
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import get_pp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mhc import (
    HCHeadOp,
    MHCPostOp,
    refresh_mhc_backend_selection,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.qwen3_dspark import (
    DSparkConfidenceHead,
    DSparkMarkovHead,
)
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    extract_layer_index,
    maybe_prefix,
)
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_shard,
)
from vllm.models.deepseek_v4.attention import (
    fused_qnorm_rope_kv_int8_ds_mla_insert,
)
from vllm.models.deepseek_v4.common.eplb_util import collect_moe_layers
from vllm.models.deepseek_v4.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID
from vllm.models.deepseek_v4.common.spec_decode import (
    context_wkv_quant_config,
    duplicate_context_wkv_weights,
)
from vllm.sequence import IntermediateTensors

from .model import (
    DeepseekV4DecoderLayer,
    DeepseekV4ForCausalLM,
    DeepseekV4Model,
    DeepseekV4MoE,
    _use_mega_gate,
    _use_sequence_parallel,
    make_deepseek_v4_expert_params_mapping,
    prepare_mega_gate_routing_metadata,
)

logger = init_logger(__name__)

# MoE expert scale suffix differs by expert dtype (mirrors deepseek_v4 loaders):
# fp4 experts register ``.weight_scale``; block-fp8 experts ``.weight_scale_inv``.
_EXPERT_SCALE_RE = re.compile(r"\.experts\.\d+\.w[123]\.scale$")


def _remap_dspark_checkpoint_name(name: str) -> str | None:
    if name.startswith("context_wkv_proj."):
        return f"model.{name}"
    m = re.match(r"mtp\.(\d+)\.(.*)", name)
    if m is None:
        return None
    stage = int(m.group(1))
    rest = m.group(2)
    if rest == "emb.tok_emb.weight":
        return "model.embed_tokens.weight" if stage == 0 else None
    if rest == "head.weight":
        return None
    head_prefixes = (
        "norm.",
        "hc_head_fn",
        "hc_head_base",
        "hc_head_scale",
        "markov_head.",
        "confidence_head.",
    )
    if rest.startswith(("main_proj.", "main_norm.")) or rest.startswith(head_prefixes):
        return f"model.{rest}"
    return f"model.layers.{stage}.{rest}"


def _indexed_dspark_weight_manifest(
    model_path: str,
    *,
    require_routed_experts: bool,
) -> tuple[list[str], set[str]] | None:
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        return None

    with open(index_path) as f:
        index = json.load(f)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError(f"Invalid safetensors index: {index_path}")

    files: set[str] = set()
    required_names: set[str] = set()
    for name, shard in weight_map.items():
        if not isinstance(name, str) or not isinstance(shard, str):
            continue
        mapped = _remap_dspark_checkpoint_name(name)
        if mapped is None:
            continue
        files.add(shard)
        if require_routed_experts or ".experts." not in mapped:
            required_names.add(name)

    sorted_files = sorted(files)
    if not sorted_files:
        raise ValueError(
            f"No loadable DSpark weights in safetensors index: {index_path}"
        )

    missing = [
        shard
        for shard in sorted_files
        if not os.path.isfile(os.path.join(model_path, shard))
    ]
    if missing:
        raise FileNotFoundError(
            f"DSpark weight shards referenced by the index are missing: {missing}"
        )
    return sorted_files, required_names


@support_torch_compile
class DSparkDeepseekV4Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        refresh_mhc_backend_selection()
        assert vllm_config.speculative_config is not None
        config = vllm_config.speculative_config.draft_model_config.hf_config
        self.config = config
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.hc_eps = config.hc_eps
        self.rms_norm_eps = config.rms_norm_eps
        self.num_hidden_layers = config.num_hidden_layers
        self.target_layer_ids = tuple(config.dspark_target_layer_ids)
        self.use_mega_gate = _use_mega_gate(vllm_config)
        self.use_sequence_parallel = _use_sequence_parallel(vllm_config)

        self.num_dspark_layers = getattr(config, "n_mtp_layers", None) or 3

        # Shared with the target (aliased by the speculator's loading utility).
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )

        # --- PP placement -----------------------------------------------
        # dspark_target_layer_ids are, by the checkpoint's own construction,
        # the LAST len(target_layer_ids) layers of the (much larger) target
        # model (e.g. real checkpoint: [40,41,42] of 43 layers). Under any
        # contiguous, order-preserving PP layer split (vLLM's
        # get_pp_indices), the last chunk of layers always lands on
        # get_pp_group().is_last_rank -- so the target's aux hidden states
        # this draft consumes are ALWAYS produced on that same rank.
        #
        # This draft model's own 3 layers must therefore be constructed
        # ENTIRELY on that same last rank, NOT distributed via a fresh
        # make_layers(self.num_dspark_layers, ...) call: verified
        # empirically that get_pp_indices(3, rank, 10) scatters a 3-layer
        # stack across ranks 6-8 (not rank 9), which would silently require
        # an extra cross-rank hop the rest of this class does not implement.
        # Other ranks get PPMissingLayer stand-ins (mirrors the main model's
        # own is_first_rank/is_last_rank-gated embed_tokens/norm pattern in
        # nvidia/model.py) so they do not allocate GPU memory for a draft
        # they will never run.
        #
        # NOTE: this only makes module CONSTRUCTION PP-safe (no wasted
        # memory, no shape mismatch on non-owning ranks). forward()'s control
        # flow below, the speculator orchestration that calls it
        # (DFlashSpeculator, shared with other aux-hidden-state speculators),
        # and dspark/utils.py's embed/lm_head aliasing are NOT yet updated
        # for PP>1 -- see the caller-side PP question called out in the
        # accompanying report before removing the
        # "DSpark does not support pipeline parallelism" guard.
        self._owns_dspark_layers = get_pp_group().is_last_rank

        if self._owns_dspark_layers:
            self.main_proj = ReplicatedLinear(
                config.hidden_size * len(self.target_layer_ids),
                config.hidden_size,
                bias=False,
                return_bias=False,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "main_proj"),
            )
            self.main_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

            # CustomOp dispatchers (aiter/tilelang/Triton-sm86/torch-fallback),
            # NOT the bare mhc_post_tilelang/hc_head_fused_kernel_tilelang
            # functions: those are TileLang-only and have no sm_8x (Ampere)
            # fallback. Mirrors DeepseekV4Model's own self.mhc_post/
            # self.hc_head in nvidia/model.py.
            self.mhc_post = MHCPostOp()
            self.hc_head = HCHeadOp()

            self.topk_indices_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.index_topk,
                dtype=torch.int32,
            )

            current_vllm_config = get_current_vllm_config()
            self.layers = nn.ModuleList(
                [
                    DeepseekV4DecoderLayer(
                        current_vllm_config,
                        prefix=maybe_prefix(
                            prefix, f"layers.{self.num_hidden_layers + i}"
                        ),
                        topk_indices_buffer=self.topk_indices_buffer,
                    )
                    for i in range(self.num_dspark_layers)
                ]
            )
            self.context_wkv_proj = MergedColumnParallelLinear(
                config.hidden_size,
                [config.head_dim] * self.num_dspark_layers,
                bias=False,
                return_bias=False,
                quant_config=context_wkv_quant_config(
                    vllm_config.quant_config,
                    maybe_prefix(prefix, f"layers.{self.num_hidden_layers}.attn.wkv"),
                ),
                prefix=maybe_prefix(prefix, "context_wkv_proj"),
                disable_tp=True,
            )

            # Heads: final norm + hc_head, and the Markov and confidence heads.
            # Loaded from the "final" MTP layer weights (mtp.*) in the target
            # checkpoint.
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            hc_dim = self.hc_mult * config.hidden_size
            self.hc_head_fn = nn.Parameter(
                torch.empty(self.hc_mult, hc_dim, dtype=torch.float32),
                requires_grad=False,
            )
            self.hc_head_base = nn.Parameter(
                torch.empty(self.hc_mult, dtype=torch.float32), requires_grad=False
            )
            self.hc_head_scale = nn.Parameter(
                torch.empty(1, dtype=torch.float32), requires_grad=False
            )
            draft_vocab_size = (
                getattr(config, "draft_vocab_size", None) or config.vocab_size
            )
            self.markov_head = DSparkMarkovHead(
                config.vocab_size,
                draft_vocab_size,
                config.dspark_markov_rank,
                prefix=maybe_prefix(prefix, "markov_head"),
            )
            self.confidence_head: DSparkConfidenceHead | None = None
            if getattr(config, "enable_confidence_head", True):
                self.confidence_head = DSparkConfidenceHead(
                    config.hidden_size + config.dspark_markov_rank,
                    prefix=maybe_prefix(prefix, "confidence_head"),
                )
                # The head was added after the first DSpark checkpoints. The
                # indexed source manifest still requires it when advertised,
                # but checkpoints that genuinely omit it remain loadable.
                for param in self.confidence_head.parameters():
                    param.is_checkpoint_optional = True
        else:
            self.main_proj = PPMissingLayer()
            self.main_norm = PPMissingLayer()
            self.mhc_post = PPMissingLayer()
            self.hc_head = PPMissingLayer()
            self.topk_indices_buffer = None
            self.layers = nn.ModuleList(
                [PPMissingLayer() for _ in range(self.num_dspark_layers)]
            )
            self.context_wkv_proj = PPMissingLayer()
            self.norm = PPMissingLayer()
            self.markov_head = PPMissingLayer()
            self.confidence_head = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def combine_hidden_states(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        """main_x = main_norm(main_proj(concat of target aux hidden states)).

        `aux_hidden_states` is [T, hidden_size * len(target_layer_ids)].
        """
        expected = self.hidden_size * len(self.target_layer_ids)
        if aux_hidden_states.shape[-1] != expected:
            raise ValueError(
                f"DSpark aux hidden states are {aux_hidden_states.shape[-1]} wide, "
                f"expected {expected} ({len(self.target_layer_ids)} aux layers x "
                f"hidden_size {self.hidden_size}). Under PP, ALL dspark target "
                f"layers {self.target_layer_ids} must be on the last rank -- a "
                "custom VLLM_PP_LAYER_PARTITION whose last chunk is smaller than "
                "the aux layer count captures only the local subset."
            )
        return self.main_norm(self.main_proj(aux_hidden_states))

    @torch.inference_mode()
    def precompute_and_store_context_kv(
        self,
        main_x: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mappings: list[torch.Tensor | None] | None = None,
    ) -> None:
        """Insert the sliding-window context KV for every draft layer.

        Mirrors the reference DSparkAttention: each layer derives its context KV
        from the SAME projected target hidden `main_x`, via that layer's own
        `wkv` + `kv_norm` + RoPE + quant, then writes it at the
        layer's context slots.

        `context_slot_mappings` is a per-layer list (each entry is the context
        slot mapping for that layer's kv-cache group, since the hybrid manager may
        place draft layers in different groups). `None` (or a `None` entry)
        runs the projection to reserve workspace but writes nothing (profiling).
        """
        all_kv = self.context_wkv_proj(main_x).view(
            main_x.shape[0], self.num_dspark_layers, self.config.head_dim
        )
        for i, (layer, kv) in enumerate(
            zip(self.layers, all_kv.unbind(1), strict=True)
        ):
            slot_mapping = (
                None if context_slot_mappings is None else context_slot_mappings[i]
            )
            attn = layer.attn
            kv = attn.kv_norm(kv)
            if slot_mapping is None:
                continue
            _insert_context_kv(attn, kv, context_positions, slot_mapping)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        full_num_tokens = positions.shape[0]
        if self.use_sequence_parallel:
            if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
                forward_context = get_forward_context()
                forward_context.is_padding = sp_padding_mask(
                    forward_context.is_padding, inputs_embeds
                )
            inputs_embeds = sp_shard(inputs_embeds)
            input_ids = sp_shard(input_ids)
        mega_gate_metadata = None
        if self.use_mega_gate:
            mega_gate_metadata = prepare_mega_gate_routing_metadata(
                input_ids,
                has_hash_routing=False,
                image_sentinel_base_id=IMAGE_SENTINEL_BASE_ID
                if getattr(self.config, "vision_n_layers", 0) > 0
                else None,
            )
        # Expand to hc_mult copies for hyper-connections ([T, H] -> [T, hc, H]).
        hidden_states = inputs_embeds.unsqueeze(-2).repeat(1, self.hc_mult, 1)

        residual = post_mix = res_mix = None
        for layer in self.layers:
            hidden_states, residual, post_mix, res_mix = layer(
                hidden_states,
                positions,
                input_ids,
                post_mix,
                res_mix,
                residual,
                mega_gate_metadata=mega_gate_metadata,
            )
        hidden_states = self.mhc_post(hidden_states, residual, post_mix, res_mix)
        if self.use_sequence_parallel:
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
        # hc_head reduces the hc copies; return the PRE-norm head hidden
        hidden_states = self.hc_head(
            hidden_states,
            self.hc_head_fn,
            self.hc_head_scale,
            self.hc_head_base,
            self.rms_norm_eps,
            self.hc_eps,
        )
        return hidden_states


def _insert_context_kv(
    attn: nn.Module,
    kv: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """RoPE + quant + paged-cache insert of (already kv_norm'd) context KV.

    Reuses the DSV4 fused insert ops (which also process a query; we pass a dummy
    query and discard it, since context tokens have no query). Mirrors
    `DeepseekV4Attention._fused_qnorm_rope_kv_insert`.
    """
    swa_cache = attn.swa_cache_layer.kv_cache
    block_size = attn.swa_cache_layer.block_size
    cos_sin_cache = attn.rotary_emb.cos_sin_cache
    cache_dtype = swa_cache.dtype
    n_ctx = kv.shape[0]
    dummy_q = torch.zeros(
        (n_ctx, attn.n_local_heads, attn.head_dim),
        dtype=kv.dtype,
        device=kv.device,
    )
    if (
        cache_dtype == torch.uint8
        and getattr(attn, "kv_cache_dtype", None) == "int8_ds_mla"
    ):
        # int8_ds_mla paged layout: 512 signed-int8 bytes + fp32 row scale per
        # token (528B stride). MUST NOT fall through to the csrc fp8_ds_mla
        # writer below: both caches are uint8-typed, but that kernel writes
        # the 576/584-byte UE8M0 layout -- the draft's attention then reads
        # the rows back as int8 garbage. This was the DSpark bring-up's
        # collapsed/input-insensitive draft logits: every context row the
        # draft attended over was format-corrupted.
        fused_qnorm_rope_kv_int8_ds_mla_insert(
            dummy_q,
            kv,
            swa_cache,
            slot_mapping,
            positions,
            cos_sin_cache,
            attn.padded_heads,
            attn.eps,
            block_size,
        )
    elif cache_dtype == torch.uint8:
        # fp8_ds_mla UE8M0 paged layout
        swa_2d = swa_cache.view(swa_cache.shape[0], -1)
        torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
            dummy_q,
            kv,
            swa_2d,
            slot_mapping,
            positions,
            cos_sin_cache,
            attn.padded_heads,
            attn.eps,
            block_size,
        )
    elif cache_dtype == torch.bfloat16:
        swa_3d = swa_cache.view(-1, block_size, attn.head_dim)
        torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert(
            dummy_q,
            kv,
            swa_3d,
            slot_mapping,
            positions,
            cos_sin_cache,
            attn.eps,
            block_size,
        )
    else:  # per-tensor fp8 (torch.float8_e4m3fn)
        # TODO(ben): double-check if this is being dispatched correctly for FI backend
        swa_3d = swa_cache.view(-1, block_size, attn.head_dim)
        dummy_q_fp8 = torch.zeros_like(dummy_q, dtype=torch.float8_e4m3fn)
        torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert(
            dummy_q,
            kv,
            dummy_q_fp8,
            swa_3d,
            slot_mapping,
            positions,
            cos_sin_cache,
            attn._flashinfer_fp8_kv_scale,
            attn._flashinfer_fp8_q_scale_inv,
            attn.eps,
            block_size,
        )


class DSparkDeepseekV4ForCausalLM(DeepseekV4ForCausalLM):
    """Inherits from the TARGET's own ForCausalLM class, not bare nn.Module --
    matches the established upstream idiom for PP-interface-compliant draft
    models (EagleLlamaForCausalLM(LlamaForCausalLM), DFlashQwen3ForCausalLM
    (Qwen3ForCausalLM)): the only purpose of the inheritance is to pick up
    SupportsPP + make_empty_intermediate_tensors via the class hierarchy for
    config/model.py's verify_with_parallel_config gate. __init__ deliberately
    does NOT call the parent's (bypassed via nn.Module.__init__ directly,
    same as upstream) -- this class builds its own small draft model, not the
    target's real layers. Confirmed via upstream source: neither Eagle nor
    DFlash's forward() has any PP-aware control flow either (no is_last_rank
    check, no real IntermediateTensors handling) -- PP+speculative-decode is
    unvalidated anywhere in upstream vLLM's test suite, so this inheritance
    is a hygiene/consistency match, not a deeper correctness guarantee.
    """

    # Draft weights ship in the target checkpoint (mtp.*). Grafted checkpoints
    # carry per-stage embed/head copies identical to the target's: stage 0's
    # embedding loads into the draft's own VocabParallelEmbedding (required
    # under PP>1, where dspark/utils.py skips target-aliasing because target
    # embed and draft live on different ranks); lm_head is always aliased from
    # the target (same last rank). Flag stays False so PP=1 still aliases the
    # target embedding and frees the duplicate.
    has_own_embed_tokens = False
    has_own_lm_head = False
    # Full-vocab draft: draft ids are target ids, no remapping needed.
    draft_id_to_target_id = None

    packed_modules_mapping = DeepseekV4ForCausalLM.packed_modules_mapping

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        assert vllm_config.speculative_config is not None
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        self.config = self.draft_model_config.hf_config
        self._shares_target_embed_tokens = (
            getattr(vllm_config.parallel_config, "pipeline_parallel_size", 1) == 1
            and not self.has_own_embed_tokens
        )
        self._expected_dspark_checkpoint_names: set[str] | None = None
        parallel_config = vllm_config.parallel_config
        ep_size = (
            getattr(parallel_config, "data_parallel_size", 1)
            * getattr(parallel_config, "prefill_context_parallel_size", 1)
            * getattr(parallel_config, "tensor_parallel_size", 1)
        )
        ep_filter_can_hide_sources = (
            getattr(parallel_config, "enable_expert_parallel", False)
            and getattr(parallel_config, "enable_ep_weight_filter", False)
            and not getattr(parallel_config, "enable_eplb", False)
            and ep_size > 1
        )
        # Only multi-rank EP filtering can legitimately hide indexed routed
        # experts from the iterator. EP=1 must account for every source tensor.
        self._requires_all_expert_checkpoint_names = not ep_filter_can_hide_sources
        # Select shards from the index because native and grafted checkpoints
        # place the same MTP tensors in different files.
        _model_path = self.draft_model_config.model
        if os.path.isdir(_model_path):
            manifest = _indexed_dspark_weight_manifest(
                _model_path,
                require_routed_experts=self._requires_all_expert_checkpoint_names,
            )
            if manifest is not None:
                indexed_files, expected_names = manifest
                if self._shares_target_embed_tokens:
                    expected_names.discard("mtp.0.emb.tok_emb.weight")
                self.allow_patterns_overrides = indexed_files
                self._expected_dspark_checkpoint_names = expected_names
        self.quant_config = vllm_config.quant_config
        self.pad_shared_expert = getattr(
            self.quant_config, "weight_block_size", None
        ) is not None and not _use_sequence_parallel(vllm_config)
        self.model = DSparkDeepseekV4Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        # Shared with the target (aliased by the speculator's load utility).
        self.lm_head = ParallelLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.set_moe_parameters()

    def set_moe_parameters(self) -> None:
        if not hasattr(self.model, "layers"):
            return
        collect_moe_layers(
            self,
            self.model.layers,
            self.config,
            decoder_layer_type=DeepseekV4DecoderLayer,
            moe_type=DeepseekV4MoE,
        )

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        """NOTE: NOT inherited from DeepseekV4ForCausalLM despite the class
        hierarchy above -- the target sets this as a per-INSTANCE attribute
        inside its own __init__ (self.make_empty_intermediate_tensors =
        self.model.make_empty_intermediate_tensors), which this class's
        __init__ deliberately never calls (see class docstring). Verified
        empirically: without this explicit override, config/model.py's
        verify_with_parallel_config gate fails the same way it did before
        SupportsPP was added at all. Only shape/dtype need to be
        profiling-safe -- see forward()'s docstring for why the contents are
        never consumed for correctness.
        """
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, self.config.hidden_size), dtype=dtype, device=device
                )
            }
        )

    # --- Hooks used by the speculator -------------------------------------

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def combine_hidden_states(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.model.combine_hidden_states(aux_hidden_states)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        # DSV4 MLA path: each draft layer's sliding-window cache is a separate
        # layer, named by its prefix.
        return [layer.attn.swa_cache_layer.prefix for layer in self.model.layers]

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mappings: list[torch.Tensor | None] | None = None,
    ) -> None:
        self.model.precompute_and_store_context_kv(
            context_states, context_positions, context_slot_mappings
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        # Structural-only: satisfies interfaces.supports_pp's
        # supports_kw(forward, "intermediate_tensors") inspection so
        # verify_with_parallel_config allows constructing a
        # pipeline_parallel_size > 1 VllmConfig at all. Always None in
        # practice -- the speculator calls this directly (not through the
        # generic per-rank PP forward loop) and only ever does so on
        # get_pp_group().is_last_rank (model_runner.py gates propose() behind
        # `if not self.is_last_pp_rank: return None, None` before reaching
        # the speculator), where this draft's layers/heads are unconditionally
        # colocated (see DSparkDeepseekV4Model.__init__).
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> torch.Tensor:
        # Returns the pre-norm hc_head hidden ([T, hidden_size]).
        del intermediate_tensors
        return self.model(input_ids, positions, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Base logits U_k = lm_head(norm(head_hidden))."""
        return self.logits_processor(self.lm_head, self.model.norm(hidden_states))

    def compute_draft_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Full-vocab draft: base logits, no d2t scatter.
        return self.compute_logits(hidden_states)

    def compute_draft_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This TP rank's vocab shard of compute_draft_logits, not gathered."""
        return self.logits_processor(
            self.lm_head, self.model.norm(hidden_states), skip_gather=True
        )

    def map_draft_to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids  # full-vocab: draft ids are target ids

    def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.embed(token_ids)

    def markov_bias(self, markov_embed: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.bias(markov_embed, self.logits_processor)

    def compute_confidence(
        self, head_hidden: torch.Tensor, markov_embed: torch.Tensor
    ) -> torch.Tensor:
        """Per-position acceptance probability for each drafted token."""
        assert self.model.confidence_head is not None
        return torch.sigmoid(self.model.confidence_head(head_hidden, markov_embed))

    # --- Weight loading ----------------------------------------------------

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the `mtp.{0,1,2}.*` draft weights from the target checkpoint.

        Non-MTP weights are skipped. The target always supplies `lm_head`; it
        also supplies `embed_tokens` for PP=1.
        """
        if not self.model._owns_dspark_layers:
            return set()

        first_layer = self.model.layers[0]
        use_native_mega_moe = first_layer.ffn.use_native_mega_moe
        if use_native_mega_moe:
            expert_mapping = make_deepseek_v4_expert_params_mapping(
                self.config.n_routed_experts
            )
        else:
            expert_mapping = fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="w1",
                ckpt_down_proj_name="w2",
                ckpt_up_proj_name="w3",
                num_experts=self.config.n_routed_experts,
                num_redundant_experts=getattr(
                    first_layer.ffn, "n_redundant_experts", 0
                ),
            )
        # Mirror the target model's weights mapper (model.py
        # _make_deepseek_v4_weights_mapper): fp4 AND int4 experts register
        # ".weight_scale"; only block-fp8 experts use ".weight_scale_inv".
        # The int4 case was missing here, so loading the dsv4_int (W4A16
        # Marlin) MTP graft looked up w13_weight_scale_inv params that the
        # draft's quantized MoE never registers -> KeyError at init.
        expert_scale_suffix = (
            ".weight_scale"
            if getattr(self.config, "expert_dtype", "fp4") in ("fp4", "int4")
            else ".weight_scale_inv"
        )

        # (param_name, ckpt_shard_name, shard_id) for non-expert stacked params.
        stacked_params_mapping = [
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
            ("attn.fused_wqa_wkv", "attn.wq_a", 0),
            ("attn.fused_wqa_wkv", "attn.wkv", 1),
        ]

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        seen_checkpoint_names: set[str] = set()
        loaded_confidence_head = False

        weights = duplicate_context_wkv_weights(weights, len(self.model.layers))
        for name, loaded_weight in weights:
            checkpoint_name = name
            mapped = self._remap_dspark_name(name)
            if mapped is None:
                continue
            seen_checkpoint_names.add(checkpoint_name)
            name = mapped
            if "confidence_head." in name:
                if self.model.confidence_head is None:
                    # Head disabled by config. The source tensor is recorded as
                    # seen above, so the manifest check still accounts for it.
                    continue
                loaded_confidence_head = True

            # ``.scale`` -> per-method scale suffix.
            if name.endswith(".scale"):
                suffix = (
                    expert_scale_suffix
                    if _EXPERT_SCALE_RE.search(name)
                    else ".weight_scale_inv"
                )
                name = name.removesuffix(".scale") + suffix
            if ".shared_experts." in name:
                experts = self.model.layers[extract_layer_index(name)].ffn.experts
                if getattr(experts, "has_fused_shared_experts", False):
                    loaded_params.add(
                        experts.load_shared_expert_weight(name, loaded_weight)
                    )
                    continue
            if ".shared_experts.w2" in name:
                name = name.replace(".shared_experts.w2", ".shared_experts.down_proj")
            if self.pad_shared_expert and ".shared_experts." in name:
                loaded_weight = DeepseekV4Model._pad_shared_expert_weight(
                    self.quant_config, name, loaded_weight
                )

            if name.startswith("model.context_wkv_proj."):
                param = params_dict[name]
                param.weight_loader(param, loaded_weight, loaded_weight.shard_id)
                loaded_params.add(name)
                continue

            # E8M0 expert scales: keep raw exponent bytes.
            if ".experts." in name:
                if (
                    "weight_scale" in name
                    and loaded_weight.dtype == torch.float8_e8m0fnu
                ):
                    loaded_weight = loaded_weight.view(torch.uint8)
                # A checkpoint expert can map to multiple local physical replicas.
                # Load every local slot or the remaining replicas stay uninitialized.
                for param_name, weight_name, expert_id, shard_id in expert_mapping:
                    if weight_name not in name:
                        continue
                    name_mapped = name.replace(weight_name, param_name)
                    param = params_dict[name_mapped]
                    success = param.weight_loader(
                        param,
                        loaded_weight,
                        name_mapped,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        loaded_params.add(name_mapped)
                continue

            # Stacked rules only apply to decoder-layer weights. Head-stack params
            # (main_proj/norm/hc_head/markov_head/confidence_head) load directly.
            # Otherwise e.g. "markov_w1" would collide with the "w1" shard rule.
            is_layer_param = name.startswith("model.layers.")
            for param_name, weight_name, stacked_shard_id in stacked_params_mapping:
                if not is_layer_param or weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict[name]
                param.weight_loader(param, loaded_weight, stacked_shard_id)
                loaded_params.add(name)
                break
            else:
                if name.endswith(".ffn.gate.bias"):
                    name = name.replace(
                        ".ffn.gate.bias", ".ffn.gate.e_score_correction_bias"
                    )
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(name)

        self._validate_loaded_parameters(loaded_params, seen_checkpoint_names)
        if self.model.confidence_head is not None and not loaded_confidence_head:
            self.model.confidence_head = None
        logger.info_once("DSpark draft model loaded: %d params", len(loaded_params))
        return loaded_params

    def _validate_loaded_parameters(
        self,
        loaded_params: set[str],
        seen_checkpoint_names: set[str],
    ) -> None:
        expected_names = self._expected_dspark_checkpoint_names
        if expected_names is not None:
            missing_checkpoint_names = sorted(expected_names - seen_checkpoint_names)
            if missing_checkpoint_names:
                raise ValueError(
                    "DSpark checkpoint source tensors were not provided by the "
                    f"weight iterator: {missing_checkpoint_names}"
                )

        required = {
            name
            for name, param in self.named_parameters()
            if not getattr(param, "is_checkpoint_optional", False)
        }
        if not self.has_own_lm_head:
            required = {
                name
                for name in required
                if name != "lm_head" and not name.startswith("lm_head.")
            }
        if self._shares_target_embed_tokens:
            required = {
                name
                for name in required
                if name != "model.embed_tokens"
                and not name.startswith("model.embed_tokens.")
            }

        missing = sorted(required - loaded_params)
        if missing:
            raise ValueError(
                "DSpark checkpoint did not initialize owned draft parameters: "
                f"{missing}"
            )

    def process_weights_after_loading(self) -> None:
        pass

    def _remap_dspark_name(self, name: str) -> str | None:
        """Map a checkpoint `mtp.{i}.*` name to this model's parameter path.

        Returns None for non-mtp weights (owned by the target model).
        """
        return _remap_dspark_checkpoint_name(name)
