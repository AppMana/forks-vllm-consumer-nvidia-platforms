# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline Parallelism utils for V2 Model Runner."""

from collections import deque
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import get_pp_group, get_tp_group
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.utils import record_function_or_nullcontext
from vllm.v1.worker.gpu.input_batch import InputBatch

PP_POSITIONS_KEY = "pp_positions"


@dataclass(slots=True)
class PendingRecv:
    """Per-step slot data for a deferred postprocess on the main stream."""

    event: torch.cuda.Event

    # [num_reqs, combined_width]: one single tensor packing everything sent
    # in the one broadcast call -- verified sampled tokens, the newly
    # proposed (not-yet-verified) next block, and num_sampled/num_rejected
    # as trailing int64 columns. Split back apart in get_prev_sampled_outputs.
    payload: torch.Tensor
    idx_mapping: torch.Tensor  # [num_reqs]
    idx_mapping_np: np.ndarray  # [num_reqs]
    # Records which rows need a deferred postprocess (bool).
    need_sampled_mask: np.ndarray  # [num_reqs]
    # Snapshot of slot generation counters at receive time, used to
    # detect requests aborted since then.
    gen_at_receive_np: np.ndarray  # [num_reqs]


def compute_need_sampled_mask(input_batch: InputBatch) -> np.ndarray | None:
    """Return a bool array of shape `[input_batch.num_reqs]` marking requests
    with outputs that might be needed in a subsequent (decode) step.
    Returns None if no sampled outputs are needed in the requests' next step."""
    old_computed = input_batch.num_computed_tokens_np
    prefill_len = input_batch.prefill_len_np
    # Exclude non-final prefill chunks (they don't produce a sample).
    need_sampled_mask = old_computed + input_batch.num_scheduled_tokens >= prefill_len
    if input_batch.max_seq_len_np is not None:
        # Also exclude final prefill chunks whose single sampled token reaches
        # the request's length cap.
        finished_prefill = prefill_len + 1 >= input_batch.max_seq_len_np
        finished_prefill &= input_batch.is_prefilling_np
        need_sampled_mask &= ~finished_prefill
    return need_sampled_mask if need_sampled_mask.any() else None


class PPHandler:
    """Runs the PP sampled-token broadcast/recv on a side stream so the
    default stream isn't gated by the matching peer call. Step T's recv is
    consumed at step T+pp_size via `get_prev_sampled_outputs`.

    Uses a dedicated NCCL communicator (sibling of the PP `device_group`)
    for the broadcast so it does not serialize on the wire with the
    inter-stage hidden-state p2p send/recv ops.

    `receive`/`broadcast` must each issue exactly one `torch.distributed
    .broadcast` call. Do not add a second one to carry new data -- pack it
    into the existing payload tensor instead (see `payload_width`). Every
    additional tensor allocated independently and broadcast on its own is
    a real correctness risk: a narrow tensor unbound/sliced from another
    (e.g. row 1 of a stacked [2, N] tensor) can land at a non-16-byte-
    aligned offset, and Triton compiles a distinct, effectively unwarmable
    kernel specialization for an unaligned pointer -- this is what caused
    a real, hours-long "hang" that was actually a live cold compile, not a
    deadlock. One tensor, one broadcast, always aligned.
    """

    def __init__(
        self, max_num_reqs: int, num_speculative_steps: int, device: torch.device
    ):
        self.is_last_rank = get_pp_group().is_last_rank
        self.last_rank = get_pp_group().last_rank
        self.num_speculative_steps = num_speculative_steps
        self.max_sample_len = num_speculative_steps + 1
        # Single-tensor payload width, one broadcast call: verified sampled
        # tokens, the newly-proposed (not-yet-verified) next block, then
        # num_sampled and num_rejected as two trailing int64 columns.
        self.tokens_width = self.max_sample_len + num_speculative_steps
        self.payload_width = self.tokens_width + 2
        self.device = device
        self.main_stream = torch.cuda.current_stream(device)
        self.broadcast_stream = torch.cuda.Stream(device)

        # On non-last ranks, a FIFO with one entry per in-flight step: the entry
        # pushed by step T's `receive` is consumed pp_size steps later. Pre-seeded
        # with pp_size None placeholders so the first pp_size consumes are no-ops.
        # None means no postprocess is pending for that step (broadcast skipped).
        # Only XPU can disable microbatching via VLLM_XPU_PP_MICROBATCH.
        ring_depth = get_pp_group().world_size
        if current_platform.is_xpu() and not envs.VLLM_XPU_PP_MICROBATCH:
            ring_depth = 1
        self.queue: deque[PendingRecv | None] = (
            deque() if self.is_last_rank else deque([None] * ring_depth)
        )

        # Per req-index generation counter, incremented every time a request
        # index is freed in RequestStats. Used for invalidating freed req data
        # between PP decodes.
        self.req_idx_gen_np = np.zeros(max_num_reqs, dtype=np.int32)

        # Dedicated subgroup for the sampled-token broadcast.
        self.broadcast_group = get_pp_group().make_sibling_device_group(
            group_desc="pp_broadcast"
        )
        # Aux hidden states taken by earlier stages, and by this non-last stage.
        self.upstream_aux_keys: tuple[str, ...] = ()
        self.local_aux_keys: tuple[str, ...] = ()
        self.num_aux_hidden_states = 0
        # Whether positions depend on encoder outputs, which only the first
        # stage has, so later stages use the first stage's positions.
        self.relay_positions = False
        # The intermediate tensors this stage receives sharded across TP ranks.
        self.sequence_parallel: frozenset[str] = frozenset()
        # Synthetic warmup batches discard outputs. Keep their side-stream
        # sampled-token traffic from overlapping the next activation transfer.
        self.disabled = False

    def set_disabled(self, disabled: bool) -> None:
        self.disabled = disabled

    def on_req_idx_freed(self, req_idx: int) -> None:
        self.req_idx_gen_np[req_idx] += 1

    def configure_aux_hidden_state_relay(self, model: torch.nn.Module) -> None:
        from vllm.model_executor.models.interfaces import get_eagle_decoder

        decoder = get_eagle_decoder(model)
        assert decoder is not None
        self.upstream_aux_keys, self.local_aux_keys = (
            decoder.aux_hidden_state_slot_keys()
        )
        self.num_aux_hidden_states = len(decoder.aux_hidden_state_layers)

    def relay_aux_hidden_states(
        self,
        intermediate_tensors: IntermediateTensors | None,
        output_intermediate_tensors: IntermediateTensors,
    ) -> IntermediateTensors:
        """Forward earlier stages' aux hidden states next to this stage's."""
        missing = [
            key
            for key in self.local_aux_keys
            if key not in output_intermediate_tensors.tensors
        ]
        if missing:
            raise RuntimeError(
                f"The model did not send aux hidden states {missing} to the next "
                "PP stage; its forward must add pack_local_aux_hidden_states() "
                "to the IntermediateTensors it returns."
            )
        if not self.upstream_aux_keys:
            return output_intermediate_tensors
        assert intermediate_tensors is not None
        return IntermediateTensors(
            output_intermediate_tensors.tensors
            | {key: intermediate_tensors[key] for key in self.upstream_aux_keys}
        )

    def allocate_intermediate_tensors(
        self,
        model: torch.nn.Module,
        dtype: torch.dtype,
        max_num_tokens: int,
        num_position_dims: int,
    ) -> IntermediateTensors:
        """What a non-first stage receives: the intermediate tensors its model
        declares, as it allocates them, plus the positions the first stage
        relays and the aux hidden states earlier stages take."""
        tensors = model.make_empty_intermediate_tensors(
            max_num_tokens, dtype, self.device
        )
        # A model declares a tensor sequence parallel by allocating one TP
        # rank's rows of it.
        rows = {k: t.shape[0] for k, t in tensors.items()}
        self.sequence_parallel = frozenset(
            k for k, n in rows.items() if n != max_num_tokens
        )
        if self.sequence_parallel:
            sp_rows = cdiv(max_num_tokens, get_tp_group().world_size)
            assert all(rows[k] == sp_rows for k in self.sequence_parallel), (
                f"Intermediate tensors of {rows} rows for {max_num_tokens} tokens"
            )
        if self.relay_positions:
            tensors[PP_POSITIONS_KEY] = torch.zeros(
                (max_num_tokens, num_position_dims),
                dtype=torch.int64,
                device=self.device,
            )
        if self.upstream_aux_keys:
            from vllm.model_executor.models.interfaces import get_eagle_decoder

            decoder = cast(torch.nn.Module, get_eagle_decoder(model))
            for key in self.upstream_aux_keys:
                tensors[key] = torch.zeros(
                    (max_num_tokens, decoder.config.hidden_size),
                    dtype=decoder.aux_hidden_state_dtype or dtype,
                    device=self.device,
                )
        return tensors

    def send_positions(
        self, output_intermediate_tensors: IntermediateTensors, positions: torch.Tensor
    ) -> IntermediateTensors:
        """Add this step's positions to the tensors sent to the next stage."""
        if not self.relay_positions:
            return output_intermediate_tensors
        # Token-major, since IntermediateTensors are sliced along dim 0.
        token_major = positions.movedim(-1, 0).contiguous()
        return IntermediateTensors(
            output_intermediate_tensors.tensors | {PP_POSITIONS_KEY: token_major}
        )

    def receive_positions(
        self,
        intermediate_tensors: IntermediateTensors,
        positions: torch.Tensor,
        num_tokens: int,
    ) -> None:
        """Overwrite the locally prepared positions with the first stage's."""
        if not self.relay_positions:
            return
        received = intermediate_tensors[PP_POSITIONS_KEY][:num_tokens]
        positions[..., :num_tokens].copy_(received.movedim(0, -1))

    def intermediate_tensor_inputs(
        self, persistent: IntermediateTensors, num_tokens: int
    ) -> IntermediateTensors:
        """Views of the persistent intermediate tensors for a batch padded to
        `num_tokens`: `cdiv(num_tokens, tp_size)` rows of the sequence-parallel
        ones."""
        sp_rows = cdiv(num_tokens, get_tp_group().world_size)
        return IntermediateTensors(
            {
                k: v[: sp_rows if k in self.sequence_parallel else num_tokens]
                for k, v in persistent.items()
            }
        )

    def copy_received(
        self,
        persistent: IntermediateTensors,
        received: IntermediateTensors,
        num_tokens: int,
        num_tokens_padded: int,
    ) -> None:
        """Copy the received tokens into the persistent intermediate tensors.

        The previous stage sends the first `num_tokens` rows of each tensor, so
        every TP rank receives `min(cdiv(padded, tp_size), num_tokens)` rows of a
        sequence-parallel one, `padded` being that stage's padded batch size.
        Where that differs from this stage's count, every TP rank sees it and
        the rows are re-split for this stage's padding."""
        tp = get_tp_group()
        sp_rows = cdiv(num_tokens_padded, tp.world_size)
        for k, dst in persistent.items():
            src = received[k]
            if k not in self.sequence_parallel:
                src = src[:num_tokens]
            elif src.shape[0] != min(sp_rows, num_tokens):
                # The previous stage padded the batch to another size.
                src = tp.all_gather(src, 0)[:num_tokens]
                src = src[tp.rank_in_group * sp_rows :][:sp_rows]
            # Some PP transports receive into the persistent tensors.
            if src.data_ptr() != dst.data_ptr():
                dst[: src.shape[0]].copy_(src)

    def prepare_intermediate_tensors(
        self,
        persistent: IntermediateTensors,
        received: IntermediateTensors | None,
        positions: torch.Tensor,
        input_batch: InputBatch,
    ) -> IntermediateTensors:
        """The model's intermediate tensors for this step: what the previous
        stage sent (nothing in dummy runs) copied into the persistent tensors,
        as views for the padded batch. CUDA graph padding can differ between
        stages, so only the unpadded tokens are copied."""
        if received is not None:
            num_tokens = input_batch.num_tokens
            self.copy_received(
                persistent, received, num_tokens, input_batch.num_tokens_after_padding
            )
            self.receive_positions(received, positions, num_tokens)
        return self.intermediate_tensor_inputs(
            persistent, input_batch.num_tokens_after_padding
        )

    def add_upstream_aux_hidden_states(
        self,
        intermediate_tensors: IntermediateTensors | None,
        model_output: torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Turn the last stage's model output, which carries only the aux hidden
        states this stage took, into the full list the speculator reads. Call it
        once per forward."""
        if isinstance(model_output, tuple):
            hidden_states, aux_hidden_states = model_output
        else:
            hidden_states, aux_hidden_states = model_output, []
        if self.upstream_aux_keys:
            assert intermediate_tensors is not None
            aux_hidden_states = [
                intermediate_tensors[key] for key in self.upstream_aux_keys
            ] + aux_hidden_states
        if len(aux_hidden_states) != self.num_aux_hidden_states:
            raise RuntimeError(
                f"The last PP stage has {len(aux_hidden_states)} aux hidden states "
                f"for {self.num_aux_hidden_states} requested layers; the model's "
                "forward must take them at global layer indices."
            )
        return hidden_states, aux_hidden_states

    def get_prev_sampled_outputs(self) -> dict[str, torch.Tensor | None] | None:
        """Consume the entry from pp_size steps ago and wait for its recv event,
        then filter out entries whose request was freed since `receive`."""
        if not self.queue:
            return None
        slot = self.queue.popleft()
        # Reserve this step's slot; `receive` overwrites it if applicable.
        self.queue.append(None)
        if slot is None:
            return None

        # Skip requests which did not need sampled output and/or those already
        # finished. This validity information is already available on the CPU,
        # so compact the fixed-size device tensors here instead of returning -1
        # entries that downstream code must discover with a synchronizing CUDA
        # boolean reduction and dynamic boolean indexing.
        freed = self.req_idx_gen_np[slot.idx_mapping_np] != slot.gen_at_receive_np
        exclude_mask = freed | ~slot.need_sampled_mask
        idx_mapping = slot.idx_mapping
        payload = slot.payload
        if exclude_mask.any():
            if exclude_mask.all():
                # No states require update anymore.
                return None
            keep_mask = ~exclude_mask
            idx_mapping_np = slot.idx_mapping_np[keep_mask]
            idx_mapping = async_tensor_h2d(idx_mapping_np, device=self.device)
            row_indices_np = np.flatnonzero(keep_mask).astype(np.int64)
            row_indices = async_tensor_h2d(row_indices_np, device=self.device)

        self.main_stream.wait_event(slot.event)
        if exclude_mask.any():
            payload = payload.index_select(0, row_indices)
        return self._unpack_payload(payload, idx_mapping)

    def warmup_sampled_outputs(self) -> dict[str, torch.Tensor | None]:
        """Outputs shaped like a received payload for one masked (-1) row.

        Used to JIT-compile the deferred consume path before serving: the
        views are sliced from a payload of the real width, so every kernel
        downstream sees the strides and alignment of a live receive.
        """
        payload = torch.zeros(
            1, self.payload_width, dtype=torch.int64, device=self.device
        )
        idx_mapping = torch.full((1,), -1, dtype=torch.int64, device=self.device)
        return self._unpack_payload(payload, idx_mapping)

    def _unpack_payload(
        self, payload: torch.Tensor, idx_mapping: torch.Tensor
    ) -> dict[str, torch.Tensor | None]:
        sampled_tokens = payload[:, : self.max_sample_len]
        proposed_tokens = (
            payload[:, self.max_sample_len : self.tokens_width]
            if self.num_speculative_steps > 0
            else None
        )
        num_sampled = payload[:, self.tokens_width].to(torch.int32)
        num_rejected = payload[:, self.tokens_width + 1].to(torch.int32)
        return dict(
            sampled_tokens=sampled_tokens,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            proposed_tokens=proposed_tokens,
            idx_mapping=idx_mapping,
        )

    def receive(self, input_batch: InputBatch) -> bool:
        """Returns True iff sampled tokens need to be gathered from *all*
        requests in the batch."""
        assert not self.is_last_rank
        if self.disabled:
            return False
        need_sampled_mask = compute_need_sampled_mask(input_batch)
        if need_sampled_mask is None:
            # Leave this step's reserved slot as None.
            return False

        # Snapshot the per-slot generation counter so a later free of any of
        # these RequestStates request indices is detectable at consume time.
        gen_at_receive_np = self.req_idx_gen_np[input_batch.idx_mapping_np]

        num_reqs = input_batch.num_reqs
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            # One single, freshly-allocated tensor -- naturally aligned, no
            # sub-view offsets -- carrying everything in one broadcast call.
            payload = torch.empty(
                num_reqs, self.payload_width, dtype=torch.int64, device=self.device
            )
            with record_function_or_nullcontext("gpu_model_runner: pp_receive"):
                torch.distributed.broadcast(
                    payload, src=self.last_rank, group=self.broadcast_group
                )
            event = self.broadcast_stream.record_event()
            # Must record_stream since this was allocated on broadcast stream but
            # later used on the main stream.
            payload.record_stream(self.main_stream)
        self.queue[-1] = PendingRecv(
            event,
            payload,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            need_sampled_mask,
            gen_at_receive_np,
        )
        return bool(need_sampled_mask.all())

    def broadcast(
        self,
        sampled_token_ids: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        input_batch: InputBatch,
        # [num_reqs, num_speculative_steps]; the NEW, not-yet-verified block
        # this rank just proposed via propose(). Non-last ranks need this as
        # real embedding input for their own next verification forward pass
        # -- only this rank can compute it (propose() needs aux_hidden_states,
        # which only exists here). Packed into the same payload tensor below.
        proposed_token_ids: torch.Tensor | None = None,
    ) -> None:
        assert self.is_last_rank
        if self.disabled:
            return
        if compute_need_sampled_mask(input_batch) is None:
            # No request needs sampled outputs for a subsequent decode step.
            return

        assert sampled_token_ids.dtype == torch.int64
        # The plain (non-speculative) Sampler always returns width 1
        # (sampled.view(-1, 1)), regardless of max_sample_len -- e.g. a
        # prefill/first step, before any draft tokens are active yet. Only
        # the RejectionSampler pads to max_sample_len. receive() allocates a
        # fixed max_sample_len-wide column range, so pad here to match;
        # post_update only ever reads the first num_sampled[req] columns of
        # a row, so the padding value itself is never consumed.
        width = sampled_token_ids.shape[1]
        assert width <= self.max_sample_len
        if width < self.max_sample_len:
            sampled_token_ids = torch.nn.functional.pad(
                sampled_token_ids, (0, self.max_sample_len - width)
            )
        parts = [sampled_token_ids]
        if self.num_speculative_steps > 0:
            assert proposed_token_ids is not None
            assert proposed_token_ids.dtype == torch.int64
            assert proposed_token_ids.shape[1] == self.num_speculative_steps
            parts.append(proposed_token_ids)
        parts.append(num_sampled.to(torch.int64).unsqueeze(1))
        parts.append(num_rejected.to(torch.int64).unsqueeze(1))
        # One single tensor, one broadcast call.
        payload = torch.cat(parts, dim=1).contiguous()

        if current_platform.is_xpu():
            self.main_stream.synchronize()

        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            with record_function_or_nullcontext("gpu_model_runner: pp_broadcast"):
                torch.distributed.broadcast(
                    payload, src=self.last_rank, group=self.broadcast_group
                )
            payload.record_stream(self.broadcast_stream)
