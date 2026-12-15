# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.lwd import LwdConnectionId
from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.worker.gpu.lwd.cloud_input import (
    LwdCloudBatchView,
    LwdCloudInputAssembler,
    LwdPromptStage,
    LwdPromptWindow,
    LwdStagedWindow,
)

from vllm_ascend.worker.lwd_cloud_model.lwd_engram_inputs import (
    LwdEngramInputs,
    lwd_check_image_placeholder_spans,
)
from vllm_ascend.worker.lwd_hash.lwd_hash_routing import (
    LwdHashRoutingState,
    hash_layer_count,
)
from vllm_ascend.worker.lwd_hash.lwd_up_payload import LwdUpPayloadLayout


class LwdAscendCloudInputAssembler(LwdCloudInputAssembler):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        device: torch.device,
        hidden_size: int,
        max_num_tokens: int,
        enable_lookahead: bool,
        prompt_stage: LwdPromptStage | None = None,
    ) -> None:
        super().__init__(
            device=device,
            hidden_size=hidden_size,
            max_num_tokens=max_num_tokens,
            enable_lookahead=enable_lookahead,
            prompt_stage=prompt_stage,
        )
        self.lwd_hash_state: LwdHashRoutingState | None = None
        self.lwd_engram_inputs: LwdEngramInputs | None = None
        self._lwd_image_spans: dict[str, list[int]] = {}
        self._lwd_prompt_lens: dict[str, int] = {}
        config = vllm_config.model_config.hf_config
        self.up_payload_layout = LwdUpPayloadLayout.from_hf_config(hidden_size, config)
        num_hash_layers = hash_layer_count(config)
        self.num_hash_layers = num_hash_layers
        self.num_experts_per_tok = getattr(config, "num_experts_per_tok", 0)
        if num_hash_layers and vllm_config.lwd_config is not None:
            parallel = vllm_config.parallel_config
            if (
                parallel.data_parallel_size != 1
                or parallel.prefill_context_parallel_size != 1
                or parallel.decode_context_parallel_size != 1
            ):
                raise ValueError("LWD Hash routing requires DP=PCP=DCP=1")
            self.lwd_hash_state = LwdHashRoutingState(
                num_hash_layers,
                config.num_experts_per_tok,
                config.n_routed_experts,
            )
            self._lwd_hash_experts = torch.zeros(
                (max_num_tokens, num_hash_layers, self.num_experts_per_tok),
                dtype=torch.int32,
                device=device,
            )
            self._lwd_hash_prompt_mask = torch.zeros(max_num_tokens, dtype=torch.bool, device=device)
            self._lwd_hash_token_ids = torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
            self._lwd_hash_placeholder_ids = torch.zeros_like(self._lwd_hash_token_ids)
            self._lwd_hash_step_tokens: int | None = None

    def bind_engram_inputs(self, engram_inputs: LwdEngramInputs) -> None:
        self.lwd_engram_inputs = engram_inputs

    def add_engram_request(self, req_id: str, prompt_len: int, spans: list[int]) -> None:
        lwd_check_image_placeholder_spans(req_id, spans, self.lwd_engram_inputs is not None)
        self._lwd_prompt_lens[req_id] = prompt_len
        self._lwd_image_spans.pop(req_id, None)
        if spans:
            self._lwd_image_spans[req_id] = spans

    def release_engram_request(self, req_id: str) -> None:
        self._lwd_prompt_lens.pop(req_id, None)
        self._lwd_image_spans.pop(req_id, None)
        if self.lwd_engram_inputs is not None:
            self.lwd_engram_inputs.release(req_id)

    def image_token_id_at(self, req_id: str, position: int) -> int | None:
        spans = self._lwd_image_spans.get(req_id, ())
        for start, length, token_id in zip(spans[::3], spans[1::3], spans[2::3]):
            if start <= position < start + length:
                return token_id
        return None

    def _up_source_rank(self, connection: LwdConnectionId, ranks: list[int]) -> int:
        if self._up_src_ranks is None:
            return ranks[0]
        source = self._up_src_ranks.get(connection)
        if source is None:
            raise RuntimeError(
                f"[LWD] connection {connection} has no UP source rank; the "
                "connection was retired while requests still reference it"
            )
        return source

    def _host_window_check(
        self,
        plan: list[LwdPromptWindow],
        view: LwdCloudBatchView,
    ) -> int:
        """Pre-validate host staging state on the endpoint rank only.

        Returns 1 when any window fails validation, 0 otherwise. Run before
        any payload collective so a failure is raised on the whole TP group
        (via _verify_collective_contract) instead of raising on the endpoint
        alone while the other ranks hang forever inside the HCCL broadcast.
        """
        assert self.prompt_stage is not None
        for window in plan:
            if self.prompt_stage.consumed_rows(window.req_id) != window.start:
                return 1
            _, numel, _ = self.prompt_stage.segment_for(window.req_id, window.rows)
            if numel != window.rows * self.hidden_size:
                return 1
            if self.prompt_stage.take_req(window.req_id) is None:
                return 1
            if self.enable_lookahead:
                next_row = window.start + window.rows
                if (
                    next_row < int(view.prompt_len_np[window.req_index])
                    and next_row >= int(self.prompt_stage.recv_rows(window.req_id))
                ):
                    return 1
        return 0

    def _verify_collective_contract(
        self,
        numel: int,
        host_error: int,
        tp: Any,
        connection: LwdConnectionId,
    ) -> None:
        """Shape-stable contract check before every LWD payload broadcast.

        The payload collectives in _harvest_window/_broadcast_lookahead derive
        their shapes from per-rank host state. If those derivations drift
        apart, the mismatch never surfaces in Python: the HCCL kernel traps
        on device (aivec EZ9999, same PC on every rank, DIST ERR02005) and
        later stream syncs fail with 507035. This check uses a fixed-shape
        [2] int64 all_reduce (safe under any payload drift) so a mismatch or
        an endpoint host-staging failure makes the whole group raise
        deterministically in Python with the offending connection in the
        message.
        """
        import torch.distributed as dist

        flag = torch.tensor([numel, host_error], dtype=torch.int64, device=self.device)
        dist.all_reduce(flag, group=tp.device_group, async_op=True).wait()
        total_numel, total_errors = int(flag[0].item()), int(flag[1].item())
        if total_errors:
            raise RuntimeError(
                f"[LWD] host staging validation failed on the endpoint rank "
                f"for connection {connection} (failures={total_errors}); "
                "failing the whole TP group before the payload broadcast"
            )
        if total_numel != numel * tp.world_size:
            raise RuntimeError(
                f"[LWD] broadcast shape contract violated for connection "
                f"{connection}: local numel={numel}, group sum={total_numel}, "
                f"expected={numel * tp.world_size}"
            )

    def _harvest_window(
        self,
        plan: list[LwdPromptWindow],
        next_prompt_embeds: torch.Tensor,
        view: LwdCloudBatchView,
        connection: LwdConnectionId,
    ) -> LwdStagedWindow:
        import torch.distributed as dist

        tp = get_tp_group()
        source_rank = self._up_source_rank(connection, tp.ranks)
        numel = sum(window.rows for window in plan) * self._elements_per_row()
        if tp.world_size > 1:
            host_error = (
                self._host_window_check(plan, view) if source_rank == self._local_rank else 0
            )
            self._verify_collective_contract(numel, host_error, tp, connection)
        if source_rank == self._local_rank:
            device_payload, window_index, _ = super()._harvest_window(
                plan,
                next_prompt_embeds,
                view,
                connection,
            )
        else:
            device_payload = torch.empty(numel, dtype=torch.bfloat16, device=self.device)
            window_index = None
        if tp.world_size > 1:
            dist.broadcast(
                device_payload,
                src=source_rank,
                group=tp.device_group,
                async_op=True,
            ).wait()
        return LwdStagedWindow(device_payload, window_index, plan)

    def _broadcast_lookahead(
        self,
        plan: list[LwdPromptWindow],
        next_prompt_embeds: torch.Tensor,
        view: LwdCloudBatchView,
        connection: LwdConnectionId,
    ) -> None:
        if not self.enable_lookahead:
            return
        indices = self._lookahead_indices(plan, view)
        tp = get_tp_group()
        if tp.world_size == 1:
            return
        # The contract check runs even when local indices are empty: an
        # empty/non-empty split across ranks is itself a drift that must
        # fail fast instead of hanging the non-empty side in the broadcast.
        self._verify_collective_contract(len(indices), 0, tp, connection)
        if not indices:
            return
        import torch.distributed as dist

        index_tensor = torch.tensor(indices, dtype=torch.int64, device=self.device)
        lookahead = next_prompt_embeds.index_select(0, index_tensor)
        dist.broadcast(
            lookahead,
            src=self._up_source_rank(connection, tp.ranks),
            group=tp.device_group,
            async_op=True,
        ).wait()
        next_prompt_embeds.index_copy_(0, index_tensor, lookahead)

    def _elements_per_row(self) -> int:
        return self.up_payload_layout.bytes_per_token

    def stage_prompt_window(
        self,
        view: LwdCloudBatchView,
        inputs_embeds: torch.Tensor,
        next_prompt_embeds: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> None:
        super().stage_prompt_window(view, inputs_embeds, next_prompt_embeds, input_ids)
        # Populate request expert IDs from the received windows before reading them.
        self._prepare_hash_batch(view, input_ids)

    def _prepare_hash_batch(self, view: LwdCloudBatchView, input_ids: torch.Tensor | None) -> None:
        if self.lwd_hash_state is None:
            return
        self._lwd_hash_step_tokens = int(view.num_scheduled_tokens.sum())
        self._lwd_hash_prompt_mask.zero_()
        self._lwd_hash_token_ids.zero_()
        if input_ids is not None:
            self._lwd_hash_token_ids[: input_ids.shape[0]].copy_(input_ids)
        if not self._prompt_plan(view):
            return
        batch, mask = self.lwd_hash_state.build_batch(
            view.req_ids,
            view.num_scheduled_tokens,
            view.num_computed_tokens_np,
            view.prompt_len_np,
        )
        self._lwd_hash_experts.zero_()
        self._lwd_hash_experts[: batch.shape[0]].copy_(batch)
        self._lwd_hash_prompt_mask[: mask.shape[0]].copy_(mask)

    def _stage_window_extras(
        self,
        plan: list[LwdPromptWindow],
        device_payload: torch.Tensor,
        embed_offset: int,
    ) -> None:
        tail_offset = embed_offset
        assert self.prompt_stage is not None
        for segment_index, per_row in enumerate(self.up_payload_layout.tail_sizes_per_token):
            if per_row == 0:
                continue
            for window in plan:
                request = self.prompt_stage.take_req(window.req_id)
                assert request is not None
                tail_start, _ = request.tail_range_at(segment_index, window.start, window.rows)
                numel = window.rows * per_row
                device_payload[tail_offset : tail_offset + numel].copy_(
                    request.host[tail_start : tail_start + numel], non_blocking=True
                )
                tail_offset += numel

    def _inject_window_extras(
        self,
        staged: LwdStagedWindow,
        view: LwdCloudBatchView,
    ) -> None:
        layout = self.up_payload_layout
        if layout.num_engram_layers and self.lwd_engram_inputs is None:
            raise RuntimeError("[LWD] MRV2 received Engram hashes without the Engram state")
        total_rows = sum(window.rows for window in staged.plan)
        hash_offset = total_rows * self.hidden_size
        engram_offset = hash_offset + total_rows * layout.hash_bytes_per_token
        row = 0
        for window in staged.plan:
            if self.lwd_hash_state is not None:
                tail_start = hash_offset + row * layout.hash_bytes_per_token
                tail_end = tail_start + window.rows * layout.hash_bytes_per_token
                expert_ids = self._decode_expert_ids(staged.device_payload[tail_start:tail_end], window.rows)
                self.lwd_hash_state.add_chunk(
                    window.req_id,
                    int(view.prompt_len_np[window.req_index]),
                    window.start,
                    expert_ids,
                )
            if self.lwd_engram_inputs is not None:
                tail_start = engram_offset + row * layout.engram_bytes_per_token
                tail_end = tail_start + window.rows * layout.engram_bytes_per_token
                hashes = self._decode_engram_hashes(staged.device_payload[tail_start:tail_end], window.rows)
                embed_start = row * self.hidden_size
                embed_end = embed_start + window.rows * self.hidden_size
                embeds = staged.device_payload[embed_start:embed_end].view(window.rows, self.hidden_size)
                self.lwd_engram_inputs.add_prompt_chunk(
                    window.req_id,
                    window.start,
                    self._lwd_prompt_lens[window.req_id],
                    self._lwd_image_spans.get(window.req_id, []),
                    embeds,
                )
                output = int(view.query_start_loc_np[window.req_index])
                self.lwd_engram_inputs.write_prompt_hashes(window.req_index, output, hashes)
            row += window.rows

    def _decode_expert_ids(self, seg: torch.Tensor, rows: int) -> torch.Tensor:
        return (
            seg.contiguous()
            .to(torch.uint8)
            .view(torch.int32)
            .view(rows, self.num_hash_layers, self.num_experts_per_tok)
        )

    def _decode_engram_hashes(self, seg: torch.Tensor, rows: int) -> torch.Tensor:
        layout = self.up_payload_layout
        return (
            seg.contiguous()
            .to(torch.uint8)
            .view(torch.int32)
            .view(rows, layout.num_engram_layers, layout.num_engram_cols)
        )

    def clear_hash_step(self) -> None:
        if self.lwd_hash_state is None:
            return
        self._lwd_hash_step_tokens = None
        self._lwd_hash_prompt_mask.zero_()
        self._lwd_hash_token_ids.zero_()

    def release_hash_request(self, req_id: str) -> None:
        if self.lwd_hash_state is not None:
            self.lwd_hash_state.discard(req_id)

    def hash_model_inputs(self, num_tokens: int) -> dict[str, Any]:
        if self.lwd_hash_state is None:
            return {}
        return {"input_ids": self._lwd_hash_placeholder_ids[:num_tokens]}

    def publish_hash_forward_context(self, context: Any, num_tokens: int) -> None:
        if self.lwd_hash_state is None:
            return
        if num_tokens > self.max_num_tokens:
            raise ValueError("[LWD] hash model inputs exceed the fixed buffer")
        step_tokens = self._lwd_hash_step_tokens
        if step_tokens is None:
            self._lwd_hash_token_ids.zero_()
        elif step_tokens > num_tokens:
            raise ValueError("[LWD] hash real rows exceed model input rows")
        context.input_ids = self._lwd_hash_token_ids[:num_tokens]
        context.lwd_hash_expert_ids = self._lwd_hash_experts[:num_tokens]
        context.lwd_hash_prompt_mask = self._lwd_hash_prompt_mask[:num_tokens]
