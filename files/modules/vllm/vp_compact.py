# New file in github.com/Alssndr0/qwen4-35b-a3b-spark-vllm (Apache-2.0), loaded by vLLM as vllm/vp_compact.py; see PATCHES.md.
"""Verification on the tokens that can matter. The LM head scores 248,320 tokens but only its best few hundred can be sampled when a request is
greedy or has a top_k of at most 256, and the drafter names only a handful of candidates per position. This module hands the engine's own
rejection sampler those tokens as the columns of a narrow array and writes the token ids back into its answer, so no kernel streams the
vocabulary. The noise of a column is that of its token: the answers are the full path's own, seeds included. Requests with logprobs, logits
processors, a thinking budget or a grammar keep the full path.

VP_COMPACT=1 turns it on (with VP_WEIGHTS: the head's screen finds the 256 tokens)."""
import os
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

TOPK = int(os.environ.get("VP_HEAD_K", "256"))  # the largest top_k served this way
EXTRA = 16  # columns for drafter candidates the head did not keep; the width stays a multiple of 16


@triton.jit(do_not_specialize=["rows"])
def _gather_kernel(
    ids_ptr, vals_ptr, req_ptr, pos_ptr, drafts_ptr, rows, cand_ptr, q_ptr, q_stride_0, q_stride_1,
    out_p_ptr, out_q_ptr, out_ids_ptr, out_drafts_ptr,
    TOPK: tl.constexpr, V: tl.constexpr, STEPS: tl.constexpr, K: tl.constexpr,
):
    r = tl.program_id(0)
    base = r.to(tl.int64) * V
    ids = tl.load(ids_ptr + r * TOPK + tl.arange(0, TOPK)).to(tl.int64)
    tl.store(out_p_ptr + base + tl.arange(0, TOPK), tl.load(vals_ptr + r * TOPK + tl.arange(0, TOPK)))
    tl.store(out_p_ptr + base + TOPK + tl.arange(0, V - TOPK), tl.full([V - TOPK], float("-inf"), tl.float32))
    tl.store(out_ids_ptr + base + tl.arange(0, TOPK), ids)
    tl.store(out_ids_ptr + base + TOPK + tl.arange(0, V - TOPK), tl.zeros([V - TOPK], tl.int64))
    if r == 0:
        tl.store(out_drafts_ptr, 0)
    step = tl.load(pos_ptr + r)
    after = tl.load(pos_ptr + r + 1, mask=r + 1 < rows, other=0)
    if (after != 0) & (step < STEPS):  # row r checks the draft in row r + 1
        slot = tl.load(req_ptr + r).to(tl.int64)
        k = tl.arange(0, K)
        cand = tl.load(cand_ptr + (slot * STEPS + step) * K + k)
        q = tl.load(q_ptr + slot * q_stride_0 + step * q_stride_1 + cand)
        # A copied draft fills all of its K entries with one token: only the first may count.
        first = tl.max(((cand[:, None] == cand[None, :]) & (k[None, :] < k[:, None])).to(tl.int32), axis=1) == 0
        hit = ids[:, None] == cand[None, :]
        inside = tl.max(hit.to(tl.int32), axis=0) == 1
        tl.store(out_ids_ptr + base + TOPK + k, cand)
        out_q = out_q_ptr + (slot * STEPS + step) * V
        tl.store(out_q + tl.arange(0, TOPK), tl.max(tl.where(hit, q[None, :], float("-inf")), axis=1))
        tl.store(out_q + TOPK + k, tl.where(first & (inside == 0), q, float("-inf")))
        token = tl.load(drafts_ptr + r + 1).to(tl.int64)
        in_ids, in_cand = (ids == token).to(tl.int32), ((cand == token) & first).to(tl.int32)
        col = tl.where(tl.max(in_cand, axis=0) == 1, TOPK + tl.argmax(in_cand, axis=0), -1)
        col = tl.where(tl.max(in_ids, axis=0) == 1, tl.argmax(in_ids, axis=0), col)
        tl.store(out_drafts_ptr + r + 1, tl.where(token >= 0, col, -1))
    elif r + 1 < rows:
        tl.store(out_drafts_ptr + r + 1, tl.where(after == 0, 0, -1))


@triton.jit
def _ids_kernel(sampled_ptr, stride, num_sampled_ptr, first_row_ptr, ids_ptr, V: tl.constexpr):
    req = tl.program_id(0)
    row = tl.load(first_row_ptr + req).to(tl.int64)
    for i in range(tl.load(num_sampled_ptr + req)):
        at = sampled_ptr + req * stride + i
        tl.store(at, tl.load(ids_ptr + (row + i) * V + tl.load(at)))


class Compact:
    on = os.environ.get("VP_COMPACT", "0") == "1"

    def __init__(self):
        self.want = False  # the next head product is this batch's sampling and needs no full logits
        self.ids = self.vals = None  # [rows, tokens kept], left by the head
        self.source = self.cache = None

    @staticmethod
    def plain(sampling_params, processed: bool) -> bool:
        """Whether a request's tokens always come from its TOPK best logits, unprocessed."""
        return not processed and (sampling_params.temperature == 0.0 or 0 < sampling_params.top_k <= TOPK)

    def fits(self, runner, batch, grammar_output) -> None:
        self.ids = self.vals = None
        s, r = runner.sampler, runner.rejection_sampler
        self.want = bool(
            self.on and r is not None and grammar_output is None and batch.num_draft_tokens > 0 and batch.num_reqs > 0
            and runner.masked_token_ids is None and runner.batch_sharder is None
            and r.watermark_key is None and r.synthetic_conditional_rates is None and r.fly_window_size == 0
            and not r.enable_adaptive_verification and not s.compute_nans and not s.return_sampling_mask and s.trace_replay_state is None
            and s.vp_plain[batch.idx_mapping_np].all() and s.get_logprobs_dims(batch.idx_mapping_np) is None
            and runner.speculator.draft_logits is not None and runner.speculator.draft_logits.row_mapping is None
        )
        self.source = getattr(runner.speculator, "candidate_sampler", None)
        self.want = self.want and self.source is not None and self.source.top_k <= EXTRA

    def verify(self, r, batch, draft_logits, draft_sampled, pos):
        """RejectionSampler._verify for one batch; r is the RejectionSampler. Returns sampled [reqs, steps + 1] and num_sampled [reqs]."""
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

        ids, vals, self.ids, self.vals = self.ids, self.vals, None, None
        (rows, kept), q, cand = ids.shape, draft_logits.values, self.source.cached_candidate_ids
        V = kept + EXTRA
        steps, k = cand.shape[1], cand.shape[2]
        if self.cache is None or self.cache.values.shape[2] != V:
            self.cache = SimpleNamespace(values=torch.full((q.shape[0], steps, V), float("-inf"), device=q.device), row_mapping=None)
        logits = vals.new_empty(rows, V)
        table = cand.new_empty(rows, V)
        drafts = draft_sampled.new_empty(rows)
        _gather_kernel[(rows,)](
            ids, vals, batch.expanded_idx_mapping, batch.expanded_local_pos, draft_sampled, rows, cand, q, q.stride(0), q.stride(1),
            logits, self.cache.values, table, drafts, TOPK=kept, V=V, STEPS=steps, K=k, num_warps=4,
        )
        states, at, at_np = r.sampler.sampling_states, batch.expanded_idx_mapping, batch.idx_mapping_np
        states.apply_temperature(logits, at, at_np)
        states.apply_min_p(logits, at, at_np)
        logits = states.apply_top_k_top_p(logits, at, at_np)
        sampled, num_sampled = rejection_sample(
            logits, self.cache, drafts, batch.cu_num_logits, pos, batch.idx_mapping, at, batch.expanded_local_pos,
            states.temperature.gpu, states.seeds.gpu, r.num_speculative_steps, None,
            use_fp64=r.sampler.use_fp64_gumbel, use_block_verification=r.use_block_verification,
            skip_masked_vocab_blocks=False, column_ids=table,
        )
        _ids_kernel[(batch.num_reqs,)](sampled, sampled.stride(0), num_sampled, batch.cu_num_logits, table, V=V, num_warps=1)
        return sampled, num_sampled


COMPACT = Compact()
