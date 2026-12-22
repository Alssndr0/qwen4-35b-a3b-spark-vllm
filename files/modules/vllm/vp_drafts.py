# SPDX-License-Identifier: Apache-2.0
# Part of github.com/Alssndr0/qwen4-35b-a3b-spark-vllm (see PATCHES.md, Copy drafts and confidence cutoff).
"""Two decisions on the DFlash2 drafts, taken on the GPU between the drafter and the next verification.

Copy drafts (VP_COPY_MIN=m, 0 = off). Agents repeat text they have already seen: file contents, paths, earlier code.
When the last m or more tokens of a request occurred earlier in its own prompt or output, the tokens that followed
them (longest match, then the most recent) can replace the drafter's K drafts. They do when they are expected to have
more of them accepted: two small logistic models, fitted on randomised steps, predict each position's acceptance from
the match length and from the drafter's own score table, along the copy's tokens and along the drafter's best path.
The history is the engine's own token row of the request (RequestState.all_token_ids), which already holds this step's
tokens; nothing is kept across requests.

Confidence cutoff (VP_CUT_TAU=t, 0 = off; "0.1,4:0.15" = 0.15 from 4 running requests). A draft is worth verifying only
while the chance that everything before it is accepted stays high: every verified row brings its own experts to read
from memory. A logistic model fitted on logged steps predicts each draft's acceptance; the drafts from the first
position where the running product falls below t are withdrawn (token -1). mask_rows() then marks their rows as padding,
so the expert kernels skip them, and feeds token 0 in their place; restore_rows() puts the -1 back before the sampler
reads the drafts. Shapes and graphs stay the same. Each request of a batch has its own cut, copies included.

Both are exact. Verification is rejection sampling against the proposal in the draft-logit cache, for any proposal
that does not look at the token it proposes. A copy is a point mass; whether it is used depends on committed tokens
and on the drafter's whole score table, never on the drafts it sampled, and its cache rows are rewritten to say so.
Position i is withdrawn on the distributions of positions 0..i and the drafts before i, never on draft i itself; the
engine treats a -1 draft as the end of the block and samples that row from the full target distribution, as it does
after a fully accepted block. Temperature 0 compares tokens only.

VP_DRAFTS_LIVE=<json file> (measurements only) is re-read every 0.25 s: {"copy_min": m, "cut_tau": t or "0.1,4:0.15"}."""
import json
import os
import time

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

log = init_logger("vllm.vp_drafts")

MAXM = 32  # matches are compared up to this many tokens
_BLOCK = 1024  # history positions per match program
_SHIFT = 24  # a score is (match length << 24) + end position
# Log-odds that a draft is accepted, given that the ones before it were (fitted on logged steps of agent sessions and
# of text written from scratch, temperature 0 and 1).
# Copy: 1, ln(match length), log-odds of the drafter's probability of the copy's token, 1 after the first position,
#   1 if the token is among the candidates.
COPY_FIT = (1.4485, 0.8206, 0.4552, 0.7948, -1.9569)
# Drafter, along its most likely path (to compare with a copy): 1, log-odds of the best candidate's probability, 1 after
#   the first position, the position.
PATH_FIT = (-0.6119, 0.7542, 0.0119, 0.0571)
MARGIN = 0.3  # expected tokens a copy must be ahead by
# Drafter, along the drafts it drew (the cutoff). At the cut point: as PATH_FIT. Before it, where the draft is known:
#   1, log-odds of the best candidate's probability, log-odds of the drawn draft's, 1 after the first position, the position.
CUT_FIT = (-0.3341, 0.7134, -0.0662, 0.0078)
DRAWN_FIT = (-0.0327, 0.2536, 0.4312, -0.0672, -0.0041)


@triton.jit(do_not_specialize=["hist_stride", "out_stride", "min_match"])
def _match_kernel(
    idx_mapping_ptr,
    num_sampled_ptr,
    total_len_ptr,
    hist_ptr,
    hist_stride,
    out_ptr,
    out_stride,
    min_match,
    MAXM: tl.constexpr,
    BLOCK: tl.constexpr,
    SHIFT: tl.constexpr,
):
    """Best earlier occurrence of each request's suffix within one block of end positions, 0 if none."""
    req = tl.program_id(0)
    chunk = tl.program_id(1)
    out = out_ptr + req * out_stride + chunk
    slot = tl.load(idx_mapping_ptr + req)
    num_sampled = tl.load(num_sampled_ptr + req)
    if (slot < 0) | (num_sampled <= 0):
        tl.store(out, 0)
        return
    n = tl.load(total_len_ptr + slot)
    end = chunk * BLOCK + tl.arange(0, BLOCK)
    if chunk * BLOCK >= n:
        tl.store(out, 0)
        return
    row = hist_ptr + slot.to(tl.int64) * hist_stride
    ok = end < n
    length = tl.zeros([BLOCK], dtype=tl.int32)
    for k in range(MAXM):
        want = tl.load(row + (n - 1 - k), mask=n - 1 - k >= 0, other=-2)
        have = tl.load(row + (end - 1 - k), mask=ok & (end - 1 - k >= 0), other=-1)
        ok = ok & (have == want)
        length += ok.to(tl.int32)
    score = tl.where(length >= min_match, (length << SHIFT) + end, 0)
    tl.store(out, tl.max(score, axis=0))


@triton.jit
def _softmax(x):
    e = tl.exp(x - tl.max(x, axis=0))
    return e / tl.sum(e, axis=0)


@triton.jit
def _log_odds(p):
    p = tl.minimum(tl.maximum(p, 1e-3), 0.999)
    return tl.log(p / (1.0 - p))


@triton.jit(do_not_specialize=["hist_stride", "score_stride", "num_chunks", "vocab_size", "tau"])
def _policy_kernel(
    idx_mapping_ptr,
    total_len_ptr,
    hist_ptr,
    hist_stride,
    score_ptr,
    score_stride,
    num_chunks,
    drafts_ptr,
    drafts_stride,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    cand_ptr,
    edges_ptr,
    drawn_ptr,
    temperature_ptr,
    vocab_size,
    tau,
    COPY: tl.constexpr,
    PATH: tl.constexpr,
    CUT: tl.constexpr,
    DRAWN: tl.constexpr,
    MARGIN: tl.constexpr,
    K: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SHIFT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per request: its copy instead of the drafts if that should be accepted further, then the cut of what is left."""
    req = tl.program_id(0)
    best = tl.zeros((), tl.int32)
    for c in range(0, num_chunks, BLOCK):
        cols = c + tl.arange(0, BLOCK)
        scores = tl.load(score_ptr + req * score_stride + cols, mask=cols < num_chunks, other=0)
        best = tl.maximum(best, tl.max(scores, axis=0))
    slot = tl.load(idx_mapping_ptr + req).to(tl.int64)
    drafts = drafts_ptr + req * drafts_stride
    temperature = tl.load(temperature_ptr + slot)
    temperature = tl.where(temperature > 0.0, temperature, 1.0)
    k = tl.arange(0, BLOCK_K)
    k_mask = k < TOP_K

    row = hist_ptr + slot * hist_stride
    end = best & ((1 << SHIFT) - 1)
    # A copy that reaches the end of the history goes on with its own tokens: the history repeats with this period.
    period = tl.where(best > 0, tl.load(total_len_ptr + slot) - end, 1)
    copy = best > 0
    if copy:
        for i in range(K):
            token = tl.load(row + end + i % period)
            copy = copy & (token >= 0) & (token < vocab_size)
    copy_rows = tl.zeros((), tl.int32)
    if copy:
        # edges[req, i, p, k]: the drafter's score of candidate k at position i after candidate p at i - 1 (p = 0 at i = 0)
        edges = edges_ptr + req * K * TOP_K * TOP_K
        match_term = COPY[0] + COPY[1] * tl.log(tl.maximum(best >> SHIFT, 1).to(tl.float32))
        gain = tl.zeros((), tl.float32)
        copy_alive = tl.full((), 1.0, tl.float32)
        path_alive = tl.full((), 1.0, tl.float32)
        copy_prev = tl.zeros((), tl.int32)
        path_prev = tl.zeros((), tl.int32)
        known = tl.full((), 1.0, tl.float32)  # 0 once a copied token is not a candidate: there is no row after it
        for i in range(K):
            later = 1.0 if i > 0 else 0.0
            p = _softmax(tl.load(edges + (i * TOP_K + path_prev) * TOP_K + k, mask=k_mask, other=float("-inf")) / temperature)
            path_prev = tl.argmax(p, axis=0).to(tl.int32)
            path_alive *= tl.sigmoid(PATH[0] + PATH[1] * _log_odds(tl.max(p, axis=0)) + PATH[2] * later + PATH[3] * i)
            p = _softmax(tl.load(edges + (i * TOP_K + copy_prev) * TOP_K + k, mask=k_mask, other=float("-inf")) / temperature)
            ids = tl.load(cand_ptr + (slot * K + i) * TOP_K + k, mask=k_mask, other=-1)
            hit = (ids == tl.load(row + end + i % period).to(tl.int64)) & k_mask
            copy_prev = tl.argmax(hit.to(tl.int32), axis=0).to(tl.int32)
            prob = tl.sum(tl.where(hit, p, 0.0), axis=0)
            known = tl.where(prob > 0.0, known, 0.0)
            copy_alive *= tl.sigmoid(match_term + COPY[2] * _log_odds(prob * known) + COPY[3] * later + COPY[4] * known)
            gain += copy_alive - path_alive
            copy_rows += (copy_alive >= tau).to(tl.int32)  # copy_alive never grows
        copy = gain > MARGIN

    if copy:
        for i in range(K):
            token = tl.load(row + end + i % period).to(tl.int64)
            tl.store(drafts + i, tl.where(i < copy_rows, token, -1))
            cand = cand_ptr + (slot * K + i) * TOP_K + k
            logits = draft_logits_ptr + slot * draft_logits_stride_0 + i * draft_logits_stride_1
            old = tl.load(cand, mask=k_mask, other=0)
            tl.store(logits + old, tl.where(old == token, 0.0, float("-inf")), mask=k_mask)
            tl.store(logits + token, 0.0)
            # The drafter's next write clears the cached ids' logits, so every one of them may name the same token.
            tl.store(cand, token, mask=k_mask)
    else:
        before = tl.full((), 1.0, tl.float32)  # acceptance of every draft before i, each one known
        kept = tl.full((), 1, tl.int32)
        for i in range(K):
            later = 1.0 if i > 0 else 0.0
            p = _softmax(tl.load(drawn_ptr + (req * K + i) * TOP_K + k, mask=k_mask, other=float("-inf")) / temperature)
            top = _log_odds(tl.max(p, axis=0))
            here = tl.sigmoid(CUT[0] + CUT[1] * top + CUT[2] * later + CUT[3] * i)
            kept = kept & (before * here >= tau).to(tl.int32)
            draft = tl.load(drafts + i)
            if kept == 0:
                tl.store(drafts + i, -1)
            ids = tl.load(cand_ptr + (slot * K + i) * TOP_K + k, mask=k_mask, other=-1)
            own = _log_odds(tl.sum(tl.where((ids == draft) & k_mask, p, 0.0), axis=0))
            before *= tl.sigmoid(DRAWN[0] + DRAWN[1] * top + DRAWN[2] * own + DRAWN[3] * later + DRAWN[4] * i)


def _parse_tau(text) -> list[tuple[int, float]]:
    """"0.1,4:0.15" -> [(4, 0.15), (1, 0.1)]: the first entry whose request count is reached applies."""
    out = []
    for part in str(text or "0").split(","):
        n, _, t = part.strip().rpartition(":")
        out.append((int(n or 1), float(t)))
    return sorted(out, reverse=True)


class DraftPolicy:
    @staticmethod
    def wanted() -> bool:
        e = os.environ.get
        return int(e("VP_COPY_MIN", "0")) > 0 or any(t > 0 for _, t in _parse_tau(e("VP_CUT_TAU"))) or bool(e("VP_DRAFTS_LIVE"))

    def __init__(self, max_num_reqs: int, max_model_len: int, num_steps: int, max_num_tokens: int, device: torch.device):
        self.copy_min = int(os.environ.get("VP_COPY_MIN", "0"))
        self.cut_tau = _parse_tau(os.environ.get("VP_CUT_TAU"))
        self.live = os.environ.get("VP_DRAFTS_LIVE", "")
        self.max_model_len = max_model_len
        self.scores = torch.zeros((max_num_reqs, triton.cdiv(max_model_len, _BLOCK)), dtype=torch.int32, device=device)
        self.withdrawn = torch.zeros(max_num_tokens, dtype=torch.bool, device=device)
        self._masked = 0
        self._next_poll, self._mtime = 0.0, None
        log.info("copy drafts from %d matching tokens, confidence cutoff %s%s", self.copy_min, self.cut_tau,
                 f", live {self.live}" if self.live else "")

    def _poll(self) -> None:
        now = time.monotonic()
        if now < self._next_poll:
            return
        self._next_poll = now + 0.25
        try:
            m = os.stat(self.live).st_mtime_ns
            if m == self._mtime:
                return
            with open(self.live) as f:
                cfg = json.load(f)
            self._mtime = m
            self.copy_min = int(cfg.get("copy_min", self.copy_min))
            if "cut_tau" in cfg:
                self.cut_tau = _parse_tau(cfg["cut_tau"])
        except (OSError, ValueError):
            return

    def apply(self, input_batch, num_sampled, req_states, drafts, speculator) -> None:
        """After propose(): drafts [num_reqs, K] and the draft-logit cache are changed in place."""
        if self.live:
            self._poll()
        num_reqs = input_batch.num_reqs
        tau = next((t for n, t in self.cut_tau if num_reqs >= n), 0.0)
        if self.copy_min <= 0 and tau <= 0:
            return
        max_len = min(int(input_batch.seq_lens_cpu_upper_bound[:num_reqs].max()) + 1, self.max_model_len)
        choose_drafts(input_batch.idx_mapping, num_sampled, req_states.total_len.gpu, req_states.all_token_ids.gpu, max_len,
                      drafts, speculator.draft_logits, speculator.candidate_sampler, speculator.candidate_edges,
                      speculator.temperature, self.scores, req_states.vocab_size, self.copy_min, tau)

    def mask_rows(self, input_ids: torch.Tensor, is_padding: torch.Tensor | None) -> None:
        """Before a forward: withdrawn drafts (-1) become token 0, and padding to the expert layers (is_padding, None for
        a batch with prompt rows: there they are computed and ignored)."""
        self._masked = input_ids.shape[0]
        withdrawn = torch.lt(input_ids, 0, out=self.withdrawn[: self._masked])
        if is_padding is not None:
            is_padding.copy_(withdrawn)
        input_ids.clamp_(min=0)

    def restore_rows(self, input_ids: torch.Tensor) -> None:
        """After the forward: the sampler must see -1, or it would take the stand-in token 0 for a draft."""
        if self._masked:
            input_ids[: self._masked].masked_fill_(self.withdrawn[: self._masked], -1)
            self._masked = 0


def choose_drafts(idx_mapping, num_sampled, total_len, history, max_len, drafts, draft_logits, sampler, edges, temperature,
                  scores, vocab_size, min_match, tau, copy_fit=COPY_FIT, path_fit=PATH_FIT, cut_fit=CUT_FIT,
                  drawn_fit=DRAWN_FIT, margin=MARGIN) -> None:
    assert draft_logits is not None and draft_logits.row_mapping is None, "needs draft_sample_method probabilistic"
    num_reqs, steps = drafts.shape
    top_k, values = sampler.top_k, draft_logits.values
    num_chunks = 0
    if min_match > 0:
        num_chunks = min(triton.cdiv(max_len + 1, _BLOCK), scores.shape[1])
        _match_kernel[(num_reqs, num_chunks)](
            idx_mapping, num_sampled, total_len, history, history.stride(0), scores, scores.stride(0), min_match,
            MAXM=MAXM, BLOCK=_BLOCK, SHIFT=_SHIFT, num_warps=4,
        )
    _policy_kernel[(num_reqs,)](
        idx_mapping, total_len, history, history.stride(0), scores, scores.stride(0), num_chunks, drafts,
        drafts.stride(0), values, values.stride(0), values.stride(1), sampler.cached_candidate_ids, edges, sampler.policy_scores,
        temperature, vocab_size, tau, COPY=copy_fit, PATH=path_fit, CUT=cut_fit, DRAWN=drawn_fit, MARGIN=margin,
        K=steps, TOP_K=top_k, BLOCK_K=triton.next_power_of_2(top_k), SHIFT=_SHIFT, BLOCK=64, num_warps=1,
    )
