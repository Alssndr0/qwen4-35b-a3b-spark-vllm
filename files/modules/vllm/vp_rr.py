# New file in github.com/Alssndr0/qwen4-35b-a3b-spark-vllm (Apache-2.0), loaded by vLLM as vllm/vp_rr.py; see PATCHES.md.
# [VP-RR] (campaign 2, DECISIONS 2026-12-09 RR): reply reuse.
# An agent client sends the model's own reply back in the next turn (verified token for token, scripts/rr_probe.py).
# In align mode the RecoverSSM commit already writes the recurrent state at each block boundary a speculative window
# crosses (block size 1,344). With VP_RR=1 every commit also writes the state at the largest UNIT-multiple position
# (default 64, the prefix-cache hash grid) the window crosses, into the request's spare state block one column past the
# block that holds its final state (the scheduler keeps one such spare per request under VP_RR). When the request
# finishes, the scheduler registers that block, and the attention groups' partial blocks, under the prefix-cache hash
# at that position, so the next turn resumes there instead of at the previous prompt's end.
#
# Same folds as the stock boundary state: the GDN state at the position is the commit kernel's own fma chain over the
# window's first n records (BOUNDARY launch with these indices), the short-conv window is the same slice the stock
# boundary copy takes. Writes go to a block no reader uses until the scheduler publishes it.
import os

from vllm.triton_utils import tl, triton

ON = os.environ.get("VP_RR", "0") == "1"
UNIT = int(os.environ.get("VP_RR_UNIT", "64") or 64)
# [VP-RR2] two spare blocks used by the grid index parity, so the next grid crossing (an in-flight window past the
# stop) writes the other one: the scheduler then needs no margin rule against it, only against block boundaries.
SPARES = int(os.environ.get("VP_RR_SPARES", "1") or 1)


@triton.heuristics({"HAS_REQUEST_INDICES": lambda args: args["request_indices_ptr"] is not None})
@triton.jit
def rr_plan_kernel(
    num_accepted_ptr,
    request_indices_ptr,
    state_indices_ptr,
    query_start_loc_ptr,
    block_table_ptr,
    num_computed_ptr,
    rr_idx_ptr,
    rr_len_ptr,
    null_block_id,
    mamba_block_size,
    block_table_width,
    stride_num_accepted,
    stride_request_indices,
    stride_state_indices,
    stride_query_start_loc,
    stride_block_table_row,
    stride_block_table_col,
    stride_num_computed,
    UNIT_: tl.constexpr,
    SPARES_: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    HAS_REQUEST_INDICES: tl.constexpr,
):
    # Mirrors prepare_commit_plan_kernel's reads (same commit length, same request row).
    spec_idx = tl.program_id(0)
    src = tl.load(state_indices_ptr + spec_idx * stride_state_indices).to(tl.int64)
    request_idx = spec_idx
    if HAS_REQUEST_INDICES:
        request_idx = tl.load(request_indices_ptr + spec_idx * stride_request_indices).to(tl.int64)
    num_accepted = tl.load(num_accepted_ptr + request_idx * stride_num_accepted).to(tl.int32)
    bos = tl.load(query_start_loc_ptr + spec_idx * stride_query_start_loc).to(tl.int64)
    eos = tl.load(query_start_loc_ptr + (spec_idx + 1) * stride_query_start_loc).to(tl.int64)
    query_len = (eos - bos).to(tl.int32)
    commit_len = tl.minimum(tl.maximum(num_accepted, 0), query_len)
    commit_len = tl.minimum(commit_len, SPEC_QUERY_LEN)
    num_computed = tl.load(num_computed_ptr + request_idx * stride_num_computed).to(tl.int32)
    end = num_computed + commit_len
    pos = (end // UNIT_) * UNIT_
    col = tl.maximum(end - 1, 0) // mamba_block_size + 1
    if SPARES_ == 2:
        col = col + (pos // UNIT_) % 2
    ok = (src > null_block_id) & (commit_len > 0) & (pos > num_computed) & ((pos % mamba_block_size) != 0)
    ok = ok & (col < block_table_width)
    dst = tl.load(
        block_table_ptr + request_idx * stride_block_table_row + col * stride_block_table_col,
        mask=ok,
        other=null_block_id,
    ).to(tl.int64)
    ok = ok & (dst > null_block_id)
    tl.store(rr_idx_ptr + spec_idx, tl.where(ok, dst, null_block_id))
    tl.store(rr_len_ptr + spec_idx, tl.where(ok, pos - num_computed, 0))


@triton.jit
def rr_conv_kernel(
    conv_state_ref_ptr,
    conv_state_base_addrs_ptr,
    conv_state_block_strides_ptr,
    conv_state_dim_strides_ptr,
    conv_state_token_strides_ptr,
    state_indices_ptr,
    rr_idx_ptr,
    rr_len_ptr,
    null_block_id,
    conv_dim,
    conv_history_len,
    stride_state_indices,
    BLOCK_D: tl.constexpr,
    BLOCK_HISTORY: tl.constexpr,
):
    # The stock compaction's boundary copy (compact_conv_state_kernel, ALIGN_MODE) with the RR position. Runs before
    # the compaction, which may move the window in place inside the source block.
    pid_d = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_l = tl.program_id(2)
    src = tl.load(state_indices_ptr + pid_b * stride_state_indices).to(tl.int64)
    if src <= null_block_id:
        return
    dst = tl.load(rr_idx_ptr + pid_b).to(tl.int64)
    if dst <= null_block_id:
        return
    n = tl.load(rr_len_ptr + pid_b)
    base_addr = tl.load(conv_state_base_addrs_ptr + pid_l)
    block_stride = tl.load(conv_state_block_strides_ptr + pid_l)
    dim_stride = tl.load(conv_state_dim_strides_ptr + pid_l)
    token_stride = tl.load(conv_state_token_strides_ptr + pid_l)
    conv_state_ptr = base_addr.to(tl.pointer_type(conv_state_ref_ptr.dtype.element_ty))
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_h = tl.arange(0, BLOCK_HISTORY)
    mask = (offs_d[:, None] < conv_dim) & (offs_h[None, :] < conv_history_len)
    vals = tl.load(
        conv_state_ptr + src * block_stride + offs_d[:, None] * dim_stride + (n - 1 + offs_h[None, :]) * token_stride,
        mask=mask,
    )
    tl.store(
        conv_state_ptr + dst * block_stride + offs_d[:, None] * dim_stride + offs_h[None, :] * token_stride,
        vals,
        mask=mask,
    )


def plan(rr_idx, rr_len, num_accepted_tokens, request_indices, state_indices, query_start_loc, block_table,
         num_computed_tokens, mamba_block_size, null_block_id, spec_query_len):
    batch = state_indices.shape[0]
    bt = block_table.stride()
    rr_plan_kernel[(batch,)](
        num_accepted_tokens,
        request_indices,
        state_indices,
        query_start_loc,
        block_table,
        num_computed_tokens,
        rr_idx,
        rr_len,
        null_block_id,
        mamba_block_size,
        block_table.shape[1],
        num_accepted_tokens.stride(0),
        request_indices.stride(0) if request_indices is not None else 0,
        state_indices.stride(0),
        query_start_loc.stride(0),
        bt[0],
        bt[1],
        num_computed_tokens.stride(0),
        UNIT_=UNIT,
        SPARES_=SPARES,
        SPEC_QUERY_LEN=spec_query_len,
        num_warps=1,
    )


def conv(conv_ref, base, bstride, dstride, tstride, state_indices, rr_idx, rr_len, null_block_id, conv_dim, hist,
         num_layers):
    batch = state_indices.shape[0]
    rr_conv_kernel[(triton.cdiv(conv_dim, 256), batch, num_layers)](
        conv_ref,
        base,
        bstride,
        dstride,
        tstride,
        state_indices,
        rr_idx,
        rr_len,
        null_block_id,
        conv_dim,
        hist,
        state_indices.stride(0),
        BLOCK_D=256,
        BLOCK_HISTORY=triton.next_power_of_2(hist),
        num_warps=4,
    )
