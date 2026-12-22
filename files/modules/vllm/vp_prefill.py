# New file in github.com/Alssndr0/qwen4-35b-a3b-spark-vllm (Apache-2.0), loaded by vLLM as vllm/vp_prefill.py; see PATCHES.md.
"""Prompt processing (calls of hundreds of rows and more): the weighted sum of the experts' rows runs inside the hyper-connection combine, its
only reader, instead of writing the sum to memory and reading it back. Bit for bit the engine's result. A decode step never comes here."""
import torch
import triton
import triton.language as tl


@triton.jit
def _combine_kernel(ROWS, TW, BLK, RES, INJ, SHARED, GATE, OUT, RRMS, SB, SR, SI, SS, SO, HC_DIM: tl.constexpr, HC: tl.constexpr,
                    EPS: tl.constexpr, B: tl.constexpr, TOPK: tl.constexpr):
    """One program per row: the block's output (TOPK > 0: the experts' weighted sum, as moe_fused_mul_sum), plus the gated shared expert, times
    the injection, onto the HC streams, and each stream's 1/rms. The engine's combine bit for bit."""
    T: tl.constexpr = HC_DIM // B
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, T)[:, None] * B + tl.arange(0, B)[None, :]
    hc = tl.arange(0, HC)
    if TOPK > 0:
        acc = tl.zeros([T, B], dtype=tl.float32)
        for k in tl.static_range(TOPK):
            acc += tl.load(ROWS + (row * TOPK + k) * HC_DIM + offs).to(tl.float32) * tl.load(TW + row * TOPK + k).to(tl.float32)
        block = acc.to(tl.bfloat16)
    else:
        block = tl.load(BLK + row * SB + offs)
    if SHARED is not None:
        shared = tl.load(SHARED + row * SS + offs)
        block = block.to(tl.float32) + tl.sigmoid(tl.load(GATE + row).to(tl.float32)) * shared.to(tl.float32)
    if INJ is not None:
        inj = 2.0 * tl.sigmoid(tl.load(INJ + row * SI + hc).to(tl.float32) / HC)
    for j in tl.static_range(HC):
        o = j * HC_DIM + offs
        bs = block
        if INJ is not None:
            bs = block.to(tl.float32) * tl.sum(tl.where(hc == j, inj, 0.0))
        out = (tl.load(RES + row * SR + o).to(tl.float32) + bs.to(tl.float32)).to(tl.bfloat16)
        tl.store(OUT + row * SO + o, out)
        out = out.to(tl.float32)
        r = tl.rsqrt(tl.sum(tl.sum(out * out, axis=1), axis=0) / HC_DIM + EPS)
        tl.store(RRMS + row * HC + j, r)


def combine(residual, block_output, injection, eps, hc, rows=None, topk_w=None):
    """rows, topk_w: the experts' rows whose weighted sum block_output.routed stands for (never written there)."""
    from vllm.models.qwen4_exp.nvidia.ops.hc import _split_block_output

    block, shared, gate, s_shared = _split_block_output(block_output)
    n, dim = residual.shape
    d = dim // hc
    assert block.shape == (n, d) and residual.stride(1) == 1 and block.stride(1) == 1 and d % 512 == 0
    assert injection is None or (injection.shape == (n, hc) and injection.stride(1) == 1)
    assert rows is None or (rows.shape == (n * topk_w.shape[1], d) and rows.is_contiguous() and topk_w.is_contiguous())
    out = residual.new_empty(residual.shape)
    rrms = torch.empty(n, hc, dtype=torch.float32, device=residual.device)
    _combine_kernel[(n,)](rows, topk_w, block, residual, injection, shared, gate, out, rrms, block.stride(0), residual.stride(0),
                          injection.stride(0) if injection is not None else 0, s_shared, out.stride(0), HC_DIM=d, HC=hc, EPS=eps, B=512,
                          TOPK=0 if rows is None else topk_w.shape[1], num_warps=4)
    return out, rrms
