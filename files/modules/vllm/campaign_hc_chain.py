# New file in github.com/Alssndr0/qwen4-35b-a3b-spark-vllm (Apache-2.0), loaded by vLLM as vllm/campaign_hc_chain.py; see PATCHES.md.
"""(hd1-v2 = hd1-v1 + VP_HD1_MAXM: calls above it keep today's path; DECISIONS HD1b.)
hd1-v1 (campaign 2, DECISIONS HD1): the hyper-connection chain of a combine mixer on its INT8 copies, for decode
and verify batches (<= 128 rows), in two kernels instead of four.

Today (vp-w8dense): INT8 down+inject GEMV / GEMM (272 x 8192, 9-27 CTAs) -> hc_silu -> INT8 up GEMV (8192 x 256)
-> hc_gate_mix.
K1 (down): grid (column blocks of BN, KS k-splits). Each CTA stores its fp32 partial dot; a ticket per column block
  (acq_rel atomic); the last CTA sums the KS partials in split order, applies the row scale, rounds to BF16 (the value
  the INT8 linear returns: lowrank + injection + pad), stores it, stores hc_silu of the lowrank columns from that BF16
  value, and resets the ticket. Optionally each CTA prefetches its share of the up weight into L2.
K2 (up): grid (hidden / BJ): INT8 up dot of the SiLU output, x row scale, BF16 (as the up GEMV stores the gate),
  sigmoid, gated mean over the HC streams in stream order (as hc_gate_mix), BF16.
Every rounding point of today's chain is kept; only the down projection's fp32 summation order changes (split-K).
Deterministic run to run (fixed reduction order)."""
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _prefetch_l2(ptrs):
    tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.u32 $0, 0;", "=r,l", [ptrs], dtype=tl.int32,
                              is_pure=False, pack=1)


@triton.jit
def _hd1_down_kernel(X, Q, S, D, T, P, CNT, QU, M, SX, NUP,
                     K: tl.constexpr, N: tl.constexpr, NPAD: tl.constexpr, LOWRANK: tl.constexpr, HC: tl.constexpr,
                     BN: tl.constexpr, KS: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr, PF: tl.constexpr,
                     PF_ROWS: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    KR: tl.constexpr = K // KS
    cols = pid_n * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, KR, BK):
        ks = pid_s * KR + k0 + tl.arange(0, BK)
        w = tl.load(Q + cols[None, :].to(tl.int64) * K + ks[:, None], cols[None, :] < N, other=0)
        x = tl.load(X + rows[:, None] * SX + ks[None, :], rows[:, None] < M, other=0)
        acc += tl.dot(x, w.to(x.dtype))
    tl.store(P + (pid_s * MP + rows[:, None]) * NPAD + cols[None, :], acc)
    if PF:
        # this CTA's share of the up weight (NUP rows of LOWRANK INT8 bytes), 128-byte lines, into L2
        c = pid_s * tl.num_programs(0) + pid_n
        prow = tl.minimum(c * PF_ROWS + tl.arange(0, PF_ROWS), NUP - 1)
        offs_l = tl.arange(0, LOWRANK // 128) * 128
        _prefetch_l2(QU + prow[:, None].to(tl.int64) * LOWRANK + offs_l[None, :])
    tl.debug_barrier()
    ticket = tl.atomic_add(CNT + pid_n, 1, sem="acq_rel", scope="gpu")
    if ticket == KS - 1:
        tl.debug_barrier()
        tot = tl.zeros((MP, BN), tl.float32)
        for si in tl.static_range(KS):
            tot += tl.load(P + (si * MP + rows[:, None]) * NPAD + cols[None, :], cache_modifier=".cg")
        s = tl.load(S + cols, cols < N, other=0.0)
        d = (tot * s[None, :]).to(D.dtype.element_ty)
        mrow = rows[:, None] < M
        tl.store(D + rows[:, None] * N + cols[None, :], d, mrow & (cols[None, :] < N))
        xf = d.to(tl.float32) / HC
        y = xf * tl.sigmoid(xf)
        tl.store(T + rows[:, None] * LOWRANK + cols[None, :], y.to(T.dtype.element_ty),
                 mrow & (cols[None, :] < LOWRANK))
        tl.store(CNT + pid_n, 0)


@triton.jit
def _hd1_up_kernel(T, QU, SU, XN, OUT, M, SXN, SOUT,
                   HS: tl.constexpr, HC: tl.constexpr, R: tl.constexpr, BJ: tl.constexpr, MP: tl.constexpr):
    jb = tl.program_id(0)
    rows = tl.arange(0, MP)
    mrow = rows[:, None] < M
    r = tl.arange(0, R)
    t = tl.load(T + rows[:, None] * R + r[None, :], mrow, other=0)
    j = jb * BJ + tl.arange(0, BJ)
    o = tl.zeros((MP, BJ), tl.float32)
    for g in tl.static_range(HC):
        gj = g * HS + j
        w = tl.load(QU + gj[None, :].to(tl.int64) * R + r[:, None])
        acc = tl.dot(t, w.to(t.dtype))
        su = tl.load(SU + gj)
        gate = (acc * su[None, :]).to(T.dtype.element_ty).to(tl.float32)
        x = tl.load(XN + rows[:, None] * SXN + gj[None, :], mrow, other=0.0).to(tl.float32)
        o += tl.sigmoid(gate) * x
    o /= HC
    tl.store(OUT + rows[:, None] * SOUT + j[None, :], o.to(OUT.dtype.element_ty), mrow)


MAX_M = int(os.environ.get("VP_HD1_MAXM", "128") or 128)  # hd1-v2 (HD1b): today's path above this
_BN = 32
_WS = {}


def _ws(device, ks, mp, npad):
    key = device.index if device.index is not None else torch.cuda.current_device()
    need = ks * mp * npad
    cur = _WS.get(key)
    if cur is None or cur[0].numel() < need or cur[1].numel() < npad // _BN:
        cur = (torch.empty(max(need, 16 * 128 * npad), dtype=torch.float32, device=device),
               torch.zeros(max(npad // _BN, 16), dtype=torch.int32, device=device))
        _WS[key] = cur
    return cur


def _mp(m):
    return max(16, 1 << (m - 1).bit_length())


# Launch per row bucket: (KS, BK, warps1, PF, BJ, warps2). Filled from kernels/bench_hd1_vllm.py (VP_HD1_TABLE).
BUCKETS = (16, 32, 64, 128)
TABLE = {16: (16, 128, 4, 1, 16, 4), 32: (16, 128, 4, 1, 16, 4), 64: (8, 128, 8, 1, 16, 8),
         128: (8, 128, 8, 1, 32, 8)}


def parse_table(raw):
    """'16:16,128,4,1,16,4;32:...' -> {bucket: (KS, BK, warps1, PF, BJ, warps2)}"""
    t = {}
    for part in filter(None, raw.split(";")):
        b, v = part.split(":")
        t[int(b)] = tuple(int(x) for x in v.split(","))
    return t


if os.environ.get("VP_HD1_TABLE"):
    TABLE.update(parse_table(os.environ["VP_HD1_TABLE"]))


def launch_for(m, table=None):
    table = table or TABLE
    for b in BUCKETS:
        if m <= b:
            return table[b]
    return None


def supported(xn, qd, qu, lowrank, hc):
    m = xn.shape[0]
    return (0 < m <= MAX_M and xn.dtype == torch.bfloat16 and xn.stride(-1) == 1 and qd.dtype == torch.int8
            and qu.dtype == torch.int8 and qd.shape[1] == xn.shape[1] and qu.shape[1] == lowrank
            and qd.shape[1] % 1024 == 0 and lowrank % 128 == 0 and qu.shape[0] % hc == 0)


def hd1_down(xn, qd, sd, qu, lowrank, hc, launch):
    """K1: (d [M, N] BF16 = the INT8 linear's output, t [M, lowrank] BF16 = hc_silu(d[:, :lowrank]))."""
    ks, bk, w1, pf = launch[0], launch[1], launch[2], launch[3]
    m, k = xn.shape
    n = qd.shape[0]
    mp = _mp(m)
    nb = triton.cdiv(n, _BN)
    npad = nb * _BN
    part, cnt = _ws(xn.device, ks, mp, npad)
    d = torch.empty((m, n), dtype=xn.dtype, device=xn.device)
    t = torch.empty((m, lowrank), dtype=xn.dtype, device=xn.device)
    nup = qu.shape[0]
    pf_rows = triton.next_power_of_2(triton.cdiv(nup, nb * ks))
    _hd1_down_kernel[(nb, ks)](xn, qd, sd, d, t, part, cnt, qu, m, xn.stride(0), nup,
                               K=k, N=n, NPAD=npad, LOWRANK=lowrank, HC=hc, BN=_BN, KS=ks, BK=min(bk, k // ks),
                               MP=mp, PF=pf, PF_ROWS=pf_rows, num_warps=w1)
    return d, t


def hd1_up(t, xn, qu, su, hc, launch):
    """K2: the gated mean [M, HS] BF16 of the INT8 up projection of t over the HC streams of xn."""
    bj, w2 = launch[4], launch[5]
    m, r = t.shape
    hs = qu.shape[0] // hc
    out = torch.empty((m, hs), dtype=xn.dtype, device=xn.device)
    _hd1_up_kernel[(hs // bj,)](t, qu, su, xn, out, m, xn.stride(0), out.stride(0), HS=hs, HC=hc, R=r, BJ=bj,
                                MP=_mp(m), num_warps=w2)
    return out
