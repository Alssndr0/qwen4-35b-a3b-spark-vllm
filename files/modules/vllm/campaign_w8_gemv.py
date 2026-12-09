# New file in github.com/Alssndr0/qwen4-35b-a3b-spark-vllm (Apache-2.0), loaded by vLLM as vllm/campaign_w8_gemv.py; see PATCHES.md.
"""(pf-w8 = vp-w8dense-v5 + prefill-chunk GEMM launches, bit-identical; vp-w8dense-v5 = v4 + the KT3 hc rows in the mid-row table.) Campaign patch w8gemv-v3 (= v2 + measured GEMM launches; qwen4-35b-spark, DECISIONS W8G / W8G2): decode-size INT8 W8A16 GEMV for the c3l3 serve's
per-output-channel INT8 dense layers. Weight: plain row-major INT8 [N, K] (q = round(w / s), s = row absmax / 127),
scale s as BF16-rounded fp32 [N] (the value GPTQ-Marlin's channelwise scale holds). INT8 -> BF16 is exact; the dot runs
in fp32 (tl.dot, BF16 operands) and the scale multiplies the fp32 result, as Marlin's channelwise path does. Summation
order differs from Marlin (class T). One CTA per BN output columns, at most 16 rows."""
import torch
import triton
import triton.language as tl

MAX_M = 16


@triton.jit
def _w8_gemv_kernel(X, Q, S, Y, M, N, K, SX, SQ, SY, BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        w = tl.load(Q + cols[None, :].to(tl.int64) * SQ + ks[:, None], (cols[None, :] < N) & (ks[:, None] < K),
                    other=0)
        x = tl.load(X + rows[:, None] * SX + ks[None, :], (rows[:, None] < M) & (ks[None, :] < K), other=0)
        acc += tl.dot(x, w.to(x.dtype))
    s = tl.load(S + cols, cols < N, other=0.0)
    acc = acc * s[None, :]
    tl.store(Y + rows[:, None] * SY + cols[None, :], acc.to(Y.dtype.element_ty),
             (rows[:, None] < M) & (cols[None, :] < N))


def quantize(w: torch.Tensor):
    """(q int8 [N, K], s fp32 [N]) exactly as w8dense-v3 quantizes (s rounded to BF16 as Marlin stores it)."""
    s = w.float().abs().amax(dim=1).clamp_min(1e-12) / 127.0
    q = torch.clamp(torch.round(w.float() / s[:, None]), -128, 127).to(torch.int8).contiguous()
    return q, s.to(torch.bfloat16).float().contiguous()


def supported(x: torch.Tensor, q: torch.Tensor) -> bool:
    return (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and 0 < x.shape[0] <= MAX_M
            and x.stride(-1) == 1 and q.dtype == torch.int8 and q.stride(1) == 1 and x.shape[1] == q.shape[1])


def w8_gemv(x, q, s, bn: int = 32, bk: int = 512, warps: int = 4, stages: int = 3, out=None):
    m, k = x.shape
    n = q.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _w8_gemv_kernel[(triton.cdiv(n, bn),)](x, q, s, out, m, n, k, x.stride(0), q.stride(0), out.stride(0),
                                            BN=bn, BK=bk, MP=16, num_warps=warps,
                                            num_stages=stages)
    return out


# w8gemv-v2 (DECISIONS W8G2): one plain INT8 copy for every row count, so the Marlin layout (and W8G's +1.4 GB) goes:
# at most MAX_M rows the GEMV above (best launch per shape from kernels/bench_w8gemv.py), more rows a tiled Triton
# W8A16 GEMM (INT8 -> BF16 in registers, exact; tl.dot BF16 with fp32 accumulation; the per-row scale on the fp32
# result). Class T relative to Marlin's channelwise W8A16 (summation order only).
GEMV_LAUNCH = {(12288, 2048): (32, 512, 4, 3), (2048, 4096): (64, 512, 4, 3), (9216, 2048): (32, 512, 4, 3),
               (1024, 2048): (32, 512, 4, 3), (2048, 512): (64, 256, 4, 3)}
GEMV_DEFAULT = (32, 512, 4, 3)
# w8gemv-v3: GEMM launches from logs/kbench-w8gemm.log (W8G2 rung 1, 2026-12-05 01:2x): the 512-row winners for up to
# GEMM_SMALL_M rows (agent-turn tails, batched decode), the 8192-row winners above (prefill chunks).
GEMM_SMALL_M = 1024
GEMM_LAUNCH_SMALL = {(12288, 2048): (64, 128, 64, 4, 4), (2048, 4096): (64, 128, 64, 4, 4),
                     (9216, 2048): (128, 128, 32, 4, 4), (1024, 2048): (64, 64, 64, 4, 4),
                     (2048, 512): (64, 128, 64, 4, 4)}
GEMM_LAUNCH = {(12288, 2048): (128, 128, 32, 4, 4), (2048, 4096): (128, 128, 32, 4, 4),
               (9216, 2048): (128, 128, 32, 4, 4), (1024, 2048): (64, 128, 64, 4, 4),
               (2048, 512): (64, 128, 64, 4, 4)}
GEMM_DEFAULT = (128, 128, 32, 4, 4)
GEMM_DEFAULT_SMALL = (64, 128, 64, 4, 4)


@triton.jit
def _w8_gemm_kernel(X, Q, S, Y, M, N, K, SX, SQ, SY, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    width = GROUP_M * npn
    gid = pid // width
    first = gid * GROUP_M
    gsz = tl.minimum(npm - first, GROUP_M)
    pm = first + (pid % width) % gsz
    pn = (pid % width) // gsz
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    xp = X + rm[:, None].to(tl.int64) * SX + rk[None, :]
    qp = Q + rn[None, :].to(tl.int64) * SQ + rk[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        x = tl.load(xp, (rm[:, None] < M) & (rk[None, :] + k0 < K), other=0.0)
        w = tl.load(qp, (rn[None, :] < N) & (rk[:, None] + k0 < K), other=0)
        acc += tl.dot(x, w.to(x.dtype))
        xp += BK
        qp += BK
    s = tl.load(S + rn, rn < N, other=0.0)
    acc = acc * s[None, :]
    tl.store(Y + rm[:, None].to(tl.int64) * SY + rn[None, :], acc.to(Y.dtype.element_ty),
             (rm[:, None] < M) & (rn[None, :] < N))


def w8_gemm(x, q, s, bm: int = 128, bn: int = 128, bk: int = 64, warps: int = 8, stages: int = 3, out=None):
    m, k = x.shape
    n = q.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _w8_gemm_kernel[grid](x, q, s, out, m, n, k, x.stride(0), q.stride(0), out.stride(0), BM=bm, BN=bn, BK=bk,
                          GROUP_M=8, num_warps=warps, num_stages=stages)
    return out


# pf-w8 (prefill line, kernels/pf-w8): launches for more than GEMM_SMALL_M rows (prefill chunks). _w8_gemm_pf is
# _w8_gemm_kernel with two changes that leave every stored value as it was: rows / columns past M / N load row /
# column 0 instead of masked zeros (they are computed but never stored), and with K % BK == 0 (every dense shape) the K
# masks go; GROUP_M (the tile swizzle) becomes a launch parameter. Same fp32 accumulation, same k-order in 16-wide
# MMA steps, same single rounding of acc * s: bit-identical to w8_gemm (every launch tried in kernels/pf-w8 benches B
# and C, the table below at 21 row counts in bench D).
# Launch per (N, K) as (BM, BN, BK, warps, stages, GROUP_M), from kernels/pf-w8 benches B (search) and C (5 rotated
# rounds): PF_LAUNCH_LOW up to PF_LOW_M rows, PF_LAUNCH above; shapes not listed keep the w8gemv-v3 launch.
# Switches: VP_W8_PF=0 restores the old launches at start; PF["on"] can be flipped at run time (live A/B);
# VP_W8_PF_EXTRA="12288x2048=128,128,32,4,4,16|..." (above PF_LOW_M) and VP_W8_PF_EXTRA_LOW (up to PF_LOW_M) add or
# override entries.
@triton.jit
def _w8_gemm_pf(X, Q, S, Y, M, N, K, SX, SQ, SY, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                GROUP_M: tl.constexpr, EVEN_K: tl.constexpr):
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    width = GROUP_M * npn
    gid = pid // width
    first = gid * GROUP_M
    gsz = tl.minimum(npm - first, GROUP_M)
    pm = first + (pid % width) % gsz
    pn = (pid % width) // gsz
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rmc = tl.where(rm < M, rm, 0)
    rnc = tl.where(rn < N, rn, 0)
    rk = tl.arange(0, BK)
    xp = X + rmc[:, None].to(tl.int64) * SX + rk[None, :]
    qp = Q + rnc[None, :].to(tl.int64) * SQ + rk[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        if EVEN_K:
            x = tl.load(xp)
            w = tl.load(qp)
        else:
            x = tl.load(xp, mask=rk[None, :] + k0 < K, other=0.0)
            w = tl.load(qp, mask=rk[:, None] + k0 < K, other=0)
        acc += tl.dot(x, w.to(x.dtype))
        xp += BK
        qp += BK
    s = tl.load(S + rn, rn < N, other=0.0)
    acc = acc * s[None, :]
    tl.store(Y + rm[:, None].to(tl.int64) * SY + rn[None, :], acc.to(Y.dtype.element_ty),
             (rm[:, None] < M) & (rn[None, :] < N))


def w8_gemm_pf(x, q, s, bm, bn, bk, warps, stages, group_m, out=None):
    m, k = x.shape
    n = q.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _w8_gemm_pf[grid](x, q, s, out, m, n, k, x.stride(0), q.stride(0), out.stride(0), BM=bm, BN=bn, BK=bk,
                      GROUP_M=group_m, EVEN_K=(k % bk == 0), num_warps=warps, num_stages=stages)
    return out


PF_LOW_M = 2048
# bench D (2b): up to 2048 rows GROUP_M 16 on the wide shapes (x1.17-1.21 at 1200 rows) and 64-row tiles on out / down;
# from 3072 rows the PF_LAUNCH launches are as fast or faster on every shape.
PF_LAUNCH_LOW = {(12288, 2048): (128, 128, 32, 4, 4, 16), (2048, 4096): (64, 128, 64, 4, 4, 8),
                 (9856, 2048): (128, 128, 32, 4, 4, 16), (1024, 2048): (128, 128, 32, 4, 4, 4),
                 (2048, 512): (64, 128, 64, 4, 4, 8), (10240, 2048): (128, 128, 32, 4, 4, 8)}
PF_LAUNCH = {(12288, 2048): (128, 128, 32, 4, 4, 8), (2048, 4096): (128, 128, 32, 4, 4, 4),
             (9856, 2048): (128, 128, 32, 4, 4, 8), (1024, 2048): (128, 128, 32, 4, 4, 4),
             (2048, 512): (128, 128, 64, 4, 3, 4), (10240, 2048): (128, 128, 32, 4, 4, 8)}


def _parse_pf(raw):
    t = {}
    for it in filter(None, raw.split("|")):
        shp, v = it.split("=")
        n_, k_ = (int(x) for x in shp.split("x"))
        f = tuple(int(x) for x in v.split(","))
        assert len(f) == 6, it
        t[(n_, k_)] = f
    return t


import os as _os  # noqa: E402

PF = {"on": _os.environ.get("VP_W8_PF", "1") != "0"}
PF_LAUNCH.update(_parse_pf(_os.environ.get("VP_W8_PF_EXTRA", "")))
PF_LAUNCH_LOW.update(_parse_pf(_os.environ.get("VP_W8_PF_EXTRA_LOW", "")))


def _pf_launch(m, n, k):
    if not PF["on"] or m <= GEMM_SMALL_M:
        return None
    return (PF_LAUNCH_LOW if m <= PF_LOW_M else PF_LAUNCH).get((n, k))


# vp-w8dense-v3 (DECISIONS KT2, logs/kbench-w8gemm-vp.log 2026-12-05 18:3x): launches for 17..128 rows on the VP
# line's INT8 dense shapes, by row bucket (the bucket's measured row count: 24, 48, 72, 96). "wide" = the one-pass GEMV
# kernel above with MP = the next power of two >= rows (each weight byte read once); "gemm" = w8_gemm. Shapes or row
# counts outside the table keep the w8gemv-v3 launches. Summation order only (class T).
MID_TAG = "kt2+kt3 hc (17-32 / 33-64 / 65-84 / 85-128 rows)"
MID_BUCKETS = ((32, 24), (64, 48), (84, 72), (128, 96))
MID_TABLE = {
    24: {(12288, 2048): ("wide", 32, 512, 8, 3), (2048, 4096): ("wide", 32, 256, 8, 3),
         (9856, 2048): ("wide", 32, 512, 8, 3), (1024, 2048): ("wide", 16, 256, 4, 3),
         (2048, 512): ("wide", 16, 128, 4, 3), (10240, 2048): ("wide", 32, 512, 8, 3),
         (248320, 2048): ("wide", 32, 512, 8, 3)},
    48: {(12288, 2048): ("wide", 32, 256, 4, 3), (2048, 4096): ("wide", 64, 256, 8, 3),
         (9856, 2048): ("wide", 32, 256, 4, 3), (1024, 2048): ("gemm", 16, 64, 128, 8, 4),
         (2048, 512): ("gemm", 16, 64, 64, 4, 4), (10240, 2048): ("wide", 32, 256, 4, 3),
         (248320, 2048): ("wide", 32, 512, 4, 2)},
    72: {(12288, 2048): ("gemm", 16, 64, 128, 4, 3), (2048, 4096): ("gemm", 16, 64, 128, 4, 3),
         (9856, 2048): ("gemm", 32, 64, 128, 8, 4), (1024, 2048): ("gemm", 16, 64, 128, 4, 4),
         (2048, 512): ("gemm", 16, 128, 64, 4, 4), (10240, 2048): ("gemm", 16, 64, 128, 4, 3),
         (248320, 2048): ("gemm", 32, 64, 128, 4, 4)},
    96: {(12288, 2048): ("gemm", 32, 64, 128, 4, 4), (2048, 4096): ("gemm", 32, 64, 128, 4, 4),
         (9856, 2048): ("gemm", 32, 64, 128, 4, 4), (1024, 2048): ("gemm", 32, 64, 128, 4, 4),
         (2048, 512): ("gemm", 16, 128, 64, 4, 4), (10240, 2048): ("gemm", 32, 64, 128, 4, 3),
         (248320, 2048): ("gemm", 32, 64, 128, 4, 4)},
}

# vp-w8dense-v5 (DECISIONS KT3, logs/kbench-w8gemm-hc.log 2026-12-05 20:16): the hyper-connection projections (down +
# inject 272 x 8192, up 8192 x 256), used when VP_W8_HC_MAXM > 16 sends 17..128-row calls to the INT8 copy.
_MID_HC = {
    24: {(272, 8192): ("gemm", 16, 32, 256, 4, 4), (8192, 256): ("wide", 32, 128, 4, 2)},
    48: {(272, 8192): ("gemm", 16, 32, 256, 4, 4), (8192, 256): ("gemm", 16, 128, 64, 8, 3)},
    72: {(272, 8192): ("gemm", 16, 32, 256, 4, 4), (8192, 256): ("gemm", 32, 128, 64, 4, 3)},
    96: {(272, 8192): ("gemm", 16, 64, 256, 8, 4), (8192, 256): ("gemm", 32, 128, 64, 4, 3)},
}
for _b, _t in _MID_HC.items():
    MID_TABLE[_b].update(_t)

# dm2-v1 (campaign 2, DECISIONS DM2, logs/dm2-full.log 2026-12-06 13:39): the DFlash2 drafter's context projection fc
# (N 2048, K 10240) when VP_W8_DRAFT covers it and VP_W8_DRAFT_MAXM > 16 sends 17..64-row calls to the INT8 copy
# (default GEMM launch 150 us; the full sweep's best at each bucket's representative row count, 24 rows 101.3 us,
# 48 rows 103.9 us; BF16 cuBLAS 195-201 us).
_MID_DM2 = {24: {(2048, 10240): ("wide", 64, 128, 8, 3)}, 48: {(2048, 10240): ("gemm", 16, 32, 256, 4, 4)}}
for _b, _t in _MID_DM2.items():
    MID_TABLE[_b].update(_t)
MID_TAG = MID_TAG + " + dm2 fc"

# fm1-v1 (campaign 2, DECISIONS FM1 / DT1): launches for shapes that ran untuned defaults in the serve (the final
# hyper-connection mixer 256 x 8192, the drafter's o / down / qkv), from kernels/bench_fm1dt1_vllm.py, given as env:
#   VP_W8_MID_EXTRA="24:256x8192=gemm,16,32,256,4,4|2048x2048=wide,32,256,8,3;48:..."   (17-32 / 33-64 row buckets)
#   VP_W8_GEMV_EXTRA="256x8192=16,256,4,3|..."                                          (<= 16 rows, GEMV launches)
import os as _os


def _parse_extra_mid(raw):
    t = {}
    for part in filter(None, raw.split(";")):
        b, items = part.split(":", 1)
        for it in filter(None, items.split("|")):
            shp, v = it.split("=")
            n_, k_ = (int(x) for x in shp.split("x"))
            f = v.split(",")
            t.setdefault(int(b), {})[(n_, k_)] = (f[0],) + tuple(int(x) for x in f[1:])
    return t


def _parse_extra_gemv(raw):
    t = {}
    for it in filter(None, raw.split("|")):
        shp, v = it.split("=")
        n_, k_ = (int(x) for x in shp.split("x"))
        t[(n_, k_)] = tuple(int(x) for x in v.split(","))
    return t


_EXTRA_MID = _parse_extra_mid(_os.environ.get("VP_W8_MID_EXTRA", ""))
_EXTRA_GEMV = _parse_extra_gemv(_os.environ.get("VP_W8_GEMV_EXTRA", ""))
for _b, _t in _EXTRA_MID.items():
    MID_TABLE[_b].update(_t)
GEMV_LAUNCH.update(_EXTRA_GEMV)
if _EXTRA_MID or _EXTRA_GEMV:
    MID_TAG = MID_TAG + " + fm1 extra %d mid, %d gemv" % (sum(len(v) for v in _EXTRA_MID.values()), len(_EXTRA_GEMV))



def _mid_launch(m, n, k):
    for hi, b in MID_BUCKETS:
        if m <= hi:
            return MID_TABLE[b].get((n, k))
    return None


def w8_wide(x, q, s, bn, bk, warps, stages, out=None):
    """The one-pass GEMV kernel for up to 128 rows: MP = next power of two >= rows."""
    m, k = x.shape
    n = q.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    mp = max(16, 1 << (m - 1).bit_length())
    _w8_gemv_kernel[(triton.cdiv(n, bn),)](x, q, s, out, m, n, k, x.stride(0), q.stride(0), out.stride(0),
                                            BN=bn, BK=min(bk, k), MP=mp, num_warps=warps, num_stages=stages)
    return out


def w8_linear(x, q, s, out=None):
    """x [..., K] BF16 @ (q [N, K] INT8 x s [N])^T in BF16: the GEMV up to MAX_M rows, the GEMM above."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m = x2.shape[0]
    n, k = q.shape
    if m == 0:
        return torch.empty((*lead, n), dtype=x.dtype, device=x.device)
    if m <= MAX_M:
        bn, bk, w, st = GEMV_LAUNCH.get((n, k), GEMV_DEFAULT)
        y = w8_gemv(x2, q, s, bn, min(bk, k), w, st, out=out)
    elif (mid := _mid_launch(m, n, k)) is not None:  # vp-w8dense-v3 (KT2)
        if mid[0] == "wide":
            y = w8_wide(x2, q, s, mid[1], mid[2], mid[3], mid[4], out=out)
        else:
            y = w8_gemm(x2, q, s, mid[1], mid[2], mid[3], mid[4], mid[5], out=out)
    elif (pf := _pf_launch(m, n, k)) is not None:  # pf-w8: prefill chunks, bit-identical to the branch below
        y = w8_gemm_pf(x2, q, s, *pf, out=out)
    else:
        if m <= GEMM_SMALL_M:
            bm, bn, bk, w, st = GEMM_LAUNCH_SMALL.get((n, k), GEMM_DEFAULT_SMALL)
        else:
            bm, bn, bk, w, st = GEMM_LAUNCH.get((n, k), GEMM_DEFAULT)
        y = w8_gemm(x2, q, s, bm, bn, bk, w, st, out=out)
    return y.view(*lead, n)


# vp-w8dense-v4 (DECISIONS VP9DL): the drafter's in-boot A/B switch. One kernel per call reads a persistent device
# int32 flag and runs either the INT8 GEMV (the _w8_gemv_kernel loop above, same tiles, the per-row scale on the fp32
# result) or a BF16 GEMV on the module's own BF16 weight (same tiles, fp32 accumulation, no scale). The flag is read
# on the device at run time, so a CUDA graph captured with this kernel follows the flag on every replay; no Python
# branch depends on it. Rows <= MAX_M only (MP = 16), as the GEMV above.
@triton.jit
def _dual_gemv_kernel(X, Q, S, W, F, Y, M, N, K, SX, SQ, SW, SY, BN: tl.constexpr, BK: tl.constexpr,
                      MP: tl.constexpr):
    pid = tl.program_id(0)
    cols = pid * BN + tl.arange(0, BN)
    rows = tl.arange(0, MP)
    acc = tl.zeros((MP, BN), tl.float32)
    use_int8 = tl.load(F)
    if use_int8 != 0:
        for k0 in range(0, K, BK):
            ks = k0 + tl.arange(0, BK)
            w = tl.load(Q + cols[None, :].to(tl.int64) * SQ + ks[:, None], (cols[None, :] < N) & (ks[:, None] < K),
                        other=0)
            x = tl.load(X + rows[:, None] * SX + ks[None, :], (rows[:, None] < M) & (ks[None, :] < K), other=0)
            acc += tl.dot(x, w.to(x.dtype))
        s = tl.load(S + cols, cols < N, other=0.0)
        acc = acc * s[None, :]
    else:
        for k0 in range(0, K, BK):
            ks = k0 + tl.arange(0, BK)
            w = tl.load(W + cols[None, :].to(tl.int64) * SW + ks[:, None], (cols[None, :] < N) & (ks[:, None] < K),
                        other=0.0)
            x = tl.load(X + rows[:, None] * SX + ks[None, :], (rows[:, None] < M) & (ks[None, :] < K), other=0)
            acc += tl.dot(x, w)
    tl.store(Y + rows[:, None] * SY + cols[None, :], acc.to(Y.dtype.element_ty),
             (rows[:, None] < M) & (cols[None, :] < N))


# Launch per drafter shape (BN, BK, warps, stages): conservative defaults that fit both loops' shared memory; the
# measured best comes from kernels/bench_dual_draft.py and can be set without a new revision through
# VP_W8_DRAFT_LIVE_LAUNCH='{"2560,2048": [32, 256, 4, 2], ...}'.
DUAL_DEFAULT = (32, 256, 4, 2)
DUAL_LAUNCH = {(2560, 2048): (32, 256, 4, 2), (2048, 2048): (16, 256, 4, 2), (12288, 2048): (32, 256, 4, 2),
               (2048, 6144): (32, 256, 4, 2)}


def _load_dual_overrides():
    import json
    import os

    raw = os.environ.get("VP_W8_DRAFT_LIVE_LAUNCH", "")
    if raw:
        for key, val in json.loads(raw).items():
            n, k = (int(v) for v in key.split(","))
            DUAL_LAUNCH[(n, k)] = tuple(int(v) for v in val)


_load_dual_overrides()


def dual_gemv(x, q, s, w, flag, bn=None, bk=None, warps=None, stages=None, out=None):
    """x [M <= 16, K] BF16; q [N, K] INT8 + s [N] fp32 (the INT8 arm); w [N, K] BF16 (the BF16 arm); flag: a device
    int32 tensor of one element (nonzero = INT8)."""
    m, k = x.shape
    n = q.shape[0]
    d = DUAL_LAUNCH.get((n, k), DUAL_DEFAULT)
    bn, bk, warps, stages = bn or d[0], bk or d[1], warps or d[2], stages or d[3]
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _dual_gemv_kernel[(triton.cdiv(n, bn),)](x, q, s, w, flag, out, m, n, k, x.stride(0), q.stride(0), w.stride(0),
                                              out.stride(0), BN=bn, BK=min(bk, k), MP=16, num_warps=warps,
                                              num_stages=stages)
    return out
