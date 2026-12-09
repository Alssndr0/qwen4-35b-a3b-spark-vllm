# New file in github.com/Alssndr0/qwen4-35b-a3b-spark-vllm (Apache-2.0), loaded by vLLM as vllm/campaign_pf_gdn.py; see PATCHES.md.
# pf-v16 (kernels/pf-cv4/pf_gdn.py + split_min). pf-cv4 (DECISIONS CV4): pf-cv3's copy + K2 EPI 1-3 (exact epilogue restructures) and ABL (timing-only ablations).
# pf-cv2 copy of kernels/pf-gdn/pf_gdn.py: + RCM (cache modifier of the SHIFT reloads): shift 1 ".cg" (as served), 2 "" (default), 3 ".ca".
# Campaign draft (campaign 2, prefill line, exact class, 2026-12-08). Not part of vLLM; loaded by campaign_pf.py.
"""PF-GDN: exact fusions for the GDN prefill path of Qwen4-35B-A3B on sm_121 (rows >= 512, pure-prefill batches).

CV (candidate a): the causal conv (width 4, no bias) + SiLU + post-conv prep (q / k L2 norm, v, g, beta) moved from
  vLLM's gdn_prefill_conv CUDA kernel into the epilogue of our in_proj_qkvz W8 GEMM. Three kernels per call:
    K2  _qkvz_conv_kernel: today's _w8_gemm_kernel main loop unchanged (same tiles, same K order, same scale multiply,
        same BF16 rounding), then per 128-column head tile: z tiles store z (or sigmoid(z) in fp32 for GN); q / k / v
        tiles run the conv on the BF16-rounded tile (rows r-1..r-3 come from the same tile: tl.gather, SHIFT 0, or a
        store / barrier / reload through the tile's own output rows, SHIFT 1) and store q / k / v. The raw BF16 values
        of a few rows (first and last 3 of every tile, first and last 3 of every sequence, the 3 rows before every
        prefix-cache checkpoint) go to a sparse raw buffer [M, 8192] (only those rows are written).
    K2b _conv_fix_kernel: recomputes the rows whose taps leave the tile or the sequence (first 3 rows of every tile
        and of every sequence) from the raw rows and the conv state, overwriting K2's values for those rows.
    K3  _gdn_tail_kernel: g and beta from a / b (today's in_proj_ba output, unchanged) and the final conv state
        (last 3 raw rows of every sequence, the old state shifted in for sequences shorter than 3).
  Arithmetic copies csrc/mamba/gdn_prefill_conv.cu (vLLM a24668bd; sm_121 has no f32x2, so plain FFMA): taps
  a = x[r]*w3; fma(x[r-1], w2); fma(x[r-2], w1); fma(x[r-3], w0); SiLU = h + h*tanh.approx(h) with h = a/2 (as
  fma(h, t, h)); q / k: per-lane partial over 4 channels then the 16/8/4/2/1 xor butterfly, rsqrt.approx(s + 1e-6),
  y * inv; g / beta with ex2.approx / lg2.approx exactly as __expf / __logf expand, beta by IEEE division.
  Variants the bench resolves against the image's binary: SQV (how nvcc contracted the 4-term square sum), SPV
  (whether xg + __logf(.) was contracted into an FMA). Expected class: bitwise for q, k, v, z, g, beta, conv state and
  the raw rows the prefix-cache exporter reads. EXACT_L2=0 is the summation-order fallback (tl.sum for the L2 sum).

GN (candidate b'): the GDN gated RMS norm applied in the prologue of the out_proj W8 GEMM. rstd comes from a copy of
  the image's fused_gdn_gated_rms_norm reduction (same tile, warps and code: bitwise rstd); the prologue then does
  the norm's elementwise sequence (x * rstd * w, times sigmoid(z)) and rounds to BF16, so the GEMM sees today's A
  operand bit for bit and the main loop is today's: bitwise out_proj output. GATE_F32 reads sigmoid(z) as fp32
  written by K2's z tiles (tl.sigmoid on the same BF16 z, so the same bits); otherwise sigmoid is recomputed per tile.

Today's W8 GEMM (_w8_gemm_kernel, quantize, w8_gemm) is copied from patches/pub-v3/vllm/campaign_w8_gemv.py (ours) so
the bench can run it inside the stock image.
"""
import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)  # fp32 0x3FB8AA3B, libdevice __nv_fast_expf
LN2 = tl.constexpr(0.6931471805599453)  # fp32 0x3F317218, libdevice __nv_fast_logf
D = 128  # head dim (k and v)


# ------------------------------------------------------------------------------------------------ today's W8 GEMM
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


def quantize(w: torch.Tensor):
    s = w.float().abs().amax(dim=1).clamp_min(1e-12) / 127.0
    q = torch.clamp(torch.round(w.float() / s[:, None]), -128, 127).to(torch.int8).contiguous()
    return q, s.to(torch.bfloat16).float().contiguous()


def w8_gemm(x, q, s, bm=128, bn=128, bk=32, warps=4, stages=4, out=None):
    m, k = x.shape
    n = q.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _w8_gemm_kernel[grid](x, q, s, out, m, n, k, x.stride(0), q.stride(0), out.stride(0), BM=bm, BN=bn, BK=bk,
                          GROUP_M=8, num_warps=warps, num_stages=stages)
    return out


# ------------------------------------------------------------------------------------------------ PTX helpers
@triton.jit
def _tanh(x):
    return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _ex2(x):
    return tl.inline_asm_elementwise("ex2.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _ex2ftz(x):
    return tl.inline_asm_elementwise("ex2.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True,
                                     pack=1)


@triton.jit
def _lg2(x):
    return tl.inline_asm_elementwise("lg2.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _lg2ftz(x):
    return tl.inline_asm_elementwise("lg2.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True,
                                     pack=1)


@triton.jit
def _rsqrt(x):
    return tl.inline_asm_elementwise("rsqrt.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _mulrn(x, y):
    # mul.rn is never contracted into an FMA by ptxas (an explicit rounding mode pins it)
    return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [x, y], dtype=tl.float32, is_pure=True,
                                     pack=1)


# ------------------------------------------------------------------------------------------------ conv math
@triton.jit
def _conv_silu(c0, c1, c2, c3, w0, w1, w2, w3):
    """c3 = x[r], c2 = x[r-1], c1 = x[r-2], c0 = x[r-3] (fp32 of BF16); w* broadcastable. Order of the .cu loop."""
    a = c3 * w3
    a = tl.fma(c2, w2, a)
    a = tl.fma(c1, w1, a)
    a = tl.fma(c0, w0, a)
    h = a * 0.5
    return tl.fma(h, _tanh(h), h)


@triton.jit
def _pairsum(s, R: tl.constexpr, n: tl.constexpr):
    """[R, n] -> [R, n // 2]: s[:, i] + s[:, i + n // 2] (one xor-butterfly level, offset n // 2)."""
    s = tl.reshape(s, [R, 2, n // 2])
    s = tl.permute(s, (0, 2, 1))
    lo, hi = tl.split(s)
    return lo + hi


@triton.jit
def _l2n(y, R: tl.constexpr, SQV: tl.constexpr, EXACT: tl.constexpr):
    """Rows of 128 (one head): y * rsqrt(sum(y^2) + 1e-6), the sum in the .cu kernel's order when EXACT."""
    if EXACT:
        t = tl.reshape(y, [R, 32, 2, 2])  # [row, lane, pair, elem]: channel 4 * lane + 2 * pair + elem
        ev, od = tl.split(t)
        e0, e2 = tl.split(ev)
        e1, e3 = tl.split(od)
        if SQV == 0:  # x*x + y*y + z*z + w*w contracted as fma(w,w, fma(z,z, fma(y,y, x*x)))
            s = tl.fma(e3, e3, tl.fma(e2, e2, tl.fma(e1, e1, e0 * e0)))
        elif SQV == 1:  # ... fma(w,w, fma(z,z, fma(x,x, y*y)))
            s = tl.fma(e3, e3, tl.fma(e2, e2, tl.fma(e0, e0, e1 * e1)))
        else:  # no contraction
            s = ((_mulrn(e0, e0) + _mulrn(e1, e1)) + _mulrn(e2, e2)) + _mulrn(e3, e3)
        s = _pairsum(s, R, 32)
        s = _pairsum(s, R, 16)
        s = _pairsum(s, R, 8)
        s = _pairsum(s, R, 4)
        lo, hi = tl.split(s)
        s = lo + hi
    else:
        s = tl.sum(y * y, axis=1)
    inv = _rsqrt(s + 1e-6)
    return y * inv[:, None]


@triton.jit
def _halfsum(s, R: tl.constexpr, n: tl.constexpr):
    """[R, n] -> [R, n // 2]: s[:, i] + s[:, i + n // 2] as a size-2 reduction (one add, the same pair)."""
    return tl.sum(tl.reshape(s, [R, 2, n // 2]), axis=1)


@triton.jit
def _l2n_sum(y, R: tl.constexpr, SQV: tl.constexpr, EXACT: tl.constexpr):
    """_l2n with the butterfly levels as size-2 tl.sum reductions (no permute / split)."""
    if EXACT:
        t = tl.reshape(y, [R, 32, 2, 2])  # [row, lane, pair, elem]: channel 4 * lane + 2 * pair + elem
        ev, od = tl.split(t)
        e0, e2 = tl.split(ev)
        e1, e3 = tl.split(od)
        if SQV == 0:
            s = tl.fma(e3, e3, tl.fma(e2, e2, tl.fma(e1, e1, e0 * e0)))
        elif SQV == 1:
            s = tl.fma(e3, e3, tl.fma(e2, e2, tl.fma(e0, e0, e1 * e1)))
        else:
            s = ((_mulrn(e0, e0) + _mulrn(e1, e1)) + _mulrn(e2, e2)) + _mulrn(e3, e3)
        s = _halfsum(s, R, 32)
        s = _halfsum(s, R, 16)
        s = _halfsum(s, R, 8)
        s = _halfsum(s, R, 4)
        s = tl.sum(s, axis=1)  # [R, 2] -> [R]: lo + hi
    else:
        s = tl.sum(y * y, axis=1)
    inv = _rsqrt(s + 1e-6)
    return y * inv[:, None]


# ------------------------------------------------------------------------------------------------ K2
@triton.jit
def _qkvz_conv_kernel(X, Q, S, CW, OUT, GATE, RAW, QSL, CKO, NSEQ, M, K, SX, SQ, RAWW, K_OFF, V_OFF, Z_OFF,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
                      HK: tl.constexpr, HV: tl.constexpr, SQV: tl.constexpr, EXACT_L2: tl.constexpr,
                      GATE_F32: tl.constexpr, SHIFT: tl.constexpr, HAS_CKO: tl.constexpr,
                      RCM: tl.constexpr = ".cg", EPI: tl.constexpr = 0, A_NOCONV: tl.constexpr = False,
                      A_NOL2: tl.constexpr = False, A_NORAW: tl.constexpr = False, A_BARE: tl.constexpr = False,
                      TILES: tl.constexpr = 0):
    # ---- main loop: _w8_gemm_kernel's, N = 12288 and BN = 128 (one head per tile)
    N = (2 * HK + 2 * HV) * BN
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    if TILES == 1:  # CV5: q / k tiles only (head tiles 0 .. 2 HK - 1)
        npn = 2 * HK
        pn0 = 0
    elif TILES == 2:  # CV5: v / z tiles only (head tiles 2 HK .. 2 HK + 2 HV - 1)
        npn = 2 * HV
        pn0 = 2 * HK
    else:
        npn = N // BN
        pn0 = 0
    width = GROUP_M * npn
    gid = pid // width
    first = gid * GROUP_M
    gsz = tl.minimum(npm - first, GROUP_M)
    pm = first + (pid % width) % gsz
    pn = pn0 + (pid % width) // gsz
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
    xb = acc.to(tl.bfloat16)  # == today's mixed_qkvz tile, bit for bit

    # ---- epilogue
    NQKV = 2 * HK + HV
    rmask = rm < M
    rm64 = rm.to(tl.int64)
    cols = tl.arange(0, BN)
    rl = tl.arange(0, BM)
    r0 = pm * BM
    nrow = M - r0  # rows of this tile that exist: rl < nrow  <=>  rm < M
    if pn >= NQKV:
        zcol = (pn - NQKV) * BN + cols
        if EPI >= 1:
            zoff = rl[:, None] * (HV * BN) + cols[None, :]  # int32, in-tile
            if GATE_F32:
                gb = GATE + r0.to(tl.int64) * (HV * BN) + (pn - NQKV) * BN
                tl.store(gb + zoff, tl.sigmoid(xb.to(tl.float32)), mask=(rl < nrow)[:, None])
            else:
                zb = OUT + Z_OFF + r0.to(tl.int64) * (HV * BN) + (pn - NQKV) * BN
                tl.store(zb + zoff, xb, mask=(rl < nrow)[:, None])
        else:
            if GATE_F32:
                tl.store(GATE + rm64[:, None] * (HV * BN) + zcol[None, :], tl.sigmoid(xb.to(tl.float32)),
                         mask=rmask[:, None])
            else:
                tl.store(OUT + Z_OFF + rm64[:, None] * (HV * BN) + zcol[None, :], xb, mask=rmask[:, None])
    else:
        is_q = pn < HK
        is_qk = pn < 2 * HK
        base = tl.where(is_q, 0, tl.where(is_qk, K_OFF, V_OFF)).to(tl.int64)
        owidth = tl.where(is_qk, HK * BN, HV * BN).to(tl.int64)
        hcol = (pn - tl.where(is_q, 0, tl.where(is_qk, HK, 2 * HK))) * BN
        if EPI >= 1:
            ow32 = tl.where(is_qk, HK * BN, HV * BN)
            obase = OUT + base + r0.to(tl.int64) * owidth + hcol  # scalar tile base
            optr = obase + (rl[:, None] * ow32 + cols[None, :])
            omask = (rl < nrow)[:, None]
        else:
            optr = OUT + base + rm64[:, None] * owidth + hcol + cols[None, :]
            omask = rmask[:, None]
        if A_BARE:
            tl.store(optr, xb, mask=omask)
        else:
            # raw rows for K2b (tile and sequence edges), K3 (sequence tails) and the prefix-cache exporter
            if not A_NORAW:
                keep = (rl < 3) | (rl >= BM - 3)
                for j in range(NSEQ):
                    ss = tl.load(QSL + j)
                    se = tl.load(QSL + j + 1)
                    keep = keep | ((rm >= ss) & (rm < ss + 3)) | ((rm >= se - 3) & (rm < se))
                    if HAS_CKO:
                        off = tl.load(CKO + j)
                        ck = ss + off
                        keep = keep | ((off > 0) & (rm >= ck - 3) & (rm < ck))
                if EPI >= 1:
                    rb = RAW + r0.to(tl.int64) * RAWW + pn * BN
                    tl.store(rb + (rl[:, None] * RAWW + cols[None, :]), xb, mask=(keep & (rl < nrow))[:, None])
                else:
                    tl.store(RAW + rm64[:, None] * RAWW + rn[None, :], xb, mask=(keep & rmask)[:, None])
            # conv taps: rows r-1..r-3 of this tile (rows whose taps leave the tile or the sequence: K2b rewrites them)
            w0 = tl.load(CW + rn * 4 + 0).to(tl.float32)[None, :]
            w1 = tl.load(CW + rn * 4 + 1).to(tl.float32)[None, :]
            w2 = tl.load(CW + rn * 4 + 2).to(tl.float32)[None, :]
            w3 = tl.load(CW + rn * 4 + 3).to(tl.float32)[None, :]
            if A_NOCONV:
                a = xb.to(tl.float32) * w3
            elif SHIFT == 0:
                a = xb.to(tl.float32) * w3
                i1 = tl.broadcast_to(tl.maximum(rl - 1, 0)[:, None], (BM, BN))
                a = tl.fma(tl.gather(xb, i1, 0).to(tl.float32), w2, a)
                i2 = tl.broadcast_to(tl.maximum(rl - 2, 0)[:, None], (BM, BN))
                a = tl.fma(tl.gather(xb, i2, 0).to(tl.float32), w1, a)
                i3 = tl.broadcast_to(tl.maximum(rl - 3, 0)[:, None], (BM, BN))
                a = tl.fma(tl.gather(xb, i3, 0).to(tl.float32), w0, a)
            elif EPI >= 1:
                # the tile's own output rows as scratch: written raw, re-read shifted (L2), overwritten below
                tl.store(optr, xb, mask=omask)
                tl.debug_barrier()
                if EPI >= 2:  # centre tap re-read too: xb is dead after the scratch store
                    a = tl.load(optr, mask=omask, other=0.0, cache_modifier=RCM).to(tl.float32) * w3
                else:
                    a = xb.to(tl.float32) * w3
                p1 = obase + (tl.maximum(rl - 1, 0)[:, None] * ow32 + cols[None, :])
                a = tl.fma(tl.load(p1, mask=omask, other=0.0, cache_modifier=RCM).to(tl.float32), w2, a)
                p2 = obase + (tl.maximum(rl - 2, 0)[:, None] * ow32 + cols[None, :])
                a = tl.fma(tl.load(p2, mask=omask, other=0.0, cache_modifier=RCM).to(tl.float32), w1, a)
                p3 = obase + (tl.maximum(rl - 3, 0)[:, None] * ow32 + cols[None, :])
                a = tl.fma(tl.load(p3, mask=omask, other=0.0, cache_modifier=RCM).to(tl.float32), w0, a)
                tl.debug_barrier()
            else:
                # the tile's own output rows as scratch: written raw, re-read shifted (L2), overwritten below
                tl.store(optr, xb, mask=rmask[:, None])
                tl.debug_barrier()
                a = xb.to(tl.float32) * w3
                p1 = OUT + base + tl.maximum(rm - 1, r0).to(tl.int64)[:, None] * owidth + hcol + cols[None, :]
                a = tl.fma(tl.load(p1, mask=rmask[:, None], other=0.0, cache_modifier=RCM).to(tl.float32), w2, a)
                p2 = OUT + base + tl.maximum(rm - 2, r0).to(tl.int64)[:, None] * owidth + hcol + cols[None, :]
                a = tl.fma(tl.load(p2, mask=rmask[:, None], other=0.0, cache_modifier=RCM).to(tl.float32), w1, a)
                p3 = OUT + base + tl.maximum(rm - 3, r0).to(tl.int64)[:, None] * owidth + hcol + cols[None, :]
                a = tl.fma(tl.load(p3, mask=rmask[:, None], other=0.0, cache_modifier=RCM).to(tl.float32), w0, a)
                tl.debug_barrier()
            h = a * 0.5
            y = tl.fma(h, _tanh(h), h)
            if TILES == 1:  # every tile of this launch is a q / k tile
                if not A_NOL2:
                    if EPI >= 3:
                        y = _l2n_sum(y, BM, SQV, EXACT_L2)
                    else:
                        y = _l2n(y, BM, SQV, EXACT_L2)
            elif TILES == 0:
                if is_qk:
                    if not A_NOL2:
                        if EPI >= 3:
                            y = _l2n_sum(y, BM, SQV, EXACT_L2)
                        else:
                            y = _l2n(y, BM, SQV, EXACT_L2)
            tl.store(optr, y.to(tl.bfloat16), mask=omask)


# ------------------------------------------------------------------------------------------------ K2b
@triton.jit
def _fix_tap(RAW, STATE, rows, sh, ss, valid, slot, hin, c64, RAWW, s_ss, s_sd, s_st):
    """x[r - sh] for rows r: the raw row when inside the sequence, else the conv state (the .cu's hist_row)."""
    p = rows - sh
    ins = p >= ss
    rv = tl.load(RAW + p.to(tl.int64)[:, None] * RAWW + c64[None, :], mask=(valid & ins)[:, None], other=0.0)
    sv = tl.load(STATE + slot[:, None] * s_ss + c64[None, :] * s_sd + (3 + p - ss).to(tl.int64)[:, None] * s_st,
                 mask=(valid & (p < ss) & (hin != 0))[:, None], other=0.0)
    return tl.where(ins[:, None], rv, sv).to(tl.float32)


@triton.jit
def _conv_fix_kernel(RAW, CW, STATE, OUT, QSL, CIDX, HINIT, NSEQ, NT, M, RAWW, K_OFF, V_OFF,
                     s_ci, s_ss, s_sd, s_st,
                     TBM: tl.constexpr, HK: tl.constexpr, HV: tl.constexpr, SQV: tl.constexpr,
                     EXACT_L2: tl.constexpr, ALL_ROWS: tl.constexpr):
    """Programs (group, head): group < NT -> rows g*TBM .. +2 (tile heads), else rows qsl[g-NT] .. +2 (sequence
    heads). ALL_ROWS: group g -> rows 3g .. 3g+2 (the whole batch; used to check the arithmetic against the .cu)."""
    g = tl.program_id(0)
    head = tl.program_id(1)
    if ALL_ROWS:
        r0 = g * 3
    else:
        if g < NT:
            r0 = g * TBM
        else:
            r0 = tl.load(QSL + (g - NT))
    ri = tl.arange(0, 4)
    rows = r0 + ri
    seq = tl.zeros([4], tl.int32)
    for j in range(1, NSEQ):
        seq += (tl.load(QSL + j) <= rows).to(tl.int32)
    ss = tl.load(QSL + seq)
    se = tl.load(QSL + seq + 1)
    valid = (ri < 3) & (rows < M) & (rows < se)
    slot = tl.load(CIDX + seq * s_ci, mask=valid, other=0).to(tl.int64)
    hin = tl.load(HINIT + seq, mask=valid, other=0)
    cols = head * 128 + tl.arange(0, 128)
    c64 = cols.to(tl.int64)
    t0 = _fix_tap(RAW, STATE, rows, 0, ss, valid, slot, hin, c64, RAWW, s_ss, s_sd, s_st)  # x[r]
    t1 = _fix_tap(RAW, STATE, rows, 1, ss, valid, slot, hin, c64, RAWW, s_ss, s_sd, s_st)  # x[r-1]
    t2 = _fix_tap(RAW, STATE, rows, 2, ss, valid, slot, hin, c64, RAWW, s_ss, s_sd, s_st)  # x[r-2]
    t3 = _fix_tap(RAW, STATE, rows, 3, ss, valid, slot, hin, c64, RAWW, s_ss, s_sd, s_st)  # x[r-3]
    w0 = tl.load(CW + cols * 4 + 0).to(tl.float32)[None, :]
    w1 = tl.load(CW + cols * 4 + 1).to(tl.float32)[None, :]
    w2 = tl.load(CW + cols * 4 + 2).to(tl.float32)[None, :]
    w3 = tl.load(CW + cols * 4 + 3).to(tl.float32)[None, :]
    y = _conv_silu(t3, t2, t1, t0, w0, w1, w2, w3)
    is_q = head < HK
    is_qk = head < 2 * HK
    if is_qk:
        y = _l2n(y, 4, SQV, EXACT_L2)
    base = tl.where(is_q, 0, tl.where(is_qk, K_OFF, V_OFF)).to(tl.int64)
    owidth = tl.where(is_qk, HK * 128, HV * 128).to(tl.int64)
    hcol = (head - tl.where(is_q, 0, tl.where(is_qk, HK, 2 * HK))) * 128
    optr = OUT + base + rows.to(tl.int64)[:, None] * owidth + hcol + tl.arange(0, 128)[None, :]
    tl.store(optr, y.to(tl.bfloat16), mask=valid[:, None])


# ------------------------------------------------------------------------------------------------ K3
@triton.jit
def _gdn_tail_kernel(A, B, ALOG, DTB, G, BETA, RAW, STATE, QSL, CIDX, HINIT, M, RAWW,
                     s_a, s_b, s_ci, s_ss, s_sd, s_st, null_id, beta_scale, NRB, NCB,
                     RB: tl.constexpr, HV: tl.constexpr, CB: tl.constexpr, DIM: tl.constexpr,
                     G_EXP: tl.constexpr, SPV: tl.constexpr, FTZ: tl.constexpr, DO_STATE: tl.constexpr):
    pid = tl.program_id(0)
    if pid < NRB:
        rows = pid * RB + tl.arange(0, RB)
        r64 = rows.to(tl.int64)
        hv = tl.arange(0, HV)
        m = (rows < M)[:, None]
        av = tl.load(A + r64[:, None] * s_a + hv[None, :], mask=m, other=0.0).to(tl.float32)
        bv = tl.load(B + r64[:, None] * s_b + hv[None, :], mask=m, other=0.0).to(tl.float32)
        alog = tl.load(ALOG + hv)
        dtb = tl.load(DTB + hv).to(tl.float32)
        xg = av + dtb[None, :]
        if FTZ:
            spp_l = _lg2ftz(1.0 + _ex2ftz(-xg * LOG2E))
            spn = _lg2ftz(1.0 + _ex2ftz(xg * LOG2E)) * LN2
            ea = _ex2ftz(alog * LOG2E)
        else:
            spp_l = _lg2(1.0 + _ex2(-xg * LOG2E))
            spn = _lg2(1.0 + _ex2(xg * LOG2E)) * LN2
            ea = _ex2(alog * LOG2E)
        if SPV == 0:  # xg + __logf(.) contracted: fma(lg2(.), ln2, xg)
            spp = tl.fma(spp_l, LN2, xg)
        else:
            spp = _mulrn(spp_l, LN2) + xg
        sp = tl.where(xg > 0.0, spp, spn)
        sp = tl.where(xg <= 20.0, sp, xg)
        gv = -ea[None, :] * sp
        if G_EXP:
            if FTZ:
                gv = _ex2ftz(gv * LOG2E)
            else:
                gv = _ex2(gv * LOG2E)
        if FTZ:
            eb = _ex2ftz(-bv * LOG2E)
        else:
            eb = _ex2(-bv * LOG2E)
        be = tl.math.div_rn(tl.zeros_like(bv) + beta_scale, 1.0 + eb)
        o = r64[:, None] * HV + hv[None, :]
        tl.store(G + o, gv, mask=m)
        tl.store(BETA + o, be, mask=m)
    elif DO_STATE:
        q = pid - NRB
        seq = q // NCB
        cb = q % NCB
        ss = tl.load(QSL + seq)
        L = tl.load(QSL + seq + 1) - ss
        slot = tl.load(CIDX + seq * s_ci)
        hin = tl.load(HINIT + seq) != 0
        ok = (slot != null_id) & (L > 0)
        ch = cb * CB + tl.arange(0, CB)
        cm = (ch < DIM) & ok
        sp_ = STATE + slot.to(tl.int64) * s_ss + ch.to(tl.int64) * s_sd
        rp = RAW + ch
        p0 = L - 3
        p1 = L - 2
        p2 = L - 1
        n0 = tl.where(p0 >= 0, tl.load(rp + (ss + p0).to(tl.int64) * RAWW, mask=cm & (p0 >= 0), other=0.0),
                      tl.load(sp_ + (3 + p0) * s_st, mask=cm & (p0 < 0) & hin, other=0.0))
        n1 = tl.where(p1 >= 0, tl.load(rp + (ss + p1).to(tl.int64) * RAWW, mask=cm & (p1 >= 0), other=0.0),
                      tl.load(sp_ + (3 + p1) * s_st, mask=cm & (p1 < 0) & hin, other=0.0))
        n2 = tl.where(p2 >= 0, tl.load(rp + (ss + p2).to(tl.int64) * RAWW, mask=cm & (p2 >= 0), other=0.0),
                      tl.load(sp_ + (3 + p2) * s_st, mask=cm & (p2 < 0) & hin, other=0.0))
        tl.debug_barrier()  # every read of the old state precedes the stores
        tl.store(sp_, n0, mask=cm)
        tl.store(sp_ + s_st, n1, mask=cm)
        tl.store(sp_ + 2 * s_st, n2, mask=cm)


# ------------------------------------------------------------------------------------------------ CV host side
def qkvz_conv(x, qw, qs, conv_w, conv_state, qsl, cache_indices, has_init, a, b, A_log, dt_bias, *, nseq,
              ckpt_offsets=None, hk=16, hv=32, launch=(128, 128, 32, 4, 4), group_m=8, sqv=0, exact_l2=True,
              gate_f32=False, shift=0, spv=0, ftz=False, g_exp=True, beta_scale=1.0, null_id=0, do_state=True,
              run_fix=True, run_tail=True, epi=0, abl=0, split=False, tiles_only=None, split_min=0):
    """In place of mixed_qkvz = in_proj_qkvz(x) + gdn_prefill_conv(mixed_qkvz[:, :8192], ...).
    x [M, 2048] BF16; qw INT8 [12288, 2048], qs fp32 [12288]; conv_w [8192, 4]; conv_state (lines, 8192, >=3) view
    (updated in place); qsl int32 [nseq + 1]; a, b [M, 32] (strided views of in_proj_ba's output are fine).
    Returns q, k [M, 16, 128], v [M, 32, 128], z [M, 4096] BF16 (or sigmoid(z) fp32 when gate_f32), g, beta fp32
    [M, 32], raw [M, 8192] (only the rows K2 keeps are written)."""
    M, K = x.shape
    qkvw = (2 * hk + hv) * D
    k_off, v_off, z_off = M * hk * D, 2 * M * hk * D, 2 * M * hk * D + M * hv * D
    out = torch.empty(z_off + M * hv * D, dtype=torch.bfloat16, device=x.device)
    q = out[:k_off].view(M, hk, D)
    k = out[k_off:v_off].view(M, hk, D)
    v = out[v_off:z_off].view(M, hv, D)
    z = out[z_off:].view(M, hv * D)
    gate = torch.empty(M, hv * D, dtype=torch.float32, device=x.device) if gate_f32 else out
    raw = torch.empty(M, qkvw, dtype=torch.bfloat16, device=x.device)
    bm, bn, bk, warps, stages = launch
    assert bn == D and x.stride(1) == 1 and qw.shape == ((2 * hk + 2 * hv) * D, K)
    cko = ckpt_offsets if ckpt_offsets is not None else qsl
    # CV5: split -> two launches, q / k tiles (TILES 1) then v / z tiles (TILES 2); tiles_only times one of them
    if split or tiles_only or (split_min and M >= split_min):  # CV6: split from split_min rows
        parts = [tiles_only] if tiles_only else [1, 2]
    else:
        parts = [0]
    for tiles in parts:
        ntile = {0: qw.shape[0] // bn, 1: 2 * hk, 2: 2 * hv}[tiles]
        grid = (triton.cdiv(M, bm) * ntile,)
        _qkvz_conv_kernel[grid](x, qw, qs, conv_w, out, gate, raw, qsl, cko, nseq, M, K, x.stride(0), qw.stride(0),
                                raw.stride(0), k_off, v_off, z_off, BM=bm, BN=bn, BK=bk, GROUP_M=group_m, HK=hk,
                                HV=hv, SQV=sqv, EXACT_L2=exact_l2, GATE_F32=gate_f32, SHIFT=shift,
                                RCM={2: "", 3: ".ca"}.get(shift, ".cg"),
                                HAS_CKO=ckpt_offsets is not None, EPI=epi, A_NOCONV=bool(abl & 1),
                                A_NOL2=bool(abl & 2), A_NORAW=bool(abl & 4), A_BARE=bool(abl & 8), TILES=tiles,
                                num_warps=warps, num_stages=stages)
    nt = triton.cdiv(M, bm)
    if run_fix:  # K2b after K2 (overwrites K2's edge rows), before K3 (reads the old conv state)
        conv_fix(raw, conv_w, conv_state, out, qsl, cache_indices, has_init, nseq, M, k_off, v_off, hk=hk, hv=hv,
                 tbm=bm, nt=nt, sqv=sqv, exact_l2=exact_l2)
    g = beta = None
    if run_tail:
        g, beta = gdn_tail(a, b, A_log, dt_bias, raw, conv_state, qsl, cache_indices, has_init, nseq, M, hv=hv,
                           spv=spv, ftz=ftz, g_exp=g_exp, beta_scale=beta_scale, null_id=null_id, do_state=do_state)
    return q, k, v, (gate if gate_f32 else z), g, beta, raw


def conv_fix(raw, conv_w, conv_state, out, qsl, cache_indices, has_init, nseq, M, k_off, v_off, *, hk=16, hv=32,
             tbm=128, nt=None, sqv=0, exact_l2=True, all_rows=False):
    nt = triton.cdiv(M, tbm) if nt is None else nt
    groups = triton.cdiv(M, 3) if all_rows else nt + nseq
    ci = cache_indices
    _conv_fix_kernel[(groups, 2 * hk + hv)](raw, conv_w, conv_state, out, qsl, ci, has_init, nseq, nt, M,
                                             raw.stride(0), k_off, v_off, ci.stride(0), conv_state.stride(0),
                                             conv_state.stride(1), conv_state.stride(2), TBM=tbm, HK=hk, HV=hv,
                                             SQV=sqv, EXACT_L2=exact_l2, ALL_ROWS=all_rows, num_warps=4)


def gdn_tail(a, b, A_log, dt_bias, raw, conv_state, qsl, cache_indices, has_init, nseq, M, *, hv=32, spv=0,
             ftz=False, g_exp=True, beta_scale=1.0, null_id=0, do_state=True, rb=64, cb=1024):
    g = torch.empty(M, hv, dtype=torch.float32, device=a.device)
    beta = torch.empty(M, hv, dtype=torch.float32, device=a.device)
    nrb = triton.cdiv(M, rb)
    dim = raw.shape[1]
    ncb = triton.cdiv(dim, cb)
    ci = cache_indices
    grid = (nrb + (nseq * ncb if do_state else 0),)
    _gdn_tail_kernel[grid](a, b, A_log, dt_bias, g, beta, raw, conv_state, qsl, ci, has_init, M, raw.stride(0),
                           a.stride(0), b.stride(0), ci.stride(0), conv_state.stride(0), conv_state.stride(1),
                           conv_state.stride(2), null_id, float(beta_scale), nrb, ncb, RB=rb, HV=hv, CB=cb, DIM=dim,
                           G_EXP=g_exp, SPV=spv, FTZ=ftz, DO_STATE=do_state, num_warps=4)
    return g, beta


# ------------------------------------------------------------------------------------------------ GN
@triton.jit(do_not_specialize=["M"])
def _gdn_rstd_kernel(x_ptr, rstd_ptr, stride_x_tok, M, eps, N: tl.constexpr, BLOCK_N: tl.constexpr,
                     ROWS_PER_BLOCK: tl.constexpr, NH: tl.constexpr):
    # the x path of vllm/models/qwen3_5/common/fused_gdn_gated_norm.py, line for line, storing rstd [M, NH]
    row_start = tl.program_id(0) * ROWS_PER_BLOCK
    head = tl.program_id(1)
    rows = row_start + tl.arange(0, ROWS_PER_BLOCK)
    cols = tl.arange(0, BLOCK_N)
    row_mask = rows[:, None] < M
    col_mask = cols[None, :] < N
    mask = row_mask & col_mask
    x_ptrs = x_ptr + rows[:, None] * stride_x_tok + head * N + cols[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    xbar = tl.where(mask, x, 0.0)
    var = tl.sum(xbar * xbar, axis=1) / N
    rstd = tl.rsqrt(var + eps)
    tl.store(rstd_ptr + rows * NH + head, rstd, mask=rows < M)


def gdn_rstd(x, nh=32, eps=1e-6, rows_per_block=None):
    """x [M, nh * 128] contiguous rows (the GDN core output). rows_per_block: the norm's calc_rows_per_block(M)."""
    M = x.shape[0]
    if rows_per_block is None:
        from vllm.third_party.flash_linear_attention.ops.layernorm_guard import calc_rows_per_block
        rows_per_block = calc_rows_per_block(M, x.device)
    rstd = torch.empty(M, nh, dtype=torch.float32, device=x.device)
    _gdn_rstd_kernel[(triton.cdiv(M, rows_per_block), nh)](x, rstd, x.stride(0), M, eps, N=D, BLOCK_N=D,
                                                          ROWS_PER_BLOCK=rows_per_block, NH=nh, num_warps=1)
    return rstd


@triton.jit
def _w8_gemm_gnorm_kernel(X, RSTD, NW, G, Q, S, Y, M, N, K, SX, SG, SQ, SY,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr,
                          NH: tl.constexpr, HD: tl.constexpr, GATE_F32: tl.constexpr):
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
    rm64 = rm.to(tl.int64)
    xp = X + rm64[:, None] * SX + rk[None, :]
    gp = G + rm64[:, None] * SG + rk[None, :]
    qp = Q + rn[None, :].to(tl.int64) * SQ + rk[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        am = (rm[:, None] < M) & (rk[None, :] + k0 < K)
        x = tl.load(xp, am, other=0.0)
        r = tl.load(RSTD + rm64 * NH + k0 // HD, rm < M, other=0.0)
        nw = tl.load(NW + (k0 % HD) + rk).to(tl.float32)
        y = x.to(tl.float32) * r[:, None] * nw[None, :]  # the norm kernel's `x * rstd[:, None] * w[None, :]`
        if GATE_F32:
            y = y * tl.load(gp, am, other=0.0)
        else:
            y = y * tl.sigmoid(tl.load(gp, am, other=0.0).to(tl.float32))  # `y *= tl.sigmoid(z)`
        w = tl.load(qp, (rn[None, :] < N) & (rk[:, None] + k0 < K), other=0)
        acc += tl.dot(y.to(x.dtype), w.to(x.dtype))
        xp += BK
        gp += BK
        qp += BK
    s = tl.load(S + rn, rn < N, other=0.0)
    acc = acc * s[None, :]
    tl.store(Y + rm64[:, None] * SY + rn[None, :], acc.to(Y.dtype.element_ty), (rm[:, None] < M) & (rn[None, :] < N))


def w8_gemm_gnorm(o, rstd, norm_w, gate_or_z, q, s, *, gate_f32, launch=(128, 128, 32, 4, 4), group_m=8, out=None):
    """out_proj(gated_rms_norm(o, z)) with the norm in the prologue. o [M, 4096] BF16; rstd [M, 32] fp32 (gdn_rstd);
    gate_or_z: sigmoid(z) fp32 [M, 4096] (gate_f32) or z BF16 (row stride free); q INT8 [2048, 4096]."""
    m, k = o.shape
    n = q.shape[0]
    bm, bn, bk, warps, stages = launch
    assert D % bk == 0 and o.stride(1) == 1 and gate_or_z.stride(1) == 1
    if out is None:
        out = torch.empty((m, n), dtype=o.dtype, device=o.device)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _w8_gemm_gnorm_kernel[grid](o, rstd, norm_w, gate_or_z, q, s, out, m, n, k, o.stride(0), gate_or_z.stride(0),
                                q.stride(0), out.stride(0), BM=bm, BN=bn, BK=bk, GROUP_M=group_m, NH=rstd.shape[1],
                                HD=D, GATE_F32=gate_f32, num_warps=warps, num_stages=stages)
    return out
