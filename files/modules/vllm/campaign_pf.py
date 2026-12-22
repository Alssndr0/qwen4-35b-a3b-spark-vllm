# New file in github.com/Alssndr0/qwen4-35b-a3b-spark-vllm (Apache-2.0), loaded by vLLM as vllm/campaign_pf.py; see PATCHES.md.
# Campaign module (campaign 2, prefill line, DECISIONS 2026-12-08 18:20; pf-v10: + HUMD; pf-v11: + HCF2; pf-v13: + K1W; pf-v17: + SKE; pf-v18: + HG2; pf-v19: + HG2T; pf-v20: + QSALO). Not part of vLLM.
"""Exact prefill items for Qwen4Exp (NVIDIA variant) on sm_12x, prefill rows only.

HCF: HC chain of one GatedResidual.combine_and_mix call, for M >= VP_PF_MINM rows (default 512):
  today   combine+norm (writes out AND y) -> cuBLAS down GEMM (reads y) -> hc_silu -> up + gate mix (reads y)
  here    combine (writes out + per-stream 1/rms, no y) -> Triton down GEMM that rebuilds y in its prologue and
          applies the hc SiLU in its epilogue -> up + gate mix that rebuilds y from out.
  Bitwise vs today: out, 1/rms, y (same expression), SiLU of a given bf16 down output, the mix for a given low-rank
  input. Summation order changes only in the down GEMM (Triton tl.dot instead of cuBLAS nvjet).
PF1: last-layer crop (state only; model.py reads crop_rows()).
GNZ (pf-v2): GDN gated RMS norm reads z with its token stride from the packed qkvz projection (the image's own
  models/qwen3_5/common/fused_gdn_gated_norm.py, written by vLLM as "FLA-equivalent") instead of FLA's rmsnorm_fn, whose
  input_guard copies z contiguous (62 instances, 62 ms per 26.4K prefill). Same tile (4 rows x 128, 1 warp), same
  loads and arithmetic, so bitwise by construction; kernels/bench_gnz_vllm.py checks it. Rows < VP_PF_MINM and the
  switched-off arm run today's call op for op.
DET (pf-v4): sort each prefill row's selected QSA block ids ascending (valid first, -1 last) before the attention, so
  cake sums in a run-independent order (persistent_topk's output order is the suspect for the in-boot A/A KL floor).
  Same selected set; summation order changes vs today (class T). Live key "det". DECISIONS 2026-12-08 18:16.
SILU (pf-v6, kernels/pf-silu): the routed experts' Marlin GEMM1 (gate|up) and silu_and_mul as one Marlin launch
  with SiLU-and-mul in the epilogue of its data-parallel tiles, plus a small kernel that finishes the stream-K tail
  rows (written gate|up to intermediate_cache1 as today), for prefill calls (rows >= VP_PF_SILU_MINM, never while a
  CUDA graph is being captured). GEMM2 and moe_sum stay today's calls. Same grid, tiles, K split and fp32 reduction
  as today's GEMM1 and the same SiLU instruction sequence as torch.ops._C.silu_and_mul, so bitwise for a given
  packing (kernels/pf-silu/bench_pf_silu.py, run 2 2026-12-08: 117 cases x 5 reps). Hook: vLLM's
  experts/marlin_moe._fused_marlin_moe, installed by late_install(); the op comes from VP_PF_SILU_SO (pf_marlin.so).
  Live key "silu".
SKE (pf-v17, kernels/pf-silu2, DECISIONS 2026-12-09 SKE): with "ske" on, the SILU path's GEMM1 launch takes a
  128-thread 64x128-tile, 3-stage, 2-CTA/SM instance whose stream-K split reproduces the 256-thread 64x256 instance's
  (CTA pair 2b, 2b+1 does wide CTA b's stream-K work on its two column halves; locks and C_tmp slots 2 * slot + half;
  the tail kernel gets the wide grid and n_tiles), so every output element sums the same K partials in the same order:
  bitwise by test (kernels/pf-silu2/results/s1.log, 30 cases; the ske = 0 path is SASS-identical to pf_marlin.so).
  Only when today's plan is that 256-thread instance at 1 CTA / SM (block_size_m 64) and the call has
  >= VP_PF_SKE_MINM rows (default 8192: rung 1 measured G1 at 0.967 / 0.963 x at 8,192 / 16,384 rows but 0.992 /
  0.998 at 4,096 / 1,024, a gain the serve A/B cannot resolve); else today's plan. The op
  comes from VP_PF_SKE_SO (pf_marlin2.so); unset or unloadable: one "VP-PF: ske unavailable" line, the SILU op as
  before. With the op loaded, "ske" off runs pf_marlin2 with ske = 0 (the stock plan). Live key "ske".
DPACK (pf-v5, kernels/pf-det): deterministic MoE packing. Stock fused_marlin_moe packs rows per expert with
  moe_align_block_size, whose placement kernel takes each row's slot with an atomicAdd, so the row order inside an
  expert's padded blocks changes from call to call; Marlin's data-parallel and stream-K tail tiles then sum some rows'
  fp32 partials in a different grouping, and the routed MoE output bits change run to run (pf-v5 taps: the first
  divergent tensor of two identical requests is L00.mlp.experts, with identical router top-k). dpack_align returns
  the same buffers (sorted_token_ids, expert_ids, num_tokens_post_padded: same sizes, same per-expert padded segments,
  padding id numel, -1 tail) with each expert's rows in ascending flat order (counting sort: per-chunk histograms,
  one prefix scan, a stable in-chunk sort). That is one of the orders stock can produce (class T). Live key "dpack",
  for MoE calls with >= VP_PF_DPACK_MINM rows (default 257: every eager forward; CUDA graphs are <= 256 rows).
QSA2 / QSA4 (pf-v7, kernels/pf-qsa): grouped-row QSA NVFP4 prefill attention: G = 2 (D1) or 4 (D2) adjacent rows per
  CTA share each decoded K/V tile over the sorted union of their selected blocks (pfqsa.py, FlashInfer cake ecb46 fork,
  Apache-2.0). Same decode, scaling, masking, exp2, P -> BF16 and epilogue as cake; token order (sorted union) and so
  the running-max grouping and the FP32 summation order differ (class T; rung 1 2026-12-08: bitwise vs cake on
  duplicated rows, error vs FP64 x0.9995-x1.0011 of cake's, x5 run to run). Prefill calls >= VP_PF_QSA_MINM rows
  (default 4096, the measured range); live keys "qsa2" and "qsa4" (qsa4 wins when both are on). Module from
  VP_PF_QSA_DIR (sys.path), libraries PF_QSA_SO / PF_QSA_SO_G4; unloadable: one log line, today's path.
QSA dump (pf-v2, measurement only): VP_PF_DUMP=<dir>; live key "dump": N saves the next N prefill QSA calls'
  block ids (int32 [rows, 512]), positions and request ids to <dir>/qsa-NNN.npz (once per new N), for the pair-union overlap study.

TAPS (pf-v5, diagnostic only, kernels/pf-det): with VP_PF_TAPS=1, live key "taps": N (a new value) arms the next N
  prefill forwards (rows >= VP_PF_TAP_MINM, default 300) to record an exact per-row hash (bit pattern as integers:
  sum and column-weighted sum, int64) of every tapped tensor (layer boundaries, HC outputs, mixer and MoE internals,
  caches written, selections, logits), in execution order, to VP_PF_TAPDIR (default /cache/pf-taps): taps-NNN.json
  (names, rows, totals, meta) + taps-NNN.npz (per-row hashes). The next VP_PF_TAP_LOGITS (default 4) compute_logits
  calls after an armed forward are written as taps-NNN-logits-K. Two identical requests then show the first
  divergent op. Off (not armed), every tap is one dict lookup.

HCF2 (pf-v11, the pf-v3 chain): with "hcf2" on (and "hcf" on), prefill HC calls of >= VP_PF_HCF2_MINM rows (default
  512) run K1 (combine, 1/rms) / K2 (split-K down GEMM, y rebuilt in the prologue, SiLU epilogue, deterministic
  last-CTA reduction) / K3 (up + gate mix, y rebuilt; bitwise today's mix) per strip of VP_PF2_STRIP rows, K1 of the
  next strip overlapped on a second stream (VP_PF2_AHEAD, VP_PF2_PRIO, VP_PF2_K1P). out, 1/rms, y, SiLU, mix: bitwise;
  the down GEMM's summation order changes (class T). One down launch for every strip size (batch invariant).

HCF-T (pf-v12, kernels/pf-dn): with "hcft" on (and "hcf" on, "hcf2" off), HCF's K2 runs as the DN kernel (the 256
  low-rank columns split into N blocks, grid ordered row tile major; each element keeps K2's single sequential K
  chain, y rebuild and epilogue) on a launch table by rows (VP_PF_DNT, "maxrows:bm,dn,bk,warps,stages;..."), and K3
  (unchanged code) on VP_PF_K3T. Bitwise HCF by construction and by test (DECISIONS 2026-12-08, HCF-T).

K1W (pf-v13, kernels/pf-wf, DECISIONS 2026-12-08 23:28): with "wf" on (and "humd", "hcf" on, "hcf2" off), a MoE call
  of >= the HCF threshold rows skips WSUM in the HUMD moe_sum hook and records (output, humming rows, top-k weights,
  ids, gs_m, S); the next HCF call whose routed block output is that tensor runs K1 as K1W (the routed tile rebuilt
  from the rows with WSUM's arithmetic, then K1's code for the HC streams: bitwise by construction and by test).
  Every other reader runs WSUM into the recorded output first (wf_flush: stock combine / combine_and_mix, PLE's
  combine, HCF2, a record still open at the next MoE call). Never while taps are armed.

CV4 (pf-v16, kernels/pf-cv4, DECISIONS 2026-12-09 CV4-CV6): with "cv4" on (and "cv"), K2 runs the EPI 3 epilogue and,
  from VP_PF_CV4_T rows (default 2048), two launches (q / k tiles, v / z tiles). Bitwise by test (results/e1-e3.log).
HG2 (pf-v18, kernels/pf-hg2, DECISIONS 2026-12-09 HG2): with "hg2" on (and "humd"), HUMD's humming GEMM2 for calls of
  >= VP_PF_HG2_MINR routed rows (default 32768 = 4,096 tokens x top-8) takes the block-64 tuning entry with the
  overrides in VP_PF_HG2 (JSON, e.g. {"raster_group_m": 8}; campaign_humd.build makes the "t64h" tuning). No stream-K,
  warp_k == block_k: every output element keeps its K chain, so bitwise by construction and by test (results/g1.log).
HG2T (pf-v19, kernels/pf-hg2 rung 1c, DECISIONS 2026-12-09 HG2T): with "hg2t" on (and "humd"), HUMD's GEMM2 calls of
  > 11,008 routed rows take the VP_PF_HG2T band table ([[lo, hi, overrides], ...]: rg4c2s2 / rg8c2s2 / rg16 by rows;
  campaign_humd.build makes "t64t"); takes precedence over hg2. Bitwise by construction and by test (results/g3.log).
QSALO (pf-v20, kernels/pf-qsalo rung 1, DECISIONS 2026-12-09 QSALO): with "qsalo" on (and "qsa4"), QSA4 (the same G4
  union + kernel) runs on prefill QSA calls from VP_PF_QSA_LO rows instead of VP_PF_QSA_MINM (4,096). Class T (sorted-
  union summation order, as QSA4). pfqsa's own floor PF_QSA_MIN_ROWS must be <= VP_PF_QSA_LO (the config sets both).
CV3 (pf-v15, kernels/pf-cv3, DECISIONS 2026-12-09 CV3): with "cv3" on (and "cv"), K2 (_qkvz_conv_kernel) launches with
  VP_PF_CV3_LAUNCH ("bm,bn,bk,warps,stages", BM = BN = 128) instead of (128, 128, 32, 4, 4): more warps per tile so the
  epilogue no longer spills; bitwise by test (kernels/pf-cv3/results/d1.log). K2b's edge rows follow BM (unchanged).

Switches: VP_PF="hcf,crop,gnz,det,silu,dpack,qsa2,qsa4,w8pf,cv" (default on items), VP_PF_LIVE=<json> re-read every 0.25 s ({"hcf":0|1,...}),
VP_PF_MINM (rows), VP_PF_DOWN="bm,bk,warps,stages", VP_PF_MIX="bm,bn,bk,warps,stages".
SILU (pf-v6): VP_PF_SILU_SO (path of pf_marlin.so; unset or unloadable: one "VP-PF: silu unavailable" line, today's
path), VP_PF_SILU_MINM (rows, default 512).
SKE (pf-v17): VP_PF_SKE_SO (path of pf_marlin2.so), VP_PF_SKE_MINM (rows, default 8192).
"""
import atexit
import json
import os
import sys
import threading
import time

import torch

from vllm.triton_utils import tl, triton

_AVAIL = set(os.environ.get("VP_PF", "").split(","))
_ITEMS = {k: (k in _AVAIL) for k in ("hcf", "crop", "gnz", "det", "silu", "dpack", "qsa2", "qsa4", "w8pf", "cv", "tfix",
                                     "humd", "hcf2", "hcft", "wf", "cv3", "cv4", "ske", "hg2", "hg2t", "qsalo")}
_LIVE = os.environ.get("VP_PF_LIVE", "")
_MINM = int(os.environ.get("VP_PF_MINM", "512"))
# HCF only from 3072 rows (DECISIONS 2026-12-08 18:12 amendment: rung 1 measured the chain 1.76x slower at 512 rows,
# +9 % at 1344, -4.5 % at 4096, -11 % at 8192 and 16384)
_HCF_MINM = int(os.environ.get("VP_PF_HCF_MINM", "3072"))
_DOWN = tuple(int(x) for x in os.environ.get("VP_PF_DOWN", "64,64,8,3").split(","))
_MIX = tuple(int(x) for x in os.environ.get("VP_PF_MIX", "32,256,32,4,3").split(","))
# HCF2 (pf-v11, the pf-v3 chain): strips of _STRIP rows (L2-resident `out` between K1 and K2 / K3), split-K down
# GEMM with a deterministic last-CTA reduction, K1 of strip i+1 overlapped with K2 / K3 of strip i. Defaults = the
# pf-v3 explore-2 picks (logs/hcf2-explore-2.log) with ONE down launch for every strip size, so a row's summation
# order never depends on the call (strips of <= 512 rows all take KS = 4).
_HCF2_MINM = int(os.environ.get("VP_PF_HCF2_MINM", "512"))
_STRIP = int(os.environ.get("VP_PF2_STRIP", "512"))
_AHEAD = int(os.environ.get("VP_PF2_AHEAD", "1"))
_DOWN2 = os.environ.get("VP_PF2_DOWN", "64,64,4,8,3")  # "bm,bk,ks,warps,stages" or a rows table (see _parse_launch)
_MIX2 = os.environ.get("VP_PF2_MIX", "128,32,32,8,3")  # "bm,bh,bk,warps,stages" or a rows table
_EV2 = int(os.environ.get("VP_PF2_EV", "31"))
_K1ROW = os.environ.get("VP_PF2_K1ROW", "0") != "0"
_K1P = int(os.environ.get("VP_PF2_K1P", "48"))
_PRIO = os.environ.get("VP_PF2_PRIO", "1") != "0"
_STRIP_MINM = int(os.environ.get("VP_PF2_STRIP_MINM", "0"))
_st = {"hcf": 0, "hcf_off": 0, "crop": 0, "crop_off": 0, "gnz": 0, "gnz_off": 0, "det": 0, "det_off": 0, "dumped": 0, "flips": 0,
       "silu": 0, "silu_off": 0, "silu_skip": 0, "dpack": 0, "dpack_off": 0, "qsa2": 0, "qsa4": 0, "qsa_off": 0, "w8pf": 0, "cv": 0, "cv_off": 0, "cv_skip": 0,
       "tfix": 0, "tfix_off": 0, "humd": 0, "humd_off": 0, "humd_skip": 0, "humd_lost": 0, "humd_align": 0, "hcf2": 0, "hcft": 0,
       "vphc": 0, "wf": 0, "wf_defer": 0, "wf_flush": 0, "wf_mismatch": 0, "wf_stale": 0, "cv3": 0, "cv4": 0,
       "ske": 0, "ske_off": 0, "ske_na": 0, "hg2": 0, "hg2_off": 0, "hg2t": 0, "qsalo": 0, "qsalo_off": 0}
_DUMPDIR = os.environ.get("VP_PF_DUMP", "")
_DUMP = {"left": 0, "gen": None, "n": 0}
_CROP = {"rows": None}
_VP = bool(os.environ.get("VP_WEIGHTS"))  # this recipe's own weight files (vp_weights.py)


def _log(msg):
    print(f"VP-PF: {msg}", flush=True)


def _report(final=False):
    _log(f"hcf calls {_st['hcf']} (of which hcf2 {_st['hcf2']}, hcft {_st['hcft']}, switched off {_st['hcf_off']}), crop {_st['crop']} (off {_st['crop_off']}), "
         f"gnz {_st['gnz']} (off {_st['gnz_off']}), det {_st['det']} (off {_st['det_off']}), "
         f"silu {_st['silu']} (off {_st['silu_off']}, skip {_st['silu_skip']}{'' if _SILU['ok'] else ', unavailable'}; "
         f"ske {_st['ske']} (off {_st['ske_off']}, n/a {_st['ske_na']}{'' if _SKE['ok'] else ', unavailable'})), "
         f"dpack {_st['dpack']} (off {_st['dpack_off']}), qsa2 {_st['qsa2']} qsa4 {_st['qsa4']} (off {_st['qsa_off']}; qsalo {_st['qsalo']} (off {_st['qsalo_off']})"
         f"{'' if _QSA['ok'] else ', unavailable'}), w8pf {_st['w8pf']}{'' if _W8['ok'] else ' (unavailable)'}, cv {_st['cv']} (cv3 {_st['cv3']}, cv4 {_st['cv4']}, off {_st['cv_off']}, skip {_st['cv_skip']} {_CV['skips']}), qsa dumped {_st['dumped']}, "
         f"tfix {_st['tfix']} (off {_st['tfix_off']}, repaired rows {_tfix_rows()}{'' if _TF['ok'] else ', unavailable'}), "
         f"humd {_st['humd']} (off {_st['humd_off']}, skip {_st['humd_skip']}, own align {_st['humd_align']}, lost "
         f"{_st['humd_lost']}{'' if _HD['ok'] else ', unavailable'}; hg2 {_st['hg2']} (off {_st['hg2_off']}), hg2t {_st['hg2t']}), "
         f"wf {_st['wf']} (deferred {_st['wf_defer']}, flushed {_st['wf_flush']}, mismatch {_st['wf_mismatch']}, "
         f"stale {_st['wf_stale']}), "
         f"flips {_st['flips']}, items {_ITEMS}{' (exit)' if final else ''}")


def _poller():
    def loop():
        last = None
        while True:
            try:
                with open(_LIVE) as f:
                    d = json.load(f)
                v = {k: bool(int(d.get(k, int(_ITEMS[k])))) for k in _ITEMS}
                t = int(d.get("taps", 0))
                if _TAPS_ON and t != _TAP["gen"]:
                    if _TAP["gen"] is not None and t > 0:
                        _TAP["left"] = t
                        _log(f"taps armed: next {t} prefill forwards -> {_TAPDIR}")
                    _TAP["gen"] = t
                g = int(d.get("dump", 0))
                if _DUMPDIR and g != _DUMP["gen"]:
                    if _DUMP["gen"] is not None and g > 0:
                        _DUMP["left"] = g
                        _log(f"qsa dump armed: next {g} prefill calls -> {_DUMPDIR}")
                    _DUMP["gen"] = g
            except Exception:  # missing or partial file: keep the current arms
                v = dict(_ITEMS)
            if v != _ITEMS or last is None:
                if last is not None:
                    _st["flips"] += 1
                _ITEMS.update(v)
                _w8_sync()
                _log(f"live switch -> {_ITEMS}")
                _report()
                last = dict(v)
            time.sleep(0.25)

    threading.Thread(target=loop, name="vp-pf-live", daemon=True).start()


def hcf_wanted(m):
    if m < (_HCF2_MINM if _ITEMS["hcf2"] else _HCF_MINM):
        return False
    if not _ITEMS["hcf"]:
        _st["hcf_off"] += 1
        return False
    return True


# ---------------------------------------------------------------------------------------------------------------
# K1: combine without the y store. Same program layout, loads and arithmetic as ops/hc.py _hc_combine_norm_kernel
# (so `out` and the 1/rms are the same bits); stores 1/rms per (row, stream) in fp32 instead of y.
@triton.jit
def _pf_combine_kernel(block_ptr, res_ptr, inj_ptr, shared_ptr, gate_ptr, out_ptr, rrms_ptr,
                       stride_block, stride_res, stride_inj, stride_shared, stride_out,
                       HC_DIM: tl.constexpr, HC: tl.constexpr, EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)
    pid = tl.program_id(0)
    row = (pid // HC).to(tl.int64)
    stream = pid % HC
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    tile_ids = tl.arange(0, NUM_TILES_PAD)
    offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    if inj_ptr is not None:
        inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    if shared_ptr is not None:
        shared = tl.load(shared_ptr + row * stride_shared + offs_inner, mask_inner, other=0.0)
        gate = tl.sigmoid(tl.load(gate_ptr + row).to(tl.float32))
        block = block.to(tl.float32) + gate * shared.to(tl.float32)
    if inj_ptr is not None:
        inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
        block = block.to(tl.float32) * tl.sum(tl.where(offs_hc == stream, inj, 0.0))
    out = (res.to(tl.float32) + block.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)
    out = out.to(tl.float32)
    sum_sq = tl.sum(tl.sum(out * out, axis=1), axis=0)
    rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)
    tl.store(rrms_ptr + row * HC + stream, rrms)


# K2: down (+ inject) GEMM with the norm rebuilt in the prologue and hc_silu in the epilogue.
# y = out * rrms; y += y * w, rounded to bf16 (the expression and rounding point of _hc_combine_norm_kernel).
# Low-rank columns: bf16(acc) / HC, x * sigmoid(x), bf16 (hc_silu). Inject columns: bf16(acc) (the linear's output).
@triton.jit
def _pf_down_kernel(out_ptr, rrms_ptr, w_ptr, wd_ptr, low_ptr, inj_ptr, M, stride_out, stride_wd,
                    HC_DIM: tl.constexpr, HC: tl.constexpr, RANK: tl.constexpr, NINJ: tl.constexpr,
                    BM: tl.constexpr, BK: tl.constexpr, HAS_INJ: tl.constexpr):
    K: tl.constexpr = HC * HC_DIM
    pid = tl.program_id(0)
    rows = (pid * BM + tl.arange(0, BM)).to(tl.int64)
    rmask = rows < M
    k = tl.arange(0, BK)
    n_low = tl.arange(0, RANK)
    n_inj = tl.arange(0, 16)
    acc = tl.zeros((BM, RANK), tl.float32)
    acc_i = tl.zeros((BM, 16), tl.float32)
    for kb in range(0, K, BK):
        s = kb // HC_DIM
        r = tl.load(rrms_ptr + rows * HC + s, rmask, other=0.0)
        o = tl.load(out_ptr + rows[:, None] * stride_out + (kb + k)[None, :], rmask[:, None], other=0.0)
        w = tl.load(w_ptr + kb + k)
        y = o.to(tl.float32) * r[:, None]
        y += y * w.to(tl.float32)[None, :]
        a = y.to(out_ptr.dtype.element_ty)
        b = tl.load(wd_ptr + n_low[None, :] * stride_wd + (kb + k)[:, None])
        acc = tl.dot(a, b, acc)
        if HAS_INJ:
            bi = tl.load(wd_ptr + (RANK + n_inj)[None, :] * stride_wd + (kb + k)[:, None],
                         (n_inj < NINJ)[None, :], other=0.0)
            acc_i = tl.dot(a, bi, acc_i)
    x = acc.to(low_ptr.dtype.element_ty).to(tl.float32) / HC
    x = x * tl.sigmoid(x)
    tl.store(low_ptr + rows[:, None] * RANK + n_low[None, :], x, rmask[:, None])
    if HAS_INJ:
        tl.store(inj_ptr + rows[:, None] * NINJ + n_inj[None, :], acc_i, rmask[:, None] & (n_inj < NINJ)[None, :])


# K3: ops/hc.py _hc_up_gate_mix_triton_kernel with the xn load replaced by y rebuilt from out (same bits).
@triton.jit(do_not_specialize=["num_tokens"])
def _pf_upmix_kernel(lowrank, weight, out_ptr, rrms_ptr, w_ptr, output, num_tokens,
                     stride_lowrank_m: tl.constexpr, stride_lowrank_k: tl.constexpr, stride_weight_n: tl.constexpr,
                     stride_weight_k: tl.constexpr, stride_out_m: tl.constexpr, HIDDEN: tl.constexpr,
                     RANK: tl.constexpr, HC: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                     BLOCK_K: tl.constexpr):
    GROUP_M: tl.constexpr = 8
    tile = tl.program_id(0)
    num_m = tl.cdiv(num_tokens, BLOCK_M)
    num_h: tl.constexpr = HIDDEN // (BLOCK_N // HC)
    first_m = tile // (GROUP_M * num_h) * GROUP_M
    group_m = tl.minimum(num_m - first_m, GROUP_M)
    in_group = tile % (GROUP_M * num_h)
    tile_m = first_m + in_group % group_m
    tile_h = in_group // group_m

    rows = (tile_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    features = tile_h * (BLOCK_N // HC) + cols % (BLOCK_N // HC)
    gate_cols = cols // (BLOCK_N // HC) * HIDDEN + features
    k = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for block in range(RANK // BLOCK_K):
        offset = block * BLOCK_K + k
        a = tl.load(lowrank + rows[:, None] * stride_lowrank_m + offset[None, :] * stride_lowrank_k,
                    rows[:, None] < num_tokens, other=0)
        w = tl.load(weight + gate_cols[:, None] * stride_weight_n + offset[None, :] * stride_weight_k)
        acc = tl.dot(a, tl.trans(w), acc)

    gate = tl.sigmoid(acc.to(output.dtype.element_ty).to(tl.float32))
    o = tl.load(out_ptr + rows[:, None] * stride_out_m + gate_cols[None, :], rows[:, None] < num_tokens, other=0)
    r = tl.load(rrms_ptr + rows[:, None] * HC + (cols // (BLOCK_N // HC))[None, :], rows[:, None] < num_tokens,
                other=0.0)
    nw = tl.load(w_ptr + gate_cols)
    y = o.to(tl.float32) * r
    y += y * nw.to(tl.float32)[None, :]
    x = y.to(output.dtype.element_ty).to(tl.float32)
    gate = tl.permute(tl.reshape(gate, (BLOCK_M, HC, BLOCK_N // HC)), (0, 2, 1))
    x = tl.permute(tl.reshape(x, (BLOCK_M, HC, BLOCK_N // HC)), (0, 2, 1))
    g_even, g_odd = tl.split(tl.reshape(gate, (BLOCK_M, BLOCK_N // HC, 2, 2)))
    x_even, x_odd = tl.split(tl.reshape(x, (BLOCK_M, BLOCK_N // HC, 2, 2)))
    g0, g2 = tl.split(g_even)
    g1, g3 = tl.split(g_odd)
    x0, x2 = tl.split(x_even)
    x1, x3 = tl.split(x_odd)
    mixed = tl.fma(g3, x3, tl.fma(g2, x2, tl.fma(g1, x1, g0 * x0))) / HC
    out_cols = tile_h * (BLOCK_N // HC) + tl.arange(0, BLOCK_N // HC)
    tl.store(output + rows[:, None] * HIDDEN + out_cols[None, :], mixed, rows[:, None] < num_tokens)


def pf_combine(residual, block_output, injection_logits, eps, hc_count):
    from vllm.models.qwen4_exp.nvidia.ops.hc import _split_block_output
    block, shared, shared_gate, stride_shared = _split_block_output(block_output)
    n, dim = residual.shape
    hc_dim = dim // hc_count
    assert block.shape == (n, hc_dim) and residual.stride(1) == 1 and block.stride(1) == 1
    if injection_logits is not None:
        assert injection_logits.shape == (n, hc_count) and injection_logits.stride(1) == 1
    out = residual.new_empty(residual.shape)
    rrms = torch.empty(n, hc_count, dtype=torch.float32, device=residual.device)
    _pf_combine_kernel[(n * hc_count,)](
        block, residual, injection_logits, shared, shared_gate, out, rrms, block.stride(0), residual.stride(0),
        injection_logits.stride(0) if injection_logits is not None else 0, stride_shared, out.stride(0),
        hc_dim, hc_count, EPS=eps, BLOCK_SIZE=512)
    return out, rrms


def pf_down(out, rrms, norm_w, w_down, rank, ninj, hc_count, launch=None):
    bm, bk, warps, stages = launch or _DOWN
    m = out.shape[0]
    low = out.new_empty(m, rank)
    inj = out.new_empty(m, ninj) if ninj else None
    assert norm_w.numel() == out.shape[1] and w_down.stride(1) == 1 and w_down.shape[1] == out.shape[1]
    _pf_down_kernel[(triton.cdiv(m, bm),)](
        out, rrms, norm_w, w_down, low, inj if ninj else low, m, out.stride(0), w_down.stride(0),
        out.shape[1] // hc_count, hc_count, rank, max(ninj, 1), bm, bk, ninj > 0, num_warps=warps, num_stages=stages)
    return low, inj


def pf_upmix(lowrank, out, rrms, norm_w, w_up, hc_count, launch=None):
    bm, bn, bk, warps, stages = launch or _MIX
    hidden = out.shape[1] // hc_count
    res = out.new_empty(out.shape[0], hidden)
    _pf_upmix_kernel[(triton.cdiv(out.shape[0], bm) * (out.shape[1] // bn),)](
        lowrank, w_up, out, rrms, norm_w, res, out.shape[0], *lowrank.stride(), *w_up.stride(), out.stride(0),
        hidden, lowrank.shape[1], hc_count, bm, bn, bk, num_warps=warps, num_stages=stages)
    return res


def hcf_combine_and_mix(mod, hidden_states, prev_block_output, prev_injection):
    """Hook entry (hyperconnection.py): HCF2 when its live key is on, else pf-v2's HCF."""
    if _ITEMS["hcf2"]:
        return hcf2_combine_and_mix(mod, hidden_states, prev_block_output, prev_injection)
    return hcf1_combine_and_mix(mod, hidden_states, prev_block_output, prev_injection)


from vllm import vp_prefill  # noqa: E402


def vp_combine_and_mix(mod, hidden_states, prev_block_output, prev_injection, w, wd, ninj):
    """HCF with the experts' weighted sum inside the combine (vp_prefill.combine)."""
    _st["vphc"] += 1
    hc, m = mod.hc_count, hidden_states.shape[0]
    rows, topk_w = wf_take(prev_block_output)
    out, rrms = vp_prefill.combine(hidden_states, prev_block_output, prev_injection, mod.config.rms_norm_eps, hc, rows, topk_w)
    low, inj = hcft_down(out, rrms, w, wd, mod.hc_lowrank, ninj, hc, _pick(_DNT, m))
    return out, pf_upmix(low, out, rrms, w, mod.input_mix_weight_up.weight, hc, _pick(_K3T, m)), inj


def hcf1_combine_and_mix(mod, hidden_states, prev_block_output, prev_injection):
    """GatedResidual.combine_and_mix for prefill rows (same returns: new multi-stream state, block input, inject)."""
    _st["hcf"] += 1
    if _st["hcf"] == 1:
        _log(f"first HCF call: M {hidden_states.shape[0]}, use_combine {mod.use_combine}, down {_DOWN}, mix {_MIX}")
    w = mod.hc_norm.weight
    if mod.use_combine:
        wd, ninj = mod.input_mix_weight_down_block_inject.weight, mod.hc_count
    else:
        wd, ninj = mod.input_mix_weight_down.weight, 0
    if _VP:
        return vp_combine_and_mix(mod, hidden_states, prev_block_output, prev_injection, w, wd, ninj)
    out, rrms = wf_combine(hidden_states, prev_block_output, prev_injection, mod.config.rms_norm_eps, mod.hc_count)
    if _ITEMS["hcft"]:
        _st["hcft"] += 1
        m = out.shape[0]
        low, inj = hcft_down(out, rrms, w, wd, mod.hc_lowrank, ninj, mod.hc_count, _pick(_DNT, m))
        block_input = pf_upmix(low, out, rrms, w, mod.input_mix_weight_up.weight, mod.hc_count, _pick(_K3T, m))
        return out, block_input, inj
    low, inj = pf_down(out, rrms, w, wd, mod.hc_lowrank, ninj, mod.hc_count)
    block_input = pf_upmix(low, out, rrms, w, mod.input_mix_weight_up.weight, mod.hc_count)
    return out, block_input, inj


# ---------------------------------------------------------------------------------------------------------------
# K1W (pf-v13, kernels/pf-wf/wf.py): K1 with the routed block output rebuilt from the humming GEMM2 rows with WSUM's
# arithmetic (campaign_humd._wsum_kernel), one program per row on K1's tile ([4, 512], 4 warps), the HC streams in
# turn. Both halves are the source kernels' expressions, copied: out and every 1/rms are K1's bits.
@triton.jit
def _wf_combine_kernel(R, W, IDS, GS, INV, res_ptr, inj_ptr, shared_ptr, gate_ptr, out_ptr, rrms_ptr,
                       stride_res, stride_inj, stride_shared, stride_out,
                       HC_DIM: tl.constexpr, HC: tl.constexpr, EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr,
                       TOPK: tl.constexpr, S: tl.constexpr):
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)
    row = tl.program_id(0).to(tl.int64)
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    tile_ids = tl.arange(0, NUM_TILES_PAD)
    offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    mask_inner = offs_inner < HC_DIM
    acc = tl.zeros([NUM_TILES_PAD, BLOCK_SIZE], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        w = tl.load(W + row * TOPK + k)
        e = tl.load(IDS + row * TOPK + k)
        g = tl.load(GS + e)
        wb = (w * g).to(tl.bfloat16)
        wl = wb.to(tl.float32) * INV
        rb = tl.load(R + (row * TOPK + k) * HC_DIM + offs_inner, mask_inner, other=0.0)
        ri = rb.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        ex = (ri >> 7) & 0xFF
        mt = ri & 0x7F
        sig = tl.where(ex == 0, mt, mt + 128)
        e2 = tl.where(ex == 0, 1, ex) - 134 + S
        pw = ((e2 + 127) << 23).to(tl.float32, bitcast=True)
        v = sig.to(tl.float32) * pw
        v = tl.where((ri >> 15) != 0, -v, v)
        p = (v * wl).to(tl.bfloat16)
        acc += p.to(tl.float32)
    block = acc.to(out_ptr.dtype.element_ty)
    if inj_ptr is not None:
        inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    if shared_ptr is not None:
        shared = tl.load(shared_ptr + row * stride_shared + offs_inner, mask_inner, other=0.0)
        gate = tl.sigmoid(tl.load(gate_ptr + row).to(tl.float32))
        block = block.to(tl.float32) + gate * shared.to(tl.float32)
    if inj_ptr is not None:
        inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
    for stream in tl.static_range(HC):
        offs = stream * HC_DIM + offs_inner
        res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
        bs = block
        if inj_ptr is not None:
            bs = block.to(tl.float32) * tl.sum(tl.where(offs_hc == stream, inj, 0.0))
        out = (res.to(tl.float32) + bs.to(tl.float32)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)
        out = out.to(tl.float32)
        sum_sq = tl.sum(tl.sum(out * out, axis=1), axis=0)
        rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)
        tl.store(rrms_ptr + row * HC + stream, rrms)


_WF = {"p": None}


def wf_defer(output, rows, topk_w, topk_ids, e):
    """HUMD moe_sum hook: True = WSUM deferred to the next HCF call (record kept), False = run WSUM now."""
    if _WF["p"] is not None:  # must never happen: the previous record had no reader
        _st["wf_stale"] += 1
        wf_flush()
    m = output.shape[0]
    if not (_ITEMS["wf"] and _ITEMS["hcf"] and not _ITEMS["hcf2"] and m >= max(_MINM, _HCF_MINM)
            and not _TAP["on"] and output.dim() == 2 and rows.is_contiguous() and topk_ids.is_contiguous()
            and topk_ids.dtype == torch.int32 and rows.shape == (m * topk_w.shape[1], output.shape[1])
            and topk_ids.shape == topk_w.shape and topk_w.shape[0] == m):
        return False
    _WF["p"] = (output, rows, topk_w, topk_ids, e["gs_m"], e["S"])
    _st["wf_defer"] += 1
    return True


def wf_flush():
    """Runs a deferred WSUM into its output (every reader but K1W calls this first)."""
    p = _WF["p"]
    if p is None:
        return
    _WF["p"] = None
    output, rows, topk_w, topk_ids, gs_m, S = p
    if gs_m is None:
        _plain_sum(output, rows, topk_w, topk_ids)
    else:
        _HS.wsum(rows, topk_w, topk_ids, gs_m, output, S)
    _st["wf_flush"] += 1


def _plain_sum(output, rows, topk_w, topk_ids):
    from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
    moe_fused_mul_sum(inputs=rows.view(*topk_w.shape, output.shape[1]), topk_weights=topk_w, topk_ids=topk_ids, expert_map=None, outputs=output)


def vp_sum(output, rows, topk_w, topk_ids):
    """The weighted sum of vp_weights' expert rows: left to the next hyper-connection combine when that one takes it, else done now."""
    m = output.shape[0]
    if _WF["p"] is not None:
        _st["wf_stale"] += 1
        wf_flush()
    if (_VP and _ITEMS["wf"] and _ITEMS["hcf"] and not _ITEMS["hcf2"] and m >= max(_MINM, _HCF_MINM) and not _TAP["on"]
            and output.dim() == 2 and rows.is_contiguous() and topk_w.is_contiguous()):
        _WF["p"] = (output, rows, topk_w, topk_ids, None, None)
        _st["wf_defer"] += 1
        return
    _plain_sum(output, rows, topk_w, topk_ids)


def wf_take(block_output):
    """(rows, weights) of the open record if it is block_output's routed part and in vp_sum's form; anything else is summed now."""
    p = _WF["p"]
    if p is None:
        return None, None
    from vllm.models.qwen4_exp.nvidia.ops.hc import GatedSharedMoEOutput
    o, r = p[0], getattr(block_output, "routed", None)
    if (p[4] is None and isinstance(block_output, GatedSharedMoEOutput) and r.data_ptr() == o.data_ptr() and r.shape == o.shape
            and r.stride() == o.stride()):
        _WF["p"] = None
        _st["wf"] += 1
        return p[1], p[2]
    wf_flush()
    return None, None


def wf_combine(residual, block_output, injection_logits, eps, hc_count):
    """HCF's K1: K1W when block_output.routed is the open record's output, else (after a flush) pf_combine."""
    p = _WF["p"]
    if p is None:
        return pf_combine(residual, block_output, injection_logits, eps, hc_count)
    from vllm.models.qwen4_exp.nvidia.ops.hc import GatedSharedMoEOutput
    output = p[0]
    if not (isinstance(block_output, GatedSharedMoEOutput) and block_output.routed.data_ptr() == output.data_ptr()
            and block_output.routed.shape == output.shape and block_output.routed.stride() == output.stride()):
        _st["wf_mismatch"] += 1
        if _st["wf_mismatch"] == 1:
            _log("wf: an HCF call's routed output is not the open record's (flushed; must not happen)")
        wf_flush()
        return pf_combine(residual, block_output, injection_logits, eps, hc_count)
    _WF["p"] = None
    _, rows, topk_w, topk_ids, gs_m, S = p
    shared, gate = block_output.shared, block_output.shared_gate
    m, topk = topk_w.shape
    n, dim = residual.shape
    hc_dim = dim // hc_count
    assert n == m and rows.shape == (m * topk, hc_dim) and residual.stride(1) == 1
    assert shared.shape == (m, hc_dim) and shared.stride(1) == 1 and shared.dtype == output.dtype
    assert gate.shape == (m, 1) and gate.is_contiguous()
    if injection_logits is not None:
        assert injection_logits.shape == (m, hc_count) and injection_logits.stride(1) == 1
    out = residual.new_empty(residual.shape)
    rrms = torch.empty(n, hc_count, dtype=torch.float32, device=residual.device)
    _wf_combine_kernel[(n,)](
        rows, topk_w, topk_ids, gs_m, 2.0 ** -S, residual, injection_logits, shared, gate, out, rrms,
        residual.stride(0), injection_logits.stride(0) if injection_logits is not None else 0, shared.stride(0),
        out.stride(0), hc_dim, hc_count, EPS=eps, BLOCK_SIZE=512, TOPK=topk, S=S, num_warps=4)
    _st["wf"] += 1
    if _st["wf"] == 1:
        _log(f"first K1W call: M {m}, topk {topk}, S {S}")
    return out, rrms


# ---------------------------------------------------------------------------------------------------------------
# HCF2 (pf-v3 code, ported unchanged to pf-v11; DECISIONS 2026-12-08 21:1x). Cache hints are constexpr strings ("" = default policy); they change no arithmetic.
def _ev(on, policy):
    return policy if on else ""


# K1 of HCF2: _pf_combine_kernel with a row offset (strips) and cache hints. Same tile ([4, 512] per (row, stream),
# default 4 warps), loads and arithmetic, so the same `out` and 1/rms bits. Work items ((row, stream) pairs, or rows)
# are looped over with the grid as stride: a full grid runs one item per program (as today), a small grid (K1P) keeps
# few programs streaming while K2 / K3 of the previous strip run on the other SMs; the per-item work is the same.
# ROWPROG: an item is a row and the HC streams run in turn on that same tile (the block output is read once per row
# instead of once per stream; each stream's 1/rms is the same tl.sum over the same layout). TOPK > 0 (msum): the
# routed block output is not read; it is rebuilt from the [rows, TOPK, HC_DIM] Marlin GEMM2 rows (top-k weights
# already applied in GEMM2) with moe_sum's arithmetic: fp32 from 0, k = 0 .. TOPK-1 in order, one rounding.
@triton.jit(do_not_specialize=["row0", "n_items"])
def _pf3_combine_kernel(block_ptr, res_ptr, inj_ptr, shared_ptr, gate_ptr, out_ptr, rrms_ptr, rows_ptr, row0, n_items,
                        stride_block, stride_res, stride_inj, stride_shared, stride_out, stride_rt, stride_rk,
                        HC_DIM: tl.constexpr, HC: tl.constexpr, EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr,
                        EV_IN: tl.constexpr, EV_OUT: tl.constexpr, TOPK: tl.constexpr, ROWPROG: tl.constexpr):
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)
    NS: tl.constexpr = HC if ROWPROG else 1
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    tile_ids = tl.arange(0, NUM_TILES_PAD)
    offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    mask_inner = offs_inner < HC_DIM
    for it in range(tl.program_id(0), n_items, tl.num_programs(0)):
        if ROWPROG:
            row = (row0 + it).to(tl.int64)
        else:
            row = (row0 + it // HC).to(tl.int64)
        if TOPK > 0:
            acc = tl.zeros([NUM_TILES_PAD, BLOCK_SIZE], dtype=tl.float32)
            for k in tl.static_range(TOPK):
                x = tl.load(rows_ptr + row * stride_rt + k * stride_rk + offs_inner, mask_inner, other=0.0,
                            eviction_policy=EV_IN)
                acc += x.to(tl.float32)
            block = acc.to(block_ptr.dtype.element_ty)
        else:
            block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0,
                            eviction_policy=EV_IN)
        if shared_ptr is not None:
            shared = tl.load(shared_ptr + row * stride_shared + offs_inner, mask_inner, other=0.0,
                             eviction_policy=EV_IN)
            gate = tl.sigmoid(tl.load(gate_ptr + row).to(tl.float32))
            block = block.to(tl.float32) + gate * shared.to(tl.float32)
        if inj_ptr is not None:
            inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
            inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
        for j in tl.static_range(NS):
            if ROWPROG:
                stream = j
            else:
                stream = it % HC
            offs = stream * HC_DIM + offs_inner
            res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0, eviction_policy=EV_IN)
            bs = block
            if inj_ptr is not None:
                bs = block.to(tl.float32) * tl.sum(tl.where(offs_hc == stream, inj, 0.0))
            out = (res.to(tl.float32) + bs.to(tl.float32)).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner, eviction_policy=EV_OUT)
            out = out.to(tl.float32)
            sum_sq = tl.sum(tl.sum(out * out, axis=1), axis=0)
            rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)
            tl.store(rrms_ptr + row * HC + stream, rrms)


@triton.jit
def _pf3_down_epilogue(acc, acc_i, rows, rmask, n_low, n_inj, low_ptr, inj_ptr, dbg_ptr,
                       HC: tl.constexpr, RANK: tl.constexpr, NINJ: tl.constexpr, HAS_INJ: tl.constexpr,
                       DBG: tl.constexpr):
    # the linear's bf16 output; low-rank columns: bf16 / HC, x * sigmoid(x), bf16 (hc_silu); inject: the bf16 output
    d = acc.to(low_ptr.dtype.element_ty)
    if DBG == 1:  # check only: the bf16 down output before the SiLU
        tl.store(dbg_ptr + rows[:, None] * (RANK + 16) + n_low[None, :], d, rmask[:, None])
        if HAS_INJ:
            tl.store(dbg_ptr + rows[:, None] * (RANK + 16) + RANK + n_inj[None, :], acc_i.to(low_ptr.dtype.element_ty),
                     rmask[:, None])
    x = d.to(tl.float32) / HC
    x = x * tl.sigmoid(x)
    tl.store(low_ptr + rows[:, None] * RANK + n_low[None, :], x, rmask[:, None])
    if HAS_INJ:
        tl.store(inj_ptr + rows[:, None] * NINJ + n_inj[None, :], acc_i, rmask[:, None] & (n_inj < NINJ)[None, :])


# K2 of HCF2: down (+ inject) GEMM, y rebuilt in the prologue (HCF's expression and rounding point), split-K over
# KS contiguous K ranges. KS > 1: fp32 partials, a ticket per row tile (integer atomic, acq_rel), the last CTA sums
# the partials in split order 0..KS-1, then the epilogue; it resets the ticket. Deterministic for a given KS.
@triton.jit(do_not_specialize=["row0", "row1"])
def _pf3_down_kernel(out_ptr, rrms_ptr, w_ptr, wd_ptr, low_ptr, inj_ptr, part_ptr, cnt_ptr, dbg_ptr, row0, row1,
                     stride_out, stride_wd,
                     HC_DIM: tl.constexpr, HC: tl.constexpr, RANK: tl.constexpr, NINJ: tl.constexpr,
                     BM: tl.constexpr, BK: tl.constexpr, KS: tl.constexpr, HAS_INJ: tl.constexpr,
                     EV_A: tl.constexpr, EV_W: tl.constexpr, DBG: tl.constexpr):
    K: tl.constexpr = HC * HC_DIM
    KR: tl.constexpr = K // KS
    PN: tl.constexpr = RANK + 16
    pid = tl.program_id(0)
    pid_m = pid // KS
    pid_k = pid % KS
    rows = (row0 + pid_m * BM + tl.arange(0, BM)).to(tl.int64)
    rmask = rows < row1
    k = tl.arange(0, BK)
    n_low = tl.arange(0, RANK)
    n_inj = tl.arange(0, 16)
    acc = tl.zeros((BM, RANK), tl.float32)
    acc_it = tl.zeros((16, BM), tl.float32)  # inject, transposed: [16, BM] = W_inj [16, BK] x y^T (see below)
    k0 = pid_k * KR
    for kb in range(k0, k0 + KR, BK):
        s = kb // HC_DIM
        r = tl.load(rrms_ptr + rows * HC + s, rmask, other=0.0)
        o = tl.load(out_ptr + rows[:, None] * stride_out + (kb + k)[None, :], rmask[:, None], other=0.0,
                    eviction_policy=EV_A)
        w = tl.load(w_ptr + kb + k)
        y = o.to(tl.float32) * r[:, None]
        y += y * w.to(tl.float32)[None, :]
        a = y.to(out_ptr.dtype.element_ty)
        if DBG == 2:  # check only: the rebuilt y
            tl.store(dbg_ptr + rows[:, None] * K + (kb + k)[None, :], a, rmask[:, None])
        b = tl.load(wd_ptr + n_low[None, :] * stride_wd + (kb + k)[:, None], eviction_policy=EV_W)
        acc = tl.dot(a, b, acc)
        if HAS_INJ:
            # The inject rows as a transposed dot: a [BM, 16] dot next to the [BM, 256] one makes Triton give both
            # the [num_warps, 1] warp layout (whole 256-wide B per warp: register spills, or duplicated MMAs when
            # BM < 16 x num_warps); [16, BM] lets both take the [1, num_warps] layout. Each output is still one
            # sequential MMA chain over K (summation order class, like the low-rank columns).
            wi = tl.load(wd_ptr + (RANK + n_inj)[:, None] * stride_wd + (kb + k)[None, :], (n_inj < NINJ)[:, None],
                         other=0.0, eviction_policy=EV_W)
            acc_it = tl.dot(wi, tl.trans(a), acc_it)
    acc_i = tl.trans(acc_it)
    if KS == 1:
        _pf3_down_epilogue(acc, acc_i, rows, rmask, n_low, n_inj, low_ptr, inj_ptr, dbg_ptr, HC, RANK, NINJ, HAS_INJ,
                           DBG)
    else:
        n_tiles = tl.num_programs(0) // KS
        lr = tl.arange(0, BM)
        pb = part_ptr + ((pid_k * n_tiles + pid_m) * BM).to(tl.int64) * PN
        tl.store(pb + lr[:, None] * PN + n_low[None, :], acc)
        if HAS_INJ:
            tl.store(pb + lr[:, None] * PN + RANK + n_inj[None, :], acc_i)
        tl.debug_barrier()
        ticket = tl.atomic_add(cnt_ptr + pid_m, 1, sem="acq_rel", scope="gpu")
        if ticket == KS - 1:
            tl.debug_barrier()
            p0 = part_ptr + (pid_m * BM).to(tl.int64) * PN
            step = n_tiles.to(tl.int64) * BM * PN
            tot = tl.load(p0 + lr[:, None] * PN + n_low[None, :], cache_modifier=".cg")
            for si in tl.static_range(1, KS):
                tot += tl.load(p0 + si * step + lr[:, None] * PN + n_low[None, :], cache_modifier=".cg")
            tot_i = acc_i
            if HAS_INJ:
                tot_i = tl.load(p0 + lr[:, None] * PN + RANK + n_inj[None, :], cache_modifier=".cg")
                for si in tl.static_range(1, KS):
                    tot_i += tl.load(p0 + si * step + lr[:, None] * PN + RANK + n_inj[None, :], cache_modifier=".cg")
            _pf3_down_epilogue(tot, tot_i, rows, rmask, n_low, n_inj, low_ptr, inj_ptr, dbg_ptr, HC, RANK, NINJ,
                               HAS_INJ, DBG)
            tl.store(cnt_ptr + pid_m, 0)


@triton.jit
def _pf3_gx(acc, out_ptr, rrms_ptr, w_ptr, res_ptr, rows, rmask, feats, stride_out, S: tl.constexpr,
            HIDDEN: tl.constexpr, HC: tl.constexpr, EV_O: tl.constexpr):
    # gate of stream S (F.linear's bf16 rounding, sigmoid) and its y rebuilt from out (HCF's expression), as fp32
    dt = res_ptr.dtype.element_ty
    g = tl.sigmoid(acc.to(dt).to(tl.float32))
    cols = S * HIDDEN + feats
    o = tl.load(out_ptr + rows[:, None] * stride_out + cols[None, :], rmask[:, None], other=0, eviction_policy=EV_O)
    r = tl.load(rrms_ptr + rows * HC + S, rmask, other=0.0)
    nw = tl.load(w_ptr + cols)
    y = o.to(tl.float32) * r[:, None]
    y += y * nw.to(tl.float32)[None, :]
    return g, y.to(dt).to(tl.float32)


# K3 of HCF2: up GEMM + sigmoid gate + gated mean, one fp32 accumulator per HC stream (HC == 4) so the mean runs
# elementwise: g0 * x0, then fma(g1, x1, .), fma(g2, x2, .), fma(g3, x3, .), / HC, exactly the chain of
# _hc_up_gate_mix_triton_kernel. Each accumulator element is the same sequential mma chain over RANK.
@triton.jit(do_not_specialize=["row0", "row1"])
def _pf3_upmix_kernel(low_ptr, wu_ptr, out_ptr, rrms_ptr, w_ptr, res_ptr, row0, row1,
                      stride_low, stride_wu, stride_out, stride_res,
                      HIDDEN: tl.constexpr, RANK: tl.constexpr, HC: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr,
                      BK: tl.constexpr, GROUP_M: tl.constexpr, EV_O: tl.constexpr, EV_W: tl.constexpr):
    tile = tl.program_id(0)
    num_m = tl.cdiv(row1 - row0, BM)
    NUM_H: tl.constexpr = HIDDEN // BH
    first_m = tile // (GROUP_M * NUM_H) * GROUP_M
    group_m = tl.minimum(num_m - first_m, GROUP_M)
    in_group = tile % (GROUP_M * NUM_H)
    tile_m = first_m + in_group % group_m
    tile_h = in_group // group_m
    rows = (row0 + tile_m * BM + tl.arange(0, BM)).to(tl.int64)
    rmask = rows < row1
    feats = tile_h * BH + tl.arange(0, BH)
    k = tl.arange(0, BK)
    acc0 = tl.zeros((BM, BH), tl.float32)
    acc1 = tl.zeros((BM, BH), tl.float32)
    acc2 = tl.zeros((BM, BH), tl.float32)
    acc3 = tl.zeros((BM, BH), tl.float32)
    for kb in range(0, RANK, BK):
        a = tl.load(low_ptr + rows[:, None] * stride_low + (kb + k)[None, :], rmask[:, None], other=0)
        w0 = tl.load(wu_ptr + feats[:, None] * stride_wu + (kb + k)[None, :], eviction_policy=EV_W)
        acc0 = tl.dot(a, tl.trans(w0), acc0)
        w1 = tl.load(wu_ptr + (HIDDEN + feats)[:, None] * stride_wu + (kb + k)[None, :], eviction_policy=EV_W)
        acc1 = tl.dot(a, tl.trans(w1), acc1)
        w2 = tl.load(wu_ptr + (2 * HIDDEN + feats)[:, None] * stride_wu + (kb + k)[None, :], eviction_policy=EV_W)
        acc2 = tl.dot(a, tl.trans(w2), acc2)
        w3 = tl.load(wu_ptr + (3 * HIDDEN + feats)[:, None] * stride_wu + (kb + k)[None, :], eviction_policy=EV_W)
        acc3 = tl.dot(a, tl.trans(w3), acc3)
    g, x = _pf3_gx(acc0, out_ptr, rrms_ptr, w_ptr, res_ptr, rows, rmask, feats, stride_out, 0, HIDDEN, HC, EV_O)
    t = g * x
    g, x = _pf3_gx(acc1, out_ptr, rrms_ptr, w_ptr, res_ptr, rows, rmask, feats, stride_out, 1, HIDDEN, HC, EV_O)
    t = tl.fma(g, x, t)
    g, x = _pf3_gx(acc2, out_ptr, rrms_ptr, w_ptr, res_ptr, rows, rmask, feats, stride_out, 2, HIDDEN, HC, EV_O)
    t = tl.fma(g, x, t)
    g, x = _pf3_gx(acc3, out_ptr, rrms_ptr, w_ptr, res_ptr, rows, rmask, feats, stride_out, 3, HIDDEN, HC, EV_O)
    t = tl.fma(g, x, t)
    mixed = t / HC
    tl.store(res_ptr + rows[:, None] * stride_res + feats[None, :], mixed, rmask[:, None])


_WS2 = {}
_SIDE = {}
_EVPOOL = []


def _ws2(device, nfloat, ntiles):
    """fp32 partials + self-resetting int32 tickets, one per device (K2 only runs on the caller's stream)."""
    key = device.index if device.index is not None else torch.cuda.current_device()
    cur = _WS2.get(key)
    if cur is None or cur[0].numel() < nfloat or cur[1].numel() < ntiles:
        old_p = cur[0].numel() if cur else 0
        old_c = cur[1].numel() if cur else 0
        cur = (torch.empty(max(nfloat, old_p, 1), dtype=torch.float32, device=device),
               torch.zeros(max(ntiles, old_c, 1024), dtype=torch.int32, device=device))
        _WS2[key] = cur
    return cur


def _parse_launch(raw, n):
    """'bm,bk,...' (one launch) or 'maxrows:bm,...;maxrows:bm,...' (by rows per launch, last one open-ended)."""
    if ":" not in raw:
        return ((1 << 62, tuple(int(x) for x in raw.split(","))),)
    t = []
    for part in filter(None, raw.split(";")):
        b, v = part.split(":")
        t.append((int(b), tuple(int(x) for x in v.split(","))))
        assert len(t[-1][1]) == n
    return tuple(sorted(t))


def _pick(table, rows):
    for b, v in table:
        if rows <= b:
            return v
    return table[-1][1]


def pf3_k1(blk, residual, inj_logits, out, rrms, r0, r1, eps, hc, ev, rows=None, rowprog=None, nprog=None):
    """rows: [M, topk, hc_dim] routed GEMM2 rows (msum) or None; rowprog: one item per row (None = _K1ROW);
    nprog: programs (0 / None = one per item, else a persistent grid of that many, None = _K1P)."""
    block, shared, gate, stride_shared = blk
    rp = _K1ROW if rowprog is None else bool(rowprog)
    npg = _K1P if nprog is None else nprog
    if rows is not None:
        assert rows.dim() == 3 and rows.stride(2) == 1 and rows.shape[0] == block.shape[0]
        assert rows.shape[2] == block.shape[1] and rows.dtype == block.dtype
    n_items = (r1 - r0) * (1 if rp else hc)
    return _pf3_combine_kernel[(min(n_items, npg) if npg > 0 else n_items,)](
        block, residual, inj_logits, shared, gate, out, rrms, rows if rows is not None else block, r0, n_items,
        block.stride(0), residual.stride(0), inj_logits.stride(0) if inj_logits is not None else 0, stride_shared,
        out.stride(0), rows.stride(0) if rows is not None else 0, rows.stride(1) if rows is not None else 0,
        residual.shape[1] // hc, hc, EPS=eps, BLOCK_SIZE=512, EV_IN=_ev(ev & 1, "evict_first"),
        EV_OUT=_ev(ev & 2, "evict_last"), TOPK=rows.shape[1] if rows is not None else 0, ROWPROG=rp)


def pf3_k2(out, rrms, norm_w, wd, low, inj, r0, r1, rank, ninj, hc, launch, ev, dbg=None, dbg_mode=0):
    bm, bk, ks, warps, stages = launch
    nt = triton.cdiv(r1 - r0, bm)
    part, cnt = _ws2(out.device, ks * nt * bm * (rank + 16) if ks > 1 else 1, nt)
    return _pf3_down_kernel[(nt * ks,)](
        out, rrms, norm_w, wd, low, inj if ninj else low, part, cnt, dbg if dbg is not None else low, r0, r1,
        out.stride(0), wd.stride(0), out.shape[1] // hc, hc, rank, max(ninj, 1), bm, bk, ks, ninj > 0,
        EV_A=_ev(ev & 4, "evict_last"), EV_W=_ev(ev & 8, "evict_last"), DBG=dbg_mode, num_warps=warps,
        num_stages=stages)


def pf3_k3(low, wu, out, rrms, norm_w, res, r0, r1, hc, launch, ev):
    bm, bh, bk, warps, stages = launch
    hidden = out.shape[1] // hc
    return _pf3_upmix_kernel[(triton.cdiv(r1 - r0, bm) * (hidden // bh),)](
        low, wu, out, rrms, norm_w, res, r0, r1, low.stride(0), wu.stride(0), out.stride(0), res.stride(0),
        hidden, low.shape[1], hc, bm, bh, bk, 8, EV_O=_ev(ev & 16, "evict_first"), EV_W=_ev(ev & 8, "evict_last"),
        num_warps=warps, num_stages=stages)


_DOWN2_T = _parse_launch(_DOWN2, 5)
_MIX2_T = _parse_launch(_MIX2, 5)


def _side_stream(device, prio=False):
    key = (device.index if device.index is not None else torch.cuda.current_device(), prio)
    st = _SIDE.get(key)
    if st is None:
        st = _SIDE[key] = torch.cuda.Stream(device=device, priority=-1 if prio else 0)
    return st


def _events(n):
    while len(_EVPOOL) < n:
        _EVPOOL.append(torch.cuda.Event())
    return _EVPOOL


def hcf2_run(residual, block_output, inj_logits, norm_w, wd, wu, eps, hc, rank, ninj, strip=None, ahead=None,
             down=None, mix=None, ev=None, rows=None, k1row=None, k1p=None, prio=None, strip_minm=None):
    """The HCF2 chain on explicit tensors; returns (out, block_input, inject or None, rrms, low).
    rows (msum): the routed GEMM2 rows [M, topk, hidden]; block_output.routed is then not read."""
    from vllm.models.qwen4_exp.nvidia.ops.hc import _split_block_output
    strip = _STRIP if strip is None else strip
    ahead = _AHEAD if ahead is None else ahead
    ev = _EV2 if ev is None else ev
    k1p = _K1P if k1p is None else k1p
    prio = _PRIO if prio is None else prio
    strip_minm = _STRIP_MINM if strip_minm is None else strip_minm
    blk = _split_block_output(block_output)
    m, dim = residual.shape
    hc_dim = dim // hc
    assert hc == 4 and residual.stride(1) == 1 and blk[0].shape == (m, hc_dim) and blk[0].stride(1) == 1
    assert norm_w.numel() == dim and wd.stride(1) == 1 and wd.shape[1] == dim and wu.shape == (dim, rank)
    if inj_logits is not None:
        assert inj_logits.shape == (m, hc) and inj_logits.stride(1) == 1
    out = residual.new_empty(residual.shape)
    rrms = torch.empty(m, hc, dtype=torch.float32, device=residual.device)
    low = residual.new_empty(m, rank)
    inj = residual.new_empty(m, ninj) if ninj else None
    res = residual.new_empty(m, hc_dim)
    s = m if (strip <= 0 or m < strip_minm) else strip
    bounds = [(r0, min(m, r0 + s)) for r0 in range(0, m, s)]
    n = len(bounds)
    over = ahead > 0 and n > 1
    dls = [down or _pick(_DOWN2_T, r1 - r0) for r0, r1 in bounds]
    for (r0, r1), dl in zip(bounds, dls):  # size the split-K workspace on the caller's stream, before any fork
        nt = triton.cdiv(r1 - r0, dl[0])
        _ws2(residual.device, dl[2] * nt * dl[0] * (rank + 16) if dl[2] > 1 else 1, nt)

    def k1(i):
        pf3_k1(blk, residual, inj_logits, out, rrms, *bounds[i], eps, hc, ev, rows=rows, rowprog=k1row,
               nprog=k1p if over else 0)

    def k23(i):
        r0, r1 = bounds[i]
        pf3_k2(out, rrms, norm_w, wd, low, inj, r0, r1, rank, ninj, hc, dls[i], ev)
        pf3_k3(low, wu, out, rrms, norm_w, res, r0, r1, hc, mix or _pick(_MIX2_T, r1 - r0), ev)

    if over:
        # K1 of strip i+1 overlaps K2 / K3 of strip i on another stream; K1(i) waits for K3(i-1-ahead), so at most
        # ahead+1 strips of `out` are live. prio: K2 / K3 on a high-priority side stream and K1 on the caller's,
        # else K1 on a side stream. Fork / join through events; the caller's stream ends after the last K3.
        main = torch.cuda.current_stream(residual.device)
        side = _side_stream(residual.device, prio)
        s1, s23 = (main, side) if prio else (side, main)
        evs = _events(2 * n + 1)
        done, k1ev = evs[1:n + 1], evs[n + 1:2 * n + 1]
        evs[0].record(main)
        side.wait_event(evs[0])
        for i in range(n + 1):
            if i < n:
                with torch.cuda.stream(s1):
                    j = i - 1 - ahead
                    if j >= 0:
                        s1.wait_event(done[j])
                    k1(i)
                    k1ev[i].record(s1)
            if i >= 1:
                with torch.cuda.stream(s23):
                    s23.wait_event(k1ev[i - 1])
                    k23(i - 1)
                    done[i - 1].record(s23)
        if prio:
            main.wait_event(done[n - 1])
    else:
        for i in range(n):
            k1(i)
            k23(i)
    return out, res, inj, rrms, low


def hcf2_combine_and_mix(mod, hidden_states, prev_block_output, prev_injection):
    """HCF2: GatedResidual.combine_and_mix for prefill rows (same returns as today's)."""
    wf_flush()
    _st["hcf"] += 1
    _st["hcf2"] += 1
    if _st["hcf2"] == 1:
        _log(f"first HCF2 call: M {hidden_states.shape[0]}, use_combine {mod.use_combine}, strip {_STRIP}, "
             f"ahead {_AHEAD}, down {_DOWN2_T}, mix {_MIX2_T}, ev {_EV2}, k1 per row {_K1ROW}, k1 programs {_K1P}, "
             f"prio {_PRIO}, strips from {_STRIP_MINM} rows")
    w = mod.hc_norm.weight
    if mod.use_combine:
        wd, ninj = mod.input_mix_weight_down_block_inject.weight, mod.hc_count
    else:
        wd, ninj = mod.input_mix_weight_down.weight, 0
    out, res, inj, _, _ = hcf2_run(hidden_states, prev_block_output, prev_injection, w, wd,
                                   mod.input_mix_weight_up.weight, mod.config.rms_norm_eps, mod.hc_count,
                                   mod.hc_lowrank, ninj)
    return out, res, inj



# ---------------------------------------------------------------------------------------------------------------
# PF1 crop state: the runner sets the logits rows of an eager prefill step; the model reads them once per forward.
def set_crop_rows(rows):
    _CROP["rows"] = rows


def crop_rows():
    rows = _CROP["rows"]
    _CROP["rows"] = None
    if rows is None:
        return None
    if not _ITEMS["crop"]:
        _st["crop_off"] += 1
        return None
    _st["crop"] += 1
    return rows


# ---------------------------------------------------------------------------------------------------------------
# GNZ: installed as the GDN layer's _fused_gdn_gated_rms_norm hook (model.py, only when "gnz" is in VP_PF). The layer
# then keeps z as the [T, 4096] strided split view and calls this with x = out = core_attn_out.view(T, -1).
# ---------------------------------------------------------------------------------------------------------------
_FGN = []


def gnz_norm(norm, *, x, z, weight, out, eps, num_v_heads, head_v_dim, norm_before_gate, activation, **_kw):
    m = x.shape[0]
    if m >= _MINM and _ITEMS["gnz"]:
        if not _FGN:
            from vllm.models.qwen3_5.common.fused_gdn_gated_norm import fused_gdn_gated_rms_norm
            _FGN.append(fused_gdn_gated_rms_norm)
        _FGN[0](x=x, z=z, weight=weight, out=out, eps=eps, num_v_heads=num_v_heads, head_v_dim=head_v_dim,
                norm_before_gate=norm_before_gate, activation=activation)
        _st["gnz"] += 1
        return out
    if m >= _MINM:
        _st["gnz_off"] += 1
    # today's call, op for op: self.norm(core_attn_out [T,H,D], z.reshape(T,-1,D)) then .flatten(-2)
    return norm(x.view(m, num_v_heads, head_v_dim), z.view(m, num_v_heads, head_v_dim)).flatten(-2)


# DET: per-row ascending sort of the selected block ids, -1 padding last (bitonic tl.sort, one program per DET_BR rows;
# torch.sort took 2.9 ms per call at 16384 x 512, as long as the top-k itself).
@triton.jit
def _det_sort_kernel(B, O, R, SB, SO, K: tl.constexpr, BR: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.arange(0, K)
    m = rows[:, None] < R
    x = tl.load(B + rows[:, None].to(tl.int64) * SB + cols[None, :], mask=m, other=-1)
    x = tl.where(x < 0, 2147483647, x)
    x = tl.sort(x, dim=1)
    x = tl.where(x == 2147483647, -1, x)
    tl.store(O + rows[:, None].to(tl.int64) * SO + cols[None, :], x, mask=m)


_DET_BR = int(os.environ.get("VP_PF_DET_BR", "4"))
_DET_WARPS = int(os.environ.get("VP_PF_DET_WARPS", "4"))


def det_sort(b, br=None, warps=None):
    r, k = b.shape
    assert b.dtype == torch.int32 and b.stride(1) == 1 and k & (k - 1) == 0, (b.dtype, b.stride(), k)
    out = torch.empty((r, k), dtype=b.dtype, device=b.device)
    br = br or _DET_BR
    _det_sort_kernel[(triton.cdiv(r, br),)](b, out, r, b.stride(0), out.stride(0), K=k, BR=br,
                                            num_warps=warps or _DET_WARPS)
    return out


# ---------------------------------------------------------------------------------------------------------------
# SILU (pf-v6, kernels/pf-silu): wraps vllm.model_executor.layers.fused_moe.experts.marlin_moe._fused_marlin_moe (GEMM1,
# activation, GEMM2 after moe_align_block_size; fused_marlin_moe looks it up at call time). Prefill rows that qualify
# run pf_marlin.moe_wna16_marlin_gemm_silu (GEMM1 + silu_and_mul) and then today's GEMM2 call with today's arguments;
# everything else calls the original function unchanged.
# ---------------------------------------------------------------------------------------------------------------
_SILU_SO = os.environ.get("VP_PF_SILU_SO", "")
# 512: block_size_m >= 32 starts at 461 rows (the fused kernel's range); timing (kernels/pf-silu, real layers): the
# whole MoE call is 4.2 % faster at 1024 rows, 9.7 % at 4096, 10.9 % at 16384.
_SILU_MINM = int(os.environ.get("VP_PF_SILU_MINM", "512"))
_SILU = {"hooked": False, "ok": False, "why": set()}
_SKE_SO = os.environ.get("VP_PF_SKE_SO", "")
_SKE = {"ok": False}
_SKE_MINM = int(os.environ.get("VP_PF_SKE_MINM", "8192"))
# the image's _fused_marlin_moe signature (vLLM a24668bd + Qwen4 commits); any other: not installed
_SILU_PARAMS = (
    "hidden_states", "w1", "w2", "bias1", "bias2", "w1_scale", "w2_scale", "topk_weights", "num_topk",
    "quant_type", "apply_router_weight_on_input", "expert_map", "block_size_m", "sorted_token_ids", "expert_ids",
    "num_tokens_post_padded", "activation", "activation_func", "topk_ids", "global_scale1", "global_scale2",
    "w1_zeros", "w2_zeros", "workspace", "intermediate_cache13", "intermediate_cache2", "output",
    "activation_config", "mul_topk_weights_in_gemm2",
)


def _silu_install():
    if "silu" not in _AVAIL or _SILU["hooked"]:
        return
    _SILU["hooked"] = True
    try:
        import functools
        import inspect

        if not _SILU_SO:
            raise RuntimeError("VP_PF_SILU_SO is not set")
        torch.ops.load_library(_SILU_SO)
        fused = torch.ops.pf_marlin.moe_wna16_marlin_gemm_silu
        fused_config = torch.ops.pf_marlin.fused_config
        import vllm._custom_ops as ops
        import vllm.model_executor.layers.fused_moe.modular_kernel as mk
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.experts import marlin_moe as mm
        from vllm.model_executor.layers.fused_moe.utils import _resize_cache
        from vllm.model_executor.layers.quantization.utils.marlin_utils import (get_marlin_workspace,
                                                                                marlin_moe_intermediate_size)
        from vllm.scalar_type import scalar_types

        orig = mm._fused_marlin_moe
        sig = inspect.signature(orig)
        if tuple(sig.parameters) != _SILU_PARAMS:
            raise RuntimeError(f"_fused_marlin_moe signature differs: {tuple(sig.parameters)}")
        base_act = mk.FusedMoEExpertsModular.activation
        fp4 = scalar_types.float4_e2m1f
    except Exception as e:  # never take the serve down: today's path
        _log(f"silu unavailable ({e!r}); Marlin MoE GEMM1 + activation stay stock")
        return
    fused2 = ske_info = None
    if "ske" in _AVAIL:  # pf-v17
        try:
            if not _SKE_SO:
                raise RuntimeError("VP_PF_SKE_SO is not set")
            torch.ops.load_library(_SKE_SO)
            fused2 = torch.ops.pf_marlin2.moe_wna16_marlin_gemm_silu
            ske_info = torch.ops.pf_marlin2.ske_info
            _SKE["ok"] = True
            _log(f"ske op loaded ({_SKE_SO}); the SILU path calls pf_marlin2 (ske from {_SKE_MINM} rows, live "
                 f"{'on' if _ITEMS['ske'] else 'off'})")
        except Exception as e:  # noqa: BLE001  the SILU op as before
            fused2 = ske_info = None
            _log(f"ske unavailable ({e!r}); the SILU path keeps {_SILU_SO}")

    @functools.lru_cache(maxsize=4096)
    def fits(m, size_n, size_k, bs, topk):
        return bool(fused_config(m, size_n, size_k, bs, topk)[0])

    @functools.lru_cache(maxsize=4096)
    def ske_plan(m, size_n, size_k, bs, topk):
        return tuple(int(v) for v in ske_info(m, size_n, size_k, bs, topk))

    def plain_silu(p):
        """True when today's code runs exactly torch.ops._C.silu_and_mul(cache2, cache1)."""
        if p["activation"] != MoEActivation.SILU:
            return False
        cfgs = [p["activation_config"]]
        f = p["activation_func"]
        if f is not None:
            if getattr(f, "__func__", None) is not base_act:  # LoRA wrapper or an overridden activation
                return False
            cfgs.append(getattr(f.__self__, "activation_config", None))
        return all(c is None or c.clamp_limit is None for c in cfgs)

    def why_not(p, x, m):
        if not plain_silu(p):
            return "activation is not plain silu_and_mul"
        if p["quant_type"] != fp4 or p["global_scale1"] is None:
            return "not NVFP4"
        if x.dtype != torch.bfloat16 or p["w1_scale"].dtype != torch.float8_e4m3fn or not x.is_contiguous():
            return "dtype / layout"
        if p["bias1"] is not None or p["w1_zeros"] is not None:
            return "bias or zero points"
        if p["apply_router_weight_on_input"] or p["expert_map"] is not None:
            return "router weight on input or expert_map"
        if p["block_size_m"] not in (32, 48, 64):
            return f"block_size_m {p['block_size_m']}"
        n = marlin_moe_intermediate_size(p["w1"], p["w2"])
        if not fits(m, 2 * n, x.shape[1], p["block_size_m"], p["num_topk"]):
            return "fused_config: unsupported shape"
        return None

    def skip(why, m):
        _st["silu_skip"] += 1
        if why not in _SILU["why"]:
            _SILU["why"].add(why)
            _log(f"silu skip (first time, M {m}): {why}")

    def wrapped(*a, **kw):
        x = kw["hidden_states"] if "hidden_states" in kw else a[0]
        m = x.shape[0]
        if m < _SILU_MINM or torch.cuda.is_current_stream_capturing():
            return orig(*a, **kw)
        if not _ITEMS["silu"]:
            _st["silu_off"] += 1
            return orig(*a, **kw)
        b = sig.bind(*a, **kw)
        b.apply_defaults()
        p = b.arguments
        why = why_not(p, x, m)
        if why is not None:
            skip(why, m)
            return orig(*a, **kw)
        topk, bs, k = p["num_topk"], p["block_size_m"], x.shape[1]
        n = marlin_moe_intermediate_size(p["w1"], p["w2"])
        workspace = p["workspace"]
        if workspace is None:
            workspace = get_marlin_workspace(x.device)
        cache13 = p["intermediate_cache13"]
        if cache13 is None:
            cache13 = torch.empty((m * topk * max(2 * n, k),), device=x.device, dtype=x.dtype)
        cache2 = p["intermediate_cache2"]
        if cache2 is None:
            cache2 = torch.empty((m * topk, n), device=x.device, dtype=x.dtype)
        cache1 = _resize_cache(cache13, (m * topk, 2 * n))  # scratch: the stream-K tail rows only
        cache3 = _resize_cache(cache13, (m * topk, k))
        cache2 = _resize_cache(cache2, (m * topk, n))
        on = _ITEMS["ske"] and m >= _SKE_MINM
        try:
            if fused2 is not None:  # pf-v17: ske = 0 is the stock plan (SASS-identical to pf_marlin.so)
                fused2(x, cache1, cache2, p["w1"], p["w1_scale"], p["global_scale1"], workspace,
                       p["sorted_token_ids"], p["expert_ids"], p["num_tokens_post_padded"], bs, topk, fp4.id, m, 2 * n,
                       k, 1.0, 0.0, 1 if on else 0)
            else:
                fused(x, cache1, cache2, p["w1"], p["w1_scale"], p["global_scale1"], workspace, p["sorted_token_ids"],
                      p["expert_ids"], p["num_tokens_post_padded"], bs, topk, fp4.id, m, 2 * n, k, 1.0, 0.0)
        except RuntimeError as e:  # a shape the plan refused after all: today's path for this shape on
            skip(f"op refused ({e!r})", m)
            return orig(*a, **kw)
        if fused2 is not None:
            if not _ITEMS["ske"]:
                _st["ske_off"] += 1
            elif not on:
                _st["ske_na"] += 1
            elif ske_plan(m, 2 * n, k, bs, topk)[0]:
                _st["ske"] += 1
                if _st["ske"] == 1:
                    _log(f"first ske call: M {m}, block_size_m {bs}, N {2 * n}, K {k}, plan {ske_plan(m, 2 * n, k, bs, topk)}")
            else:
                _st["ske_na"] += 1
        _st["silu"] += 1
        if _st["silu"] == 1:
            _log(f"first silu call: M {m}, block_size_m {bs}, N {n}, K {k}")
        # pf-v10 HUMD: humming GEMM2 (Marlin's magnitude) when it qualifies; WSUM then replaces moe_sum
        out2 = p["output"] if p["output"] is not None else cache3
        if _HD["ok"] and _humd_g2(p, cache2, out2, m, topk, bs):
            return out2
        # GEMM2: today's call with today's arguments (experts/marlin_moe.py _fused_marlin_moe)
        return ops.moe_wna16_marlin_gemm(
            cache2, p["output"] if p["output"] is not None else cache3, p["w2"], p["bias2"], p["w2_scale"],
            p["global_scale2"], p["w2_zeros"], workspace, p["sorted_token_ids"], p["expert_ids"],
            p["num_tokens_post_padded"], p["topk_weights"], moe_block_size=bs, top_k=1,
            mul_topk_weights=p["mul_topk_weights_in_gemm2"] and not p["apply_router_weight_on_input"],
            b_q_type=p["quant_type"], size_m=m * topk, size_n=k, size_k=n, use_atomic_add=False,
            use_fp32_reduce=True, is_zp_float=False)

    wrapped.__wrapped__ = orig
    mm._fused_marlin_moe = wrapped
    _SILU["ok"] = True
    _log(f"silu hook installed (marlin_moe._fused_marlin_moe, op {_SILU_SO}, rows >= {_SILU_MINM}, "
         f"live {'on' if _ITEMS['silu'] else 'off'})")


# ---------------------------------------------------------------------------------------------------------------
# DPACK (pf-v5, kernels/pf-det): deterministic replacement for moe_align_block_size (Marlin MoE path).
# ---------------------------------------------------------------------------------------------------------------
_DPACK_MINM = int(os.environ.get("VP_PF_DPACK_MINM", "257"))
_DPACK_BLOCK = int(os.environ.get("VP_PF_DPACK_BLOCK", "0"))  # 0: by size (_dp_block)


@triton.jit
def _dp_hist_kernel(T, H, S, N, E, NS, PER, FILL, EP: tl.constexpr, BLOCK: tl.constexpr, FB: tl.constexpr):
    # Chunk c: histogram of its BLOCK flat routes (ids outside [0, E) ignored, as stock) -> H[c, :]; and its share of
    # the sorted_ids fill with the padding id (stock fills the whole buffer with numel before placing rows).
    c = tl.program_id(0)
    offs = c * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    e = tl.load(T + offs, mask=m, other=-1).to(tl.int32)
    ok = m & (e >= 0) & (e < E)
    h = tl.histogram(tl.where(ok, e, 0), EP, mask=ok)
    tl.store(H + c * EP + tl.arange(0, EP), h)
    lo = c * PER
    hi = tl.minimum(lo + PER, NS)
    for s0 in range(lo, hi, FB):
        s = s0 + tl.arange(0, FB)
        tl.store(S + s, tl.zeros((FB,), tl.int32) + FILL, mask=s < hi)


@triton.jit
def _dp_scan_kernel(H, D, CE, NTP, C, BS, EP: tl.constexpr, CT: tl.constexpr):
    # One program. Totals per expert -> padded sizes (ceil to BS) -> segment ends CE (inclusive cumsum) and
    # num_tokens_post_padded. D[c, e] = segment start + rows of e in chunks < c - rows of chunk c with expert < e, so
    # the row at sorted position p of chunk c (sorted by (expert, index)) goes to D[c, e] + p.
    ec = tl.arange(0, EP)
    tot = tl.zeros((EP,), tl.int32)
    for c0 in range(0, C, CT):
        r = c0 + tl.arange(0, CT)
        h = tl.load(H + r[:, None] * EP + ec[None, :], mask=r[:, None] < C, other=0)
        tot += tl.sum(h, axis=0)
    pad = (tot + BS - 1) // BS * BS
    cend = tl.cumsum(pad, axis=0)
    tl.store(CE + ec, cend)
    tl.store(NTP, tl.sum(pad, axis=0))
    start = cend - pad
    run = tl.zeros((EP,), tl.int32)
    for c0 in range(0, C, CT):
        r = c0 + tl.arange(0, CT)
        mk = r[:, None] < C
        h = tl.load(H + r[:, None] * EP + ec[None, :], mask=mk, other=0)
        pre = tl.cumsum(h, axis=0) - h + run[None, :]
        lt = tl.cumsum(h, axis=1) - h
        tl.store(D + r[:, None] * EP + ec[None, :], start[None, :] + pre - lt, mask=mk)
        run += tl.sum(h, axis=0)


@triton.jit
def _dp_place_kernel(T, D, CE, S, X, N, E, BS, NB, BPP, EP: tl.constexpr, BLOCK: tl.constexpr, BB: tl.constexpr):
    # Chunk c: sort its routes by (expert, flat index) and write each flat index to its slot (no atomics: the order is
    # a function of topk_ids only). Then expert_ids for blocks [c*BPP, (c+1)*BPP): the expert whose padded segment
    # holds the block's first slot, -1 past num_tokens_post_padded (stock's inactive id).
    c = tl.program_id(0)
    loc = tl.arange(0, BLOCK)
    offs = c * BLOCK + loc
    m = offs < N
    e = tl.load(T + offs, mask=m, other=-1).to(tl.int32)
    ok = m & (e >= 0) & (e < E)
    key = tl.sort(tl.where(ok, e * BLOCK + loc, 2147483647))
    v = key != 2147483647
    ek = tl.where(v, key // BLOCK, 0)
    dst = tl.load(D + c * EP + ek, mask=v, other=0) + loc
    tl.store(S + dst, c * BLOCK + (key - ek * BLOCK), mask=v)
    cend = tl.load(CE + tl.arange(0, EP))
    lo = c * BPP
    hi = tl.minimum(lo + BPP, NB)
    for b0 in range(lo, hi, BB):
        b = b0 + tl.arange(0, BB)
        cnt = tl.sum((cend[None, :] <= (b * BS)[:, None]).to(tl.int32), axis=1)
        tl.store(X + b, tl.where(cnt >= E, -1, cnt), mask=b < hi)


def _dp_block(n):
    if _DPACK_BLOCK:
        return _DPACK_BLOCK
    return 256 if n <= 16384 else (512 if n <= 65536 else 1024)


def dpack_align(topk_ids, block_size, num_experts, block=None):
    """moe_align_block_size(topk_ids, block_size, num_experts, None, ignore_invalid_experts=True) with each expert's
    rows in ascending flat order: same three buffers (sizes as the stock wrapper), run-independent contents."""
    n = topk_ids.numel()
    E = num_experts
    maxp = n + E * (block_size - 1)
    if n < E:
        maxp = min(n * block_size, maxp)
    nb = triton.cdiv(maxp, block_size)
    dev = topk_ids.device
    sorted_ids = torch.empty((maxp,), dtype=torch.int32, device=dev)
    expert_ids = torch.empty((nb,), dtype=torch.int32, device=dev)
    ntp = torch.empty((1,), dtype=torch.int32, device=dev)
    blk = block or _dp_block(n)
    C = triton.cdiv(n, blk)
    EP = 1 << max(E - 1, 1).bit_length()
    H = torch.empty((C, EP), dtype=torch.int32, device=dev)
    D = torch.empty((C, EP), dtype=torch.int32, device=dev)
    CE = torch.empty((EP,), dtype=torch.int32, device=dev)
    _dp_hist_kernel[(C,)](topk_ids, H, sorted_ids, n, E, maxp, triton.cdiv(maxp, C), n, EP=EP, BLOCK=blk, FB=512,
                          num_warps=4)
    _dp_scan_kernel[(1,)](H, D, CE, ntp, C, block_size, EP=EP, CT=16, num_warps=4)
    _dp_place_kernel[(C,)](topk_ids, D, CE, sorted_ids, expert_ids, n, E, block_size, nb, triton.cdiv(nb, C), EP=EP,
                           BLOCK=blk, BB=32, num_warps=4 if blk <= 512 else 8)
    return sorted_ids, expert_ids, ntp


def _dpack_install():
    import importlib
    try:
        MM = importlib.import_module("vllm.model_executor.layers.fused_moe.experts.marlin_moe")
    except Exception as ex:  # noqa: BLE001
        _log(f"dpack: marlin_moe import failed ({ex}), not installed")
        return
    orig = MM.moe_align_block_size
    if getattr(orig, "_vp_dpack", False):
        return

    def moe_align_block_size(topk_ids, block_size, num_experts, expert_map=None, pad_sorted_ids=False,
                             ignore_invalid_experts=False, return_scatter_idx=False):
        if (topk_ids.dim() == 2 and topk_ids.shape[0] >= _DPACK_MINM and expert_map is None and not pad_sorted_ids
                and not return_scatter_idx and topk_ids.is_contiguous() and num_experts <= 1024):
            if _ITEMS["dpack"]:
                _st["dpack"] += 1
                res = dpack_align(topk_ids, block_size, num_experts)
                if _TAP["on"]:
                    tap("moe.pack.sorted", res[0].view(-1, 1))
                    tap("moe.pack.experts", res[1].view(-1, 1))
                return res
            _st["dpack_off"] += 1
        return orig(topk_ids, block_size, num_experts, expert_map, pad_sorted_ids, ignore_invalid_experts,
                    return_scatter_idx=return_scatter_idx)

    moe_align_block_size._vp_dpack = True
    MM.moe_align_block_size = moe_align_block_size
    _log(f"dpack installed on marlin_moe.moe_align_block_size (rows >= {_DPACK_MINM}, block {_DPACK_BLOCK or 'auto'})")


# ---------------------------------------------------------------------------------------------------------------
# TAPS (pf-v5, diagnostic, kernels/pf-det): exact per-row hashes of intermediate tensors of armed prefill forwards.
# ---------------------------------------------------------------------------------------------------------------
_TAPS_ON = os.environ.get("VP_PF_TAPS", "0") == "1"
_TAPDIR = os.environ.get("VP_PF_TAPDIR", "/cache/pf-taps")
_TAP_MINM = int(os.environ.get("VP_PF_TAP_MINM", "300"))  # above every CUDA-graph size (256): eager forwards
_TAP_NLOGITS = int(os.environ.get("VP_PF_TAP_LOGITS", "4"))
_TAP = {"gen": None, "left": 0, "on": False, "layer": None, "list": [], "seen": {}, "n": 0, "meta": {},
        "logits_left": 0, "logits_k": 0, "cur": -1}
_INTS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


@triton.jit
def _tap_kernel(X, OUT, LEN, C, SX, HAS_LEN: tl.constexpr, BLOCK: tl.constexpr):
    # Row r of X (an integer view of the tensor's bits): sum(v) * 1000003 + sum(v * (col + 1)), int64, wrapping.
    r = tl.program_id(0)
    n = C
    if HAS_LEN:
        n = tl.minimum(tl.maximum(tl.load(LEN + r).to(tl.int64), 0), C)
    acc1 = tl.zeros((BLOCK,), tl.int64)
    acc2 = tl.zeros((BLOCK,), tl.int64)
    base = X + r.to(tl.int64) * SX
    for c0 in range(0, C, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        v = tl.load(base + cols, mask=cols < n, other=0).to(tl.int64)
        acc1 += v
        acc2 += v * (cols.to(tl.int64) + 1)
    tl.store(OUT + r, tl.sum(acc1, 0) * 1000003 + tl.sum(acc2, 0))


def hash_rows(x, lens=None):
    """int64 [rows] exact hash of each row's bit pattern (rows = dim 0; a 1-D tensor is one column per row)."""
    if x.dtype == torch.bool:
        x = x.to(torch.uint8)
    x = x.reshape(x.shape[0], -1) if x.dim() >= 2 else x.reshape(-1, 1)
    if x.shape[1] > 1 and x.stride(1) != 1:
        x = x.contiguous()
    r, c = x.shape
    out = torch.zeros(r, dtype=torch.int64, device=x.device)
    if r == 0 or c == 0:
        return out
    xi = x.view(_INTS[x.element_size()])
    if lens is not None:
        lens = lens.reshape(-1)[:r].contiguous()
    _tap_kernel[(r,)](xi, out, lens if lens is not None else out, c, xi.stride(0), HAS_LEN=lens is not None,
                      BLOCK=min(1024, triton.next_power_of_2(c)))
    return out


def tap_layer(i):
    _TAP["layer"] = i


def tap(name, x, lens=None):
    if not _TAP["on"] or x is None:
        return
    if isinstance(x, (tuple, list)):
        for i, t in enumerate(x):
            tap(f"{name}.{i}", t)
        return
    if not isinstance(x, torch.Tensor):
        for f in ("routed", "shared", "shared_gate"):
            if isinstance(getattr(x, f, None), torch.Tensor):
                tap(f"{name}.{f}", getattr(x, f))
        return
    full = (f"L{_TAP['layer']:02d}." if _TAP["layer"] is not None else "") + name
    k = _TAP["seen"].get(full, 0)
    _TAP["seen"][full] = k + 1
    if k:
        full = f"{full}#{k}"
    try:
        h = hash_rows(x, lens)
    except Exception as e:  # noqa: BLE001  (a tap must never break the forward)
        _log(f"tap {full} failed: {type(e).__name__}: {str(e)[:160]}")
        return
    _TAP["list"].append((full, tuple(x.shape), str(x.dtype), h))


def taps_begin(num_tokens, input_ids=None, positions=None):
    if not _TAPS_ON or _TAP["left"] <= 0 or num_tokens < _TAP_MINM:
        return False
    _TAP["left"] -= 1
    _TAP.update(on=True, layer=None, list=[], seen={})
    _TAP["meta"] = {"num_tokens": int(num_tokens), "t": time.time(), "items": dict(_ITEMS)}
    tap("ids", input_ids)
    tap("pos", positions)
    return True


def _write(stem, lst, meta):
    import numpy as np
    os.makedirs(_TAPDIR, exist_ok=True)
    torch.cuda.synchronize()
    arrs, names = {}, []
    for i, (name, shape, dtype, h) in enumerate(lst):
        a = h.cpu().numpy()
        arrs[f"t{i:04d}"] = a
        names.append({"name": name, "shape": list(shape), "dtype": dtype, "rows": int(a.shape[0]),
                      "total": int(a.sum(dtype=np.int64))})
    np.savez(os.path.join(_TAPDIR, stem + ".npz"), **arrs)
    with open(os.path.join(_TAPDIR, stem + ".json"), "w") as f:
        json.dump({"meta": meta, "taps": names}, f)


def taps_end():
    if not _TAP["on"]:
        return
    _TAP["on"] = False
    _TAP["layer"] = None
    n = _TAP["n"]
    _TAP["n"] += 1
    _write(f"taps-{n:03d}", _TAP["list"], _TAP["meta"])
    _log(f"taps-{n:03d}: {len(_TAP['list'])} taps, {_TAP['meta']['num_tokens']} rows -> {_TAPDIR}")
    _TAP["list"] = []
    _TAP.update(logits_left=_TAP_NLOGITS, logits_k=0, cur=n)


def tap_logits(hidden, logits):
    _TAP["logits_left"] -= 1
    lst = [("hidden", tuple(hidden.shape), str(hidden.dtype), hash_rows(hidden))]
    if isinstance(logits, torch.Tensor):
        lst.append(("logits", tuple(logits.shape), str(logits.dtype), hash_rows(logits)))
    _write(f"taps-{_TAP['cur']:03d}-logits-{_TAP['logits_k']}", lst, {"rows": int(hidden.shape[0])})
    _TAP["logits_k"] += 1


_HOOK_SUFFIX = (".linear_attn.in_proj_qkvz", ".linear_attn.in_proj_ba", ".linear_attn.out_proj",
                ".self_attn.qkv_proj", ".self_attn.o_proj", ".indexer.index_qk_proj", ".mlp.gate", ".mlp.experts",
                ".shared_expert.gate_up_proj", ".shared_expert.down_proj", ".mlp.shared_expert_gate",
                ".ple.ple_embedding", ".ple.kv_proj")
_HOOK_IN = ("out_proj", "o_proj", "down_proj")


def taps_register(model):
    """Forward hooks (output, and input for the output projections) on the submodules named in _HOOK_SUFFIX."""
    if not _TAPS_ON:
        return
    n = 0
    for name, mod in model.named_modules():
        if not name.endswith(_HOOK_SUFFIX):
            continue
        short = ".".join(name.split(".")[-2:])

        def hook(m, inp, out, _s=short):
            if not _TAP["on"]:
                return
            if _s.endswith(_HOOK_IN) and inp:
                tap(_s + ".in", inp[0])
            tap(_s, out[0] if isinstance(out, tuple) else out)

        mod.register_forward_hook(hook)
        n += 1
    _log(f"taps: {n} module hooks")


def _gather_slots(cache, slots):
    """Rows of a paged cache [blocks, page, ...] at the given slots (-1: zeros), [len(slots), -1]."""
    page = cache.shape[1]
    s = slots.reshape(-1).long()
    sc = s.clamp(min=0)
    rows = cache[sc // page, sc % page].reshape(s.shape[0], -1)
    rows = rows.view(_INTS[rows.element_size()])
    return torch.where((s >= 0)[:, None], rows, torch.zeros_like(rows))


def _taps_install():
    """Wrap the module-level functions whose outputs the taps read (looked up as module globals at call time)."""
    import importlib
    import inspect

    def wrap(modname, fname, after):
        try:
            mod = importlib.import_module(modname)
        except Exception as e:  # noqa: BLE001
            _log(f"taps: cannot import {modname}: {e}")
            return
        orig = getattr(mod, fname, None)
        if orig is None:
            _log(f"taps: {modname}.{fname} not found")
            return
        sig = inspect.signature(orig)

        def wrapped(*args, **kwargs):
            res = orig(*args, **kwargs)
            if _TAP["on"]:
                try:
                    after(sig.bind(*args, **kwargs).arguments, res)
                except Exception as e:  # noqa: BLE001
                    _log(f"taps: {fname} tap failed: {type(e).__name__}: {str(e)[:160]}")
            return res

        setattr(mod, fname, wrapped)
        _log(f"taps: wrapped {modname}.{fname}")

    G = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"

    def a_conv(a, res):
        tap("gdn.conv.has_init", a.get("has_initial_state"))
        tap("gdn.conv.out", res)
        idx = a.get("cache_indices")
        if idx is not None:
            cs = a.get("conv_states") if a.get("conv_states") is not None else a["conv_state"]
            tap("gdn.conv.state", cs.index_select(0, idx.reshape(-1).long().clamp(min=0)))

    def a_fi(a, res):
        tap("gdn.fi.init", a.get("initial_state"))
        tap("gdn.fi.q", a.get("q"))
        tap("gdn.fi.k", a.get("k"))
        tap("gdn.fi.v", a.get("v"))
        tap("gdn.fi.g", a.get("g"))
        tap("gdn.fi.beta", a.get("beta"))
        tap("gdn.fi.out", res)

    def a_post(a, res):
        tap("gdn.postconv", res)

    def a_init(a, res):
        tap("gdn.init_states", res)
        tap("gdn.init_has", a.get("has_initial_state"))

    wrap(G, "gdn_prefill_conv", a_conv)
    wrap(G, "fused_post_conv_prep", a_post)
    wrap(G, "fi_chunk_gated_delta_rule", a_fi)
    wrap(G, "gather_initial_states", a_init)
    wrap(G, "causal_conv1d_fn", lambda a, r: tap("gdn.conv1d", r))

    P = "vllm.models.qwen4_exp.nvidia.ple_layer"
    wrap(P, "ple_gate", lambda a, r: tap("ple.gate", r))

    def a_pconv(a, res):
        tap("ple.conv.has_init", a.get("has_initial_states"))
        tap("ple.conv.res", a.get("residual"))

    wrap(P, "ple_conv", a_pconv)

    def a_prep(a, res):
        tap("qsa.prep.q_idx", a["q_out"])
        tap("qsa.prep.main", res)
        tap("qsa.prep.comp_cache", _gather_slots(a["compressed_cache"], a["compressed_slots"]))
        tap("qsa.prep.main_cache", _gather_slots(a["main_kv_cache"], a["main_slot_mapping"]))

    wrap("vllm.models.qwen4_exp.nvidia.qsa_indexer", "qsa_prepare", a_prep)

    Q = "vllm.models.qwen4_exp.nvidia.ops.qsa_indexer"

    def a_logits(a, res):
        off, nq = int(a["query_offset"]), int(a["num_queries"])
        vis = a["visible_blocks"][off:off + nq]
        tap("qsa.vis", vis)
        tap("qsa.logits", res, lens=vis)

    def a_topk(a, res):
        b = a["block_indices"]
        tap("qsa.sel.raw", b)
        if b.dim() == 2 and b.shape[0] and b.stride(1) == 1 and b.shape[1] & (b.shape[1] - 1) == 0:
            tap("qsa.sel.set", det_sort(b))

    wrap(Q, "_prefill_logits", a_logits)
    wrap(Q, "_topk", a_topk)

    try:  # router: top-k weights and ids of every MoE call
        from vllm.model_executor.layers.fused_moe.router.fused_moe_router import FusedMoERouter
        orig_sel = FusedMoERouter.select_experts

        def select_experts(self, hidden_states, router_logits, *args, **kwargs):
            res = orig_sel(self, hidden_states, router_logits, *args, **kwargs)
            if _TAP["on"]:
                tap("moe.router_in", router_logits)
                tap("moe.topk", res)
            return res

        FusedMoERouter.select_experts = select_experts
        _log("taps: wrapped FusedMoERouter.select_experts")
    except Exception as e:  # noqa: BLE001
        _log(f"taps: router wrap failed: {e}")


# ---------------------------------------------------------------------------------------------------------------
# QSA2 / QSA4 (pf-v7, kernels/pf-qsa): grouped-row QSA prefill attention, dispatched from the QSA wrapper below.
# ---------------------------------------------------------------------------------------------------------------
_QSA_DIR = os.environ.get("VP_PF_QSA_DIR", "")
_QSA_MINM = int(os.environ.get("VP_PF_QSA_MINM", "4096"))
_QSA_LO = int(os.environ.get("VP_PF_QSA_LO", "1024"))  # pf-v20 QSALO
_QSA = {"ok": False, "mod": None}


def _qsa_load():
    if not ({"qsa2", "qsa4"} & _AVAIL) or _QSA["mod"] is not None:
        return
    _QSA["mod"] = False
    try:
        import sys
        if _QSA_DIR and _QSA_DIR not in sys.path:
            sys.path.insert(0, _QSA_DIR)
        import pfqsa
        if not os.environ.get("PF_QSA_SO") or ("qsa4" in _AVAIL and not os.environ.get("PF_QSA_SO_G4")):
            raise RuntimeError("PF_QSA_SO / PF_QSA_SO_G4 not set (no JIT build inside the serve)")
        pfqsa.lib()
        if "qsa4" in _AVAIL:
            pfqsa.lib_g4()
        _QSA["mod"] = pfqsa
        _QSA["ok"] = True
        _log(f"qsa2/qsa4 loaded (pfqsa from {_QSA_DIR or 'sys.path'}, prefill rows >= {_QSA_MINM})")
        if "qsalo" in _AVAIL:
            if pfqsa.MIN_ROWS > _QSA_LO:
                raise RuntimeError(f"PF_QSA_MIN_ROWS {pfqsa.MIN_ROWS} > VP_PF_QSA_LO {_QSA_LO}")
            _log(f"qsalo: QSA4 from {_QSA_LO} rows when on (pfqsa floor {pfqsa.MIN_ROWS}; live "
                 f"{'on' if _ITEMS['qsalo'] else 'off'})")
    except Exception as e:  # noqa: BLE001  (never take the serve down: today's path)
        _log(f"qsa2/qsa4 unavailable ({e!r}); QSA attention stays stock")


# ---------------------------------------------------------------------------------------------------- W8PF (pf-v8)
# kernels/pf-w8: bit-identical prefill-chunk launches of our W8A16 dense GEMM (campaign_w8_gemv.py of pf-v8 =
# pub-v3's + w8_gemm_pf and its launch table, PF["on"] switch). Live key "w8pf" drives campaign_w8_gemv.PF["on"];
# calls counted through a wrapper on w8_gemm_pf (prefill chunks only: > GEMM_SMALL_M rows, eager).
_W8 = {"ok": False, "mod": None}


def _w8_sync():
    m = _W8["mod"]
    if m is not None and m.PF["on"] != _ITEMS["w8pf"]:
        m.PF["on"] = _ITEMS["w8pf"]


def _w8_install():
    if _W8["ok"]:
        return
    try:
        import vllm.campaign_w8_gemv as m
    except Exception as e:  # noqa: BLE001
        m = None
        _log(f"w8pf import failed: {type(e).__name__}: {e}")
    if m is None or not hasattr(m, "w8_gemm_pf") or not hasattr(m, "PF"):
        if "w8pf" in _AVAIL:
            _log("w8pf unavailable (campaign_w8_gemv without w8_gemm_pf)")
        return
    f = m.w8_gemm_pf

    def counted(*a, **k):
        _st["w8pf"] += 1
        return f(*a, **k)

    m.w8_gemm_pf = counted
    _W8.update(ok=True, mod=m)
    _w8_sync()
    _log(f"w8pf installed (PF launches {len(m.PF_LAUNCH)} + low {len(m.PF_LAUNCH_LOW)}, > {m.GEMM_SMALL_M} rows, "
         f"live {'on' if _ITEMS['w8pf'] else 'off'})")


# ------------------------------------------------------------------------------------------------------ CV (pf-v8)
# kernels/pf-gdn: the GDN causal conv + SiLU + post-conv prep in the epilogue of the in_proj_qkvz W8 GEMM (vllm/
# campaign_pf_gdn.py = kernels/pf-gdn/pf_gdn.py). The GDN layer (pf-v8 qwen_gdn_linear_attn.py, _pf_cv_forward) asks
# cv_wanted() for pure-prefill calls of more than 1024 rows (the W8 GEMM's (128, 128, 32) branch, which K2's main loop
# copies) and falls back to today's path on anything rung 1 did not cover (cv_skip, counted per reason). Arithmetic
# variants as resolved against the image's gdn_prefill_conv in kernels/pf-gdn/results/run2.log (a0): SQV 1, SPV 0,
# FTZ off; SHIFT 1 (store / reload, the fast variant); bitwise there on z, q, k, v, g, beta, conv state, kept raw rows.
_CV = {"mod": None, "skips": {}}
_CV_ARGS = dict(launch=(128, 128, 32, 4, 4), group_m=8, sqv=int(os.environ.get("VP_PF_CV_SQV", "1")),
                spv=int(os.environ.get("VP_PF_CV_SPV", "0")), ftz=os.environ.get("VP_PF_CV_FTZ", "0") == "1",
                shift=int(os.environ.get("VP_PF_CV_SHIFT", "1")), exact_l2=True, gate_f32=False, null_id=0)


def cv_wanted():
    if _ITEMS["cv"]:
        return True
    _st["cv_off"] += 1
    return False


def cv_skip(reason):
    _st["cv_skip"] += 1
    n = _CV["skips"].get(reason, 0)
    _CV["skips"][reason] = n + 1
    if n == 0:
        _log(f"cv: first fallback to today's path ({reason})")
    return None


def cv_count():
    _st["cv"] += 1


def cv_kernels():
    if _CV["mod"] is None:
        import vllm.campaign_pf_gdn as m
        _CV["mod"] = m
        _log(f"cv kernels loaded ({m.__file__}), args {_CV_ARGS}")
    return _CV["mod"]


_CV3_ARGS = dict(_CV_ARGS, launch=tuple(int(v) for v in os.environ.get("VP_PF_CV3_LAUNCH", "128,128,32,8,4").split(",")))


# CV4 / CV6 (pf-v16, kernels/pf-cv4, DECISIONS 2026-12-09 CV4-CV6): K2 epilogue EPI 3 (32-bit in-tile addressing, the
# centre tap re-read from the scratch rows, the exact L2 norm's butterfly as size-2 sums) and, from split_min rows, two
# launches (q / k tiles, then v / z tiles, so the v / z tiles compile without the norm). Same arithmetic per element.
_CV4_ARGS = dict(_CV_ARGS, epi=3, split_min=int(os.environ.get("VP_PF_CV4_T", "2048")))


def cv_args():
    if _ITEMS["cv4"]:
        _st["cv4"] += 1
        return _CV4_ARGS
    if _ITEMS["cv3"]:
        _st["cv3"] += 1
        return _CV3_ARGS
    return _CV_ARGS


# ---------------------------------------------------------------------------------------------------------------
# TFIX (pf-v9, kernels/pf-tfix, DECISIONS 2026-12-08 20:25): deterministic tie repair after the QSA indexer's prefill
# top-k (torch.ops._C.persistent_topk on GB10). Per row with more visible blocks than k: t = smallest selected key
# (order-preserving uint32 of the fp32 logit); only when keys == t straddle the boundary (c_eq > k - c_gt) is the row
# rewritten as every key > t plus the LOWEST-index keys == t (ascending): a set the stock op can itself return.
# Untied rows are untouched. Prefill calls only; decode untouched. For deterministic long-prompt gates.
# ---------------------------------------------------------------------------------------------------------------
_TF = {"ok": False, "cnt": None, "host": None}


@triton.jit
def _tf_key(v):
    b = v.to(tl.uint32, bitcast=True)
    return tl.where((b >> 31) == 1, ~b, b | 0x80000000)


@triton.jit
def _tfix_kernel(L, VIS, B, CNT, SL, SB, K: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    n = tl.load(VIS + r).to(tl.int32)
    if n > K:
        ks = tl.arange(0, K)
        idx = tl.load(B + r * SB + ks)
        sel = _tf_key(tl.load(L + r * SL + idx, mask=idx >= 0, other=0.0))
        sel = tl.where(idx >= 0, sel, 0xFFFFFFFF)
        t = tl.min(sel, axis=0)
        c_gt = 0
        c_eq = 0
        for s in range(0, n, BLOCK):
            offs = s + tl.arange(0, BLOCK)
            m = offs < n
            kk = _tf_key(tl.load(L + r * SL + offs, mask=m, other=0.0))
            c_gt += tl.sum((m & (kk > t)).to(tl.int32), axis=0)
            c_eq += tl.sum((m & (kk == t)).to(tl.int32), axis=0)
        k_eq = K - c_gt
        if c_eq > k_eq:
            tl.atomic_add(CNT, 1)
            out_pos = 0
            eq_seen = 0
            for s in range(0, n, BLOCK):
                offs = s + tl.arange(0, BLOCK)
                m = offs < n
                kk = _tf_key(tl.load(L + r * SL + offs, mask=m, other=0.0))
                gt = (m & (kk > t)).to(tl.int32)
                eq = (m & (kk == t)).to(tl.int32)
                eq_ex = tl.cumsum(eq, axis=0) - eq + eq_seen
                keep = gt | (eq & (eq_ex < k_eq).to(tl.int32))
                pos = tl.cumsum(keep, axis=0) - keep + out_pos
                tl.store(B + r * SB + pos, offs.to(tl.int32), mask=keep > 0)
                out_pos += tl.sum(keep, axis=0)
                eq_seen += tl.sum(eq, axis=0)


def _tfix_rows():
    h = _TF["host"]
    return int(h[0]) if h is not None else 0


def _tfix_install():
    if "tfix" not in _AVAIL or _TF.get("hooked"):
        return
    _TF["hooked"] = True
    try:
        import importlib
        import inspect

        mod = importlib.import_module("vllm.models.qwen4_exp.nvidia.ops.qsa_indexer")
        orig = mod._topk
        sig = inspect.signature(orig)
        want = ("logits", "visible_blocks", "token_topk", "compress_ratio", "block_indices", "topk_workspace",
                "topk_backend", "prefill")
        if tuple(sig.parameters) != want:
            raise RuntimeError(f"_topk signature differs: {tuple(sig.parameters)}")
    except Exception as e:  # noqa: BLE001  never take the serve down
        _log(f"tfix unavailable ({e!r}); prefill top-k stays stock")
        return

    def wrapped(logits, visible_blocks, token_topk, compress_ratio, block_indices, topk_workspace, topk_backend,
                prefill):
        orig(logits, visible_blocks, token_topk, compress_ratio, block_indices, topk_workspace, topk_backend,
             prefill)
        if not prefill or torch.cuda.is_current_stream_capturing():
            return
        if not _ITEMS["tfix"]:
            _st["tfix_off"] += 1
            return
        rows, k = block_indices.shape
        if rows == 0:
            return
        if (logits.dtype != torch.float32 or block_indices.dtype != torch.int32 or k & (k - 1)
                or logits.stride(1) != 1 or block_indices.stride(1) != 1):
            _st["tfix_off"] += 1
            return
        if _TF["cnt"] is None:
            _TF["cnt"] = torch.zeros(1, dtype=torch.int32, device=logits.device)
            _TF["host"] = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        _tfix_kernel[(rows,)](logits, visible_blocks, block_indices, _TF["cnt"], logits.stride(0),
                              block_indices.stride(0), K=k, BLOCK=1024, num_warps=4)
        _TF["host"].copy_(_TF["cnt"], non_blocking=True)  # read at report time, no sync here
        _st["tfix"] += 1

    wrapped.__wrapped__ = orig
    mod._topk = wrapped
    _TF["ok"] = True
    _log(f"tfix hook installed (qsa_indexer._topk, prefill only, live {'on' if _ITEMS['tfix'] else 'off'})")


# ---------------------------------------------------------------------------------------------------------------
# HUMD (pf-v10, kernels/pf-humd, DECISIONS 2026-12-08 20:45 + amendments): the routed experts' GEMM2 of the SILU path
# (prefill calls, rows >= VP_PF_SILU_MINM, never while capturing) on humming, with Marlin's epilogue rebuilt around it:
# humming GEMM2 with weight_scale_2 = 2^-S and Marlin-flushed FP8 group scales writes bf16(acc x 2^-S), Marlin's own
# magnitude, and WSUM replaces ops.moe_sum with bf16(sum_k fp32(bf16(R * bf16(w * gs_M)))): Marlin's mul_topk_weights
# epilogue + moe_sum, op for op. Only GEMM2's fp32 accumulation differs (class T). Weights: a second w2 copy in
# humming's layout (vllm/campaign_humd.py build(), vLLM's own converter, w2 only), made when the layer is converted
# for Marlin (fused_moe/oracle/nvfp4.prepare_nvfp4_moe_layer_for_marlin), 144 MiB per layer. Swapped only inside
# MarlinExperts.apply calls whose reduction is self.moe_sum (no LoRA, no post-GEMM2 hook, no expert_map, weights
# applied after GEMM2), so WSUM always consumes the rows. Live key "humd". VP_PF_HUMD_T64=1 (default): humming
# takes its block-64 tile from 11,008 routed rows up, so the (DPACK) alignment Marlin used is reused.
# ---------------------------------------------------------------------------------------------------------------
_HD = {"hooked": False, "ok": False, "entries": [], "byptr": None, "apply": None, "pending": None, "why": set(),
       "t64": os.environ.get("VP_PF_HUMD_T64", "1") == "1", "bytes": 0, "fails": 0}
_HG2_MINR = int(os.environ.get("VP_PF_HG2_MINR", "32768"))  # pf-v18: routed rows (m * top_k)
_APPLY_PARAMS = ("self", "output", "hidden_states", "w1", "w2", "topk_weights", "topk_ids", "activation",
                 "global_num_experts", "expert_map", "a1q_scale", "a2_scale", "workspace13", "workspace2",
                 "expert_tokens_meta", "apply_router_weight_on_input")


def _humd_skip(why):
    _st["humd_skip"] += 1
    if why not in _HD["why"]:
        _HD["why"].add(why)
        _log(f"humd skip (first time): {why}")


def _humd_entry(w2ptr):
    if _HD["byptr"] is None:
        _HD["byptr"] = {}
        for e in _HD["entries"]:
            w = getattr(e["layer"], "w2_weight", None)
            if w is not None:
                _HD["byptr"][w.data_ptr()] = e
        _log(f"humd: {len(_HD['byptr'])} of {len(_HD['entries'])} converted layers mapped to their Marlin w2, "
             f"{_HD['bytes'] / 2**30:.2f} GiB of humming w2")
    return _HD["byptr"].get(w2ptr)


def _humd_g2(p, act, out, m, topk, bs):
    """Runs humming GEMM2 into out and arms WSUM; False: the caller runs today's GEMM2."""
    ctx = _HD["apply"]
    if ctx is None:
        return False
    if not _ITEMS["humd"]:
        _st["humd_off"] += 1
        return False
    w2ptr, topk_ids, topk_w = ctx
    if p["w2"].data_ptr() != w2ptr:
        _humd_skip("w2 is not the apply call's")
        return False
    if not (p["mul_topk_weights_in_gemm2"] and not p["apply_router_weight_on_input"]) or p["bias2"] is not None \
            or p["w2_zeros"] is not None or p["topk_weights"].data_ptr() != topk_w.data_ptr():
        _humd_skip("GEMM2 is not the weighted, bias-free call")
        return False
    if not (out.is_contiguous() and act.is_contiguous() and topk_ids.is_contiguous() and topk_w.is_contiguous()
            and topk_w.dtype == torch.float32 and out.dtype == torch.bfloat16):
        _humd_skip("layout / dtype")
        return False
    e = _humd_entry(w2ptr)
    if e is None:
        _humd_skip("no humming w2 for this layer")
        return False
    vsm = m * topk
    tun = e["t64"] if (_HD["t64"] and e["t64"]) else None
    if tun is not None and _ITEMS["hg2t"] and e.get("t64t") and vsm > 11008:  # pf-v19 HG2T (over hg2)
        tun = e["t64t"]
        _st["hg2t"] += 1
    elif tun is not None and e.get("t64h") and vsm >= _HG2_MINR:  # pf-v18 HG2
        if _ITEMS["hg2"]:
            tun = e["t64h"]
            _st["hg2"] += 1
        else:
            _st["hg2_off"] += 1
    hb = _HS.block(e, vsm, tun)
    if hb == bs:
        sid, eid, ntp = p["sorted_token_ids"], p["expert_ids"], p["num_tokens_post_padded"]
    else:
        sid, eid, ntp = _hd_align(topk_ids, hb, e["E"], None, ignore_invalid_experts=True)[:3]
        _st["humd_align"] += 1
    _HS.g2(e, act, sid, eid, ntp, vsm, out, tun)
    _HD["pending"] = (out.data_ptr(), out, topk_w, e)
    return True


def _humd_install():
    global _HS, _hd_align
    if "humd" not in _AVAIL or _HD["hooked"]:
        return
    _HD["hooked"] = True
    try:
        import inspect

        import vllm.campaign_humd as _HS
        import vllm.model_executor.layers.fused_moe.oracle.nvfp4 as onv
        from vllm.model_executor.layers.fused_moe.experts import marlin_moe as mm
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size as _hd_align

        if not _SILU["ok"]:
            raise RuntimeError("needs the SILU hook (HUMD runs inside its prefill path)")
        orig_prep = onv.prepare_nvfp4_moe_layer_for_marlin
        orig_apply = mm.MarlinExperts.apply
        orig_sum = mm.MarlinExperts.moe_sum
        asig = inspect.signature(orig_apply)
        if tuple(asig.parameters) != _APPLY_PARAMS:
            raise RuntimeError(f"MarlinExperts.apply signature differs: {tuple(asig.parameters)}")
        if tuple(inspect.signature(orig_sum).parameters) != ("self", "input", "output", "topk_ids", "expert_map"):
            raise RuntimeError("MarlinExperts.moe_sum signature differs")
    except Exception as e:  # noqa: BLE001  never take the serve down
        _log(f"humd unavailable ({e!r}); GEMM2 + moe_sum stay stock")
        return

    def prep(*a, **kw):
        out = orig_prep(*a, **kw)
        try:
            layer, w2, s2, g2 = kw["layer"], kw["w2"], kw["w2_scale"], kw["w2_scale_2"]
            if not (w2.dtype == torch.uint8 and w2.dim() == 3 and s2.dtype == torch.float8_e4m3fn
                    and s2.shape[:2] == w2.shape[:2] and s2.shape[2] * 8 == w2.shape[2] and g2.dim() == 1):
                raise RuntimeError(f"unexpected w2 tensors {tuple(w2.shape)} {w2.dtype} / {tuple(s2.shape)} "
                                   f"{s2.dtype} / {tuple(g2.shape)}")
            e = _HS.build(w2, s2, g2, out[5], layer.moe_config, layer.params_dtype,
                          getattr(layer, "layer_name", "?"))
            e["layer"] = layer
            _HD["entries"].append(e)
            _HD["bytes"] += e["bytes"]
            if len(_HD["entries"]) == 1:
                _log(f"humd: first layer converted (S {e['S']}, {e['flushed']} flushed group scales, "
                     f"{e['bytes'] / 2**20:.1f} MiB, block-64 tuning {'yes' if e['t64'] else 'no'})")
        except Exception as ex:  # noqa: BLE001
            _HD["fails"] += 1
            if _HD["fails"] == 1:
                _log(f"humd: w2 conversion failed ({ex!r}); that layer stays stock")
        return out

    def apply(*a, **kw):
        b = asig.bind(*a, **kw)
        q = b.arguments
        self_ = q["self"]
        ok = (getattr(self_, "_lora_context", None) is None and q.get("expert_map") is None
              and not q.get("apply_router_weight_on_input", False)
              and not self_._uses_post_gemm2_hook(q["hidden_states"].shape[0]))
        _HD["apply"] = (q["w2"].data_ptr(), q["topk_ids"], q["topk_weights"]) if ok else None
        _HD["pending"] = None
        try:
            return orig_apply(*a, **kw)
        finally:
            _HD["apply"] = None
            if _HD["pending"] is not None:  # must never happen: the rows were left unreduced
                _HD["pending"] = None
                _st["humd_lost"] += 1
                _log("humd: rows armed but moe_sum not reached (lost)")

    def moe_sum(self, input, output, topk_ids, expert_map):
        pd = _HD["pending"]
        if pd is not None:
            _HD["pending"] = None
            if pd[0] == input.data_ptr() and expert_map is None and output.is_contiguous():
                e = pd[3]
                if not wf_defer(output, pd[1], pd[2], topk_ids, e):
                    _HS.wsum(pd[1], pd[2], topk_ids, e["gs_m"], output, e["S"])
                _st["humd"] += 1
                return
            _st["humd_lost"] += 1
            _log("humd: armed rows did not match moe_sum's input (lost)")
        return orig_sum(self, input, output, topk_ids, expert_map)

    onv.prepare_nvfp4_moe_layer_for_marlin = prep
    mm.MarlinExperts.apply = apply
    mm.MarlinExperts.moe_sum = moe_sum
    _HD["ok"] = True
    _log(f"humd hooks installed (oracle.nvfp4 Marlin prep, MarlinExperts.apply / moe_sum; block-64 tuning "
         f"{'on' if _HD['t64'] else 'off'}; live {'on' if _ITEMS['humd'] else 'off'})")
    if "hg2t" in _AVAIL:
        _log(f"hg2t: VP_PF_HG2T {os.environ.get('VP_PF_HG2T', '')!r} (live {'on' if _ITEMS['hg2t'] else 'off'})")
    if "hg2" in _AVAIL:
        _log(f"hg2: VP_PF_HG2 {os.environ.get('VP_PF_HG2', '')!r} from {_HG2_MINR} routed rows "
             f"(live {'on' if _ITEMS['hg2'] else 'off'})")


_HS = None
_hd_align = None


def late_install():
    """Called by model.py after its imports (qsa.py is loaded by then; the runner imports this module earlier)."""
    import sys
    _silu_install()  # pf-v6
    _w8_install()  # pf-v8
    _tfix_install()  # pf-v9 (before the taps, so the taps read the repaired selection)
    _humd_install()  # pf-v10 (after _silu_install: HUMD runs inside the SILU prefill path)
    _qsa_load()  # pf-v7
    if _TAPS_ON and not _TAP.get("installed"):
        _TAP["installed"] = True
        _taps_install()
    if "dpack" in _AVAIL and not _st.get("dpack_installed"):
        _st["dpack_installed"] = 1
        _dpack_install()
    if not (_DUMPDIR or "det" in _AVAIL or _TAPS_ON or _QSA["ok"]) or _DUMP.get("hooked"):
        return
    q = sys.modules.get("vllm.models.qwen4_exp.nvidia.qsa")
    if q is None or not hasattr(q, "qsa_nvfp4_paged_attention"):
        _log("qsa dump: qsa module not loaded, not installed")
        return
    _DUMP["hooked"] = True
    orig = q.qsa_nvfp4_paged_attention

    def wrapped(qt, k, v, block_ids, table, token_to_req, positions, compress_ratio, is_prefill, out, gate):
        if _DUMPDIR and _DUMP["left"] > 0 and is_prefill and qt.shape[0] >= _MINM:
            _DUMP["left"] -= 1
            os.makedirs(_DUMPDIR, exist_ok=True)
            import numpy as np
            r = qt.shape[0]
            np.savez(os.path.join(_DUMPDIR, f"qsa-{_DUMP['n']:03d}.npz"), block_ids=block_ids[:r].cpu().numpy(),
                     positions=positions[:r].cpu().numpy(), token_to_req=token_to_req[:r].cpu().numpy(),
                     compress_ratio=np.int64(compress_ratio), rows=np.int64(r))
            _DUMP["n"] += 1
            _st["dumped"] += 1
        g = 0
        r = qt.shape[0]
        if _QSA["ok"] and is_prefill and r >= _QSA_MINM:
            g = 4 if _ITEMS["qsa4"] else (2 if _ITEMS["qsa2"] else 0)
            if not g:
                _st["qsa_off"] += 1
        elif _QSA["ok"] and is_prefill and r >= _QSA_LO and "qsalo" in _AVAIL:  # pf-v20 QSALO
            if _ITEMS["qsalo"] and _ITEMS["qsa4"]:
                g = 4
                _st["qsalo"] += 1
            else:
                _st["qsalo_off"] += 1
        if g:  # pf-v7: the union is sorted by construction, so DET's sort is not needed on this path
            _QSA["mod"].GROUP = g
            _st[f"qsa{g}"] += 1
            res = _QSA["mod"].qsa_nvfp4_paged_attention(qt, k, v, block_ids, table, token_to_req, positions,
                                                        compress_ratio, is_prefill, out, gate)
            if _TAP["on"]:
                tap("qsa.attn.out", out)
            return res
        if is_prefill and qt.shape[0] >= _MINM:
            if _ITEMS["det"]:
                block_ids = det_sort(block_ids)
                _st["det"] += 1
            else:
                _st["det_off"] += 1
        res = orig(qt, k, v, block_ids, table, token_to_req, positions, compress_ratio, is_prefill, out, gate)
        if _TAP["on"]:  # pf-v5 TAPS
            tap("qsa.attn.q", qt)
            tap("qsa.attn.gate", gate)
            tap("qsa.attn.ids", block_ids)
            tap("qsa.attn.pos", positions)
            tap("qsa.attn.out", out)
        return res

    q.qsa_nvfp4_paged_attention = wrapped
    _log(f"qsa hook installed (dump -> {_DUMPDIR or 'off'}, det {'available' if 'det' in _AVAIL else 'no'}, "
         f"qsa2/qsa4 {'available' if _QSA['ok'] else 'no'})")


# ---------------------------------------------------------------------------------------------------------------
# HCF-T (pf-v12; kernels/pf-dn/dn.py, DECISIONS 2026-12-08 HCF-T). K2 as DN: BM rows x DN low-rank columns per program
# (block 0 also the inject columns), K2's loop and epilogue unchanged, so every launch is bitwise K2.
@triton.jit
def _dn_loop(rows, rmask, n_low, n_inj, out_ptr, rrms_ptr, w_ptr, wd_ptr, stride_out, stride_wd,
             K: tl.constexpr, HC_DIM: tl.constexpr, HC: tl.constexpr, RANK: tl.constexpr, NINJ: tl.constexpr,
             BM: tl.constexpr, DN: tl.constexpr, BK: tl.constexpr, WITH_INJ: tl.constexpr):
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, DN), tl.float32)
    acc_i = tl.zeros((BM, 16), tl.float32)
    for kb in range(0, K, BK):
        s = kb // HC_DIM
        r = tl.load(rrms_ptr + rows * HC + s, rmask, other=0.0)
        o = tl.load(out_ptr + rows[:, None] * stride_out + (kb + k)[None, :], rmask[:, None], other=0.0)
        w = tl.load(w_ptr + kb + k)
        y = o.to(tl.float32) * r[:, None]
        y += y * w.to(tl.float32)[None, :]
        a = y.to(out_ptr.dtype.element_ty)
        b = tl.load(wd_ptr + n_low[None, :] * stride_wd + (kb + k)[:, None])
        acc = tl.dot(a, b, acc)
        if WITH_INJ:
            bi = tl.load(wd_ptr + (RANK + n_inj)[None, :] * stride_wd + (kb + k)[:, None], (n_inj < NINJ)[None, :],
                         other=0.0)
            acc_i = tl.dot(a, bi, acc_i)
    return acc, acc_i


@triton.jit(do_not_specialize=["M"])
def _dn_kernel(out_ptr, rrms_ptr, w_ptr, wd_ptr, low_ptr, inj_ptr, M, stride_out, stride_wd,
               HC_DIM: tl.constexpr, HC: tl.constexpr, RANK: tl.constexpr, NINJ: tl.constexpr,
               BM: tl.constexpr, DN: tl.constexpr, BK: tl.constexpr, HAS_INJ: tl.constexpr, GROUP: tl.constexpr):
    K: tl.constexpr = HC * HC_DIM
    NB: tl.constexpr = RANK // DN
    pid = tl.program_id(0)
    n_tiles = tl.cdiv(M, BM)
    g = pid // (GROUP * NB)
    first = g * GROUP
    gsz = tl.minimum(n_tiles - first, GROUP)
    inside = pid % (GROUP * NB)
    tile = first + inside % gsz
    nb = inside // gsz
    rows = (tile * BM + tl.arange(0, BM)).to(tl.int64)
    rmask = rows < M
    n_low = nb * DN + tl.arange(0, DN)
    n_inj = tl.arange(0, 16)
    if HAS_INJ:
        if nb == 0:
            acc, acc_i = _dn_loop(rows, rmask, n_low, n_inj, out_ptr, rrms_ptr, w_ptr, wd_ptr, stride_out, stride_wd,
                                  K, HC_DIM, HC, RANK, NINJ, BM, DN, BK, True)
            tl.store(inj_ptr + rows[:, None] * NINJ + n_inj[None, :], acc_i, rmask[:, None] & (n_inj < NINJ)[None, :])
        else:
            acc, acc_i = _dn_loop(rows, rmask, n_low, n_inj, out_ptr, rrms_ptr, w_ptr, wd_ptr, stride_out, stride_wd,
                                  K, HC_DIM, HC, RANK, NINJ, BM, DN, BK, False)
    else:
        acc, acc_i = _dn_loop(rows, rmask, n_low, n_inj, out_ptr, rrms_ptr, w_ptr, wd_ptr, stride_out, stride_wd,
                              K, HC_DIM, HC, RANK, NINJ, BM, DN, BK, False)
    x = acc.to(low_ptr.dtype.element_ty).to(tl.float32) / HC
    x = x * tl.sigmoid(x)
    tl.store(low_ptr + rows[:, None] * RANK + n_low[None, :], x, rmask[:, None])


_DNT = _parse_launch(os.environ.get("VP_PF_DNT", "3286:128,64,32,4,4;4550:64,64,64,4,3;9216:64,128,32,4,4;"
                                                 "1000000:64,64,64,4,3"), 5)
_K3T = _parse_launch(os.environ.get("VP_PF_K3T", "32,256,32,8,3"), 5)


def hcft_down(out, rrms, norm_w, w_down, rank, ninj, hc_count, launch):
    bm, dn, bk, warps, stages = launch
    m = out.shape[0]
    low = out.new_empty(m, rank)
    inj = out.new_empty(m, ninj) if ninj else None
    assert norm_w.numel() == out.shape[1] and w_down.stride(1) == 1 and w_down.shape[1] == out.shape[1]
    assert rank % dn == 0
    _dn_kernel[(triton.cdiv(m, bm) * (rank // dn),)](
        out, rrms, norm_w, w_down, low, inj if ninj else low, m, out.stride(0), w_down.stride(0),
        out.shape[1] // hc_count, hc_count, rank, max(ninj, 1), bm, dn, bk, ninj > 0, 8,
        num_warps=warps, num_stages=stages)
    return low, inj


def install():
    if getattr(torch, "_vp_pf", False):
        return
    torch._vp_pf = True
    atexit.register(_report, True)
    if _LIVE:
        _poller()
    _log(f"installed (items {_ITEMS}, live {_LIVE or 'no'}, min rows {_MINM} (hcf {_HCF_MINM}, hcf2 {_HCF2_MINM}), "
         f"down {_DOWN}, mix {_MIX}; hcf2 strip {_STRIP}, ahead {_AHEAD}, down {_DOWN2_T}, mix {_MIX2_T}, ev {_EV2}, "
         f"k1 per row {_K1ROW}, k1 programs {_K1P}, prio {_PRIO}, strips from {_STRIP_MINM} rows; hcft down {_DNT} mix {_K3T})")


install()
