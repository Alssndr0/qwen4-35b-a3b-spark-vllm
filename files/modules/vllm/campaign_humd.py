# New file in github.com/Alssndr0/qwen4-35b-a3b-spark-vllm (Apache-2.0), loaded by vLLM as vllm/campaign_humd.py; see PATCHES.md.
"""HUMD serve-side helpers (kernels/pf-humd; DECISIONS 2026-12-08 20:45 + amendments). Used by bench_humd.py (rung 1
checks these exact functions against the reference path) and copied into the campaign patch (pf-v10).

  build(w2, w2_scale, w2_scale_2, gs_m, moe_config, params_dtype, layer_name)
      -> entry: the w2 sublayer in humming's layout, converted by vLLM's own converter (w2 only), with Marlin's
         flushed FP8 group scales and weight_scale_2 = gs_true / gs_M = 2^-S; plus S, gs_M, configs.
         w2 / w2_scale / w2_scale_2: the checkpoint tensors as the modelopt loader fills them (uint8 [E, H, I/2],
         float8_e4m3fn [E, H, I/16], fp32 [E]); gs_m: Marlin's processed w2 global scale (fp32 [E]).
  g2(entry, act, sorted_ids, expert_ids, num_tokens_padded, valid_shape_m, out, tuning=None)
      -> out = bf16(acc x 2^-S), humming GEMM2 (indexed, top_k 1), the same call HummingExpertsBase.humming_forward
         makes for "w2" when the input needs no processing (bf16, W4A16, no activation).
  block(entry, valid_shape_m, tuning=None) -> the M block size the tuning picks (the alignment it needs).
  wsum(rows, w, ids, gs_m, out, S) -> Marlin's mul_topk_weights epilogue + ops.moe_sum, op for op.
"""
import json
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _wsum_kernel(R, W, IDS, GS, OUT, INV, H: tl.constexpr, TOPK: tl.constexpr, S: tl.constexpr,
                 BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        w = tl.load(W + t * TOPK + k)
        e = tl.load(IDS + t * TOPK + k)
        g = tl.load(GS + e)
        wb = (w * g).to(tl.bfloat16)  # Marlin: Cdtype::float2num(topk_weight * global_scale), RN
        wl = wb.to(tl.float32) * INV  # INV = 2^-S (exact); 2^-S times this normal value stays normal
        rb = tl.load(R + (t * TOPK + k) * H + cols)
        ri = rb.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        ex = (ri >> 7) & 0xFF
        mt = ri & 0x7F
        sig = tl.where(ex == 0, mt, mt + 128)
        e2 = tl.where(ex == 0, 1, ex) - 134 + S  # R x 2^S = sig x 2^e2: a normal fp32, built without a multiply
        pw = ((e2 + 127) << 23).to(tl.float32, bitcast=True)  # of a subnormal (denormal-mode independent)
        v = sig.to(tl.float32) * pw
        v = tl.where((ri >> 15) != 0, -v, v)
        p = (v * wl).to(tl.bfloat16)  # = __hmul2(R, wb): the exact product (<= 16 bits, normal), one RN
        acc += p.to(tl.float32)  # moe_sum_vec_kernel: fp32 from 0, k ascending, one bf16 round
    tl.store(OUT + t * H + cols, acc.to(tl.bfloat16))


def wsum(rows, w, ids, gs_m, out, S, block=1024, warps=4):
    m, topk = w.shape
    h = out.shape[1]
    _wsum_kernel[(m, h // block)](rows, w, ids, gs_m, out, 2.0 ** -S, H=h, TOPK=topk, S=S, BLOCK=block,
                                  num_warps=warps)
    return out


class _W2Only(torch.nn.Module):
    """The attributes vLLM's humming converter reads, holding the w2 sublayer only."""

    def __init__(self, moe_config, params_dtype, layer_name, tensors):
        super().__init__()
        self.moe_config, self.params_dtype, self.layer_name = moe_config, params_dtype, layer_name
        self.num_experts = moe_config.num_local_experts
        self.hidden_size = moe_config.hidden_dim
        self.intermediate_size_per_partition = moe_config.intermediate_size_per_partition
        for k, v in tensors.items():
            self.register_parameter(k, torch.nn.Parameter(v, requires_grad=False))


def build(w2, w2_scale, w2_scale_2, gs_m, moe_config, params_dtype, layer_name):
    from vllm.model_executor.layers.quantization.utils.humming import convert_to_humming_moe_kernel_format
    from vllm.model_executor.utils import get_live_param
    from vllm.utils.humming import GemmType, create_humming_locks, get_heuristics_config

    # exact test (torch.log2 is not exact on powers of 2: it returned 118.99999999999999 for 2^119, smoke 21:04)
    mant, ex = torch.frexp(gs_m.double() / w2_scale_2.double())
    S = int(ex.flatten()[0].item()) - 1
    if not (bool(torch.all(mant == 0.5)) and bool(torch.all(ex == S + 1))):
        raise RuntimeError(f"gs_M / gs_true is not one power of 2 (mantissas {mant.unique()[:4].tolist()}, "
                           f"exponents {ex.unique()[:4].tolist()})")
    sf = 2.0 ** (119 - S)  # nvfp4_marlin_process_global_scale: gs * 2^119 / scale_factor (bf16 activations)
    f = w2_scale.float()
    flush = (f > 0) & (f * sf * 128 < 2)  # nvfp4_marlin_process_scales: (s * sf) * 2^7 < 2 -> 0
    su = w2_scale.view(torch.uint8).clone()
    su[flush] = 0
    mod = _W2Only(moe_config, params_dtype, layer_name, {
        "w2_weight": w2.clone(),
        "w2_weight_scale": su.view(torch.float8_e4m3fn),
        "w2_weight_scale_2": torch.full_like(w2_scale_2, 2.0 ** -S, dtype=torch.float32),
    })
    E, H = w2.shape[0], w2.shape[1]
    I = w2.shape[2] * 2
    convert_to_humming_moe_kernel_format(mod, quant_config={"quant_method": "modelopt", "quant_algo": "nvfp4"},
                                         sublayer_configs={"w2": {"shape_n": H, "shape_k": I}})
    cfg = mod.humming_configs["w2"]
    tuning = get_heuristics_config(layer_config=cfg, use_f16_accum=False, use_batch_invariant=False,
                                   gemm_type=GemmType.INDEXED)
    compute = json.dumps({"use_batch_invariant": False, "use_f16_accum": False,
                          "gemm_type": GemmType.INDEXED.value})
    tc = nsk([list(x) for x in tuning]) if os.environ.get("HUMD_NSK", "1") != "0" else [list(x) for x in tuning]
    c64 = [c for lo, hi, c in tc if c.get("block_shape", [0])[0] == 64 and lo >= 11008]
    t64 = json.dumps([[lo, hi, (c64[0] if lo >= 11008 else c)] for lo, hi, c in tc]) if c64 else None
    # pf-v18 HG2: the block-64 entry with VP_PF_HG2 overrides (JSON dict, e.g. {"raster_group_m": 8}); no stream-K,
    # warp_k == block_k required (each output element keeps its K chain: bitwise, kernels/pf-hg2)
    t64h = None
    ov = json.loads(os.environ.get("VP_PF_HG2", "") or "{}")
    if c64 and ov:
        h = dict(c64[0], **ov)
        if h.get("use_stream_k") or h["warp_shape"][2] != h["block_shape"][2]:
            print(f"VP-PF: hg2 refused (VP_PF_HG2 {ov}: stream-K or an intra-CTA K split would change the K chain)",
                  flush=True)
        else:
            t64h = json.dumps([[lo, hi, (h if lo >= 11008 else c)] for lo, hi, c in tc])
    # pf-v19 HG2T: VP_PF_HG2T = [[lo, hi, overrides], ...] (routed rows, lo < rows <= hi) replacing every tuning range
    # from 11,008 rows up; each band = the block-64 entry + its overrides (block 64 kept: Marlin's alignment reused)
    t64t = None
    bands = json.loads(os.environ.get("VP_PF_HG2T", "") or "[]")
    if c64 and bands:
        why = None
        if any(lo < 11008 < hi for lo, hi, c in tc):
            why = "a tuning range straddles 11,008 rows"
        if bands[0][0] != 11008 or any(b[1] != n[0] for b, n in zip(bands, bands[1:])) or bands[-1][1] < (1 << 30):
            why = why or f"bands do not tile (11008, 2^30]: {bands}"
        out = [[lo, hi, c] for lo, hi, c in tc if hi <= 11008]
        for lo, hi, ov in bands:
            h = dict(c64[0], **ov)
            if h.get("use_stream_k") or h["warp_shape"][2] != h["block_shape"][2] or h["block_shape"][0] != 64:
                why = why or f"band {lo}-{hi} {ov}: stream-K, an intra-CTA K split or block_m != 64"
            out.append([lo, hi, h])
        if why:
            print(f"VP-PF: hg2t refused ({why})", flush=True)
        else:
            t64t = json.dumps(out)
    return dict(
        mod=mod, cfg=cfg, cfg_str=cfg.to_str(), tuning=tc, tuning_str=json.dumps(tc), t64=t64, t64h=t64h, t64t=t64t,
        compute=compute,
        weight=mod.w2_weight, weight_scale=get_live_param(mod, "w2_weight_scale"),
        zero_point=get_live_param(mod, "w2_zero_point"), bias=get_live_param(mod, "w2_bias"),
        weight_scale_2=get_live_param(mod, "w2_weight_scale_2"), S=S, gs_m=gs_m.detach().float().contiguous(),
        flushed=int(flush.sum()), locks=create_humming_locks(w2.device), E=E, H=H, I=I,
        bytes=sum(t.numel() * t.element_size() for t in (mod.w2_weight, get_live_param(mod, "w2_weight_scale"),
                                                         get_live_param(mod, "w2_weight_scale_2"))
                  if t is not None))


def nsk(tc):
    """HUMD-NSK (DECISIONS 2026-12-08 21:09): stream-K off in every tuning entry. humming's sm120 _tune_moe_w4a16
    turns stream-K on for MoE W4A16 below ~43 tokens per expert; stream-K splits a tile's K over CTAs by the call's
    total work, so a row's sum depended on the call (rung 1 (c) failed at M 1344). Block shapes are kept."""
    out = []
    for lo, hi, c in tc:
        c = dict(c)
        if c.get("use_stream_k", False):
            c["use_stream_k"] = False  # num_sms kept: humming itself pairs it with use_stream_k False (sm120.py:365)
        out.append([lo, hi, c])
    return out


def block(entry, valid_shape_m, tuning=None):
    tc = entry["tuning"] if tuning is None else json.loads(tuning)
    for lo, hi, c in tc:
        if lo < valid_shape_m <= hi:
            return c["block_shape"][0]
    return 64


def g2(entry, act, sorted_ids, expert_ids, num_tokens_padded, valid_shape_m, out, tuning=None):
    from vllm.utils.humming import humming_forward
    return humming_forward(
        entry["cfg"], inputs=act, weight=entry["weight"], weight_scale=entry["weight_scale"],
        zero_point=entry["zero_point"], bias=entry["bias"], weight_scale_2=entry["weight_scale_2"],
        input_scale=None, input_scale_2=None, outputs=out, locks=entry["locks"], sorted_ids=sorted_ids,
        expert_ids=expert_ids, num_tokens_padded=num_tokens_padded, top_k=1, valid_shape_m=valid_shape_m,
        compute_config=entry["compute"], tuning_config=entry["tuning_str"] if tuning is None else tuning)
