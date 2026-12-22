# New file in github.com/Alssndr0/qwen4-35b-a3b-spark-vllm (Apache-2.0), loaded by vLLM as vllm/campaign_vp_w8.py; see PATCHES.md.
"""(hd1-v2 = hd1-v1; hd1-v1 = vp-w8dense-v4 + VP_HD1, the INT8 hyper-connection chain of vllm/campaign_hc_chain.py.)
Campaign patch (vp-w8dense-v4: v3 + the drafter's in-boot INT8 / BF16 A/B switch, VP_W8_DRAFT_LIVE; without that
 env the files behave exactly as vp-w8dense-v3).
 vp-w8dense-v3: v2 + the KT2 mid-row launch table in campaign_w8_gemv; log line names it.
 vp-w8dense-v2 (= v1 + small-M mode for hc / drafter; qwen4-35b-spark, DECISIONS VP2, VP3b): INT8 W8A16 dense layers and LM head on the
myllmbox vLLM one-box (vLLM f247de72b + their patches).

Same INT8 values as campaign_w8_gemv.quantize: per output
row s = absmax / 127 in fp32, q = clamp(round(w / s), -128, 127) as int8, the scale kept BF16-rounded (fp32 tensor).
Served by campaign_w8_gemv.w8_linear (Triton GEMV up to 16 rows, Triton GEMM above). Per-row quantization
does not depend on how rows are grouped, so vLLM's merged projections (in_proj_qkvz, qkv_proj, ple.kv_proj) carry the
same codes as split ones.

Called once from model_runner.load_model after the target AND the drafter are loaded (the drafter's NVFP4 head copy,
MBX_DFLASH_DRAFT_HEAD, is made from the BF16 head before this). Only the target model's modules are visited.
Switches: VP_W8_DENSE=<regex, re.search on vLLM module names> (unset: no dense layer); VP_W8_LMHEAD=1 the target head;
VP_W8_HC=1 the hyper-connection projections (input_mix_weight_down_block_inject / input_mix_weight_down /
input_mix_weight_up) with hcmix-v1's formula (same codes, scale kept fp32, not BF16-rounded); their fused CuTeDSL
down+SiLU kernel reads the BF16 weight, so it is switched off for converted modules and the module call (w8_linear)
serves them. vLLM merges the 4 injection rows into the down matrix: those rows are INT8 here.
VP_W8_DRAFT=<regex on the drafter's module names> the drafter's BF16 linears (class D: only acceptance can move),
same formula as the dense layers; emptied (context-KV-only) and non-BF16 weights are skipped.
v2: VP_W8_HC_MAXM=m / VP_W8_DRAFT_MAXM=m (default 0 = every row count, as v1) keep the BF16 weight and add the INT8
copy beside it; the INT8 path serves calls of <= m rows, the module's own BF16 method serves larger ones. For hc the
fused CuTeDSL down+SiLU kernel stays on and only calls of <= m rows are sent through the module (INT8). Memory grows by the INT8 copies instead of shrinking.
Logs the count, bytes and a per-run checksum (sum of codes, sum of scales x 1e6) so two boots can be compared.
"""
import json
import os
import re
import threading
import time

import torch
from torch import nn

from vllm.logger import init_logger

log = init_logger("vllm.campaign_vp_w8")

_BF16_METHODS = ("UnquantizedLinearMethod", "Qwen4ExpLowLatencyLinearMethod", "UnquantizedEmbeddingMethod",
                 "Qwen4ExpLowLatencyEmbeddingMethod")


class CampaignW8Method:
    """Stand-in quant method: plain row-major INT8 weight [N, K] + fp32 scale [N]; nothing to do after loading."""

    def __init__(self, n, k):
        self.n, self.k = n, k

    def process_weights_after_loading(self, layer):
        return

    def apply(self, layer, x, bias=None):
        from vllm.campaign_w8_gemv import w8_linear

        y = w8_linear(x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16), layer.weight, layer.weight_scale)
        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        return y if bias is None else y + bias

    # ParallelLMHead calls quant_method.embedding() only for input embeddings; the target head never embeds.
    def embedding(self, layer, input_):
        raise RuntimeError("campaign_vp_w8: an INT8 head cannot embed")


class CampaignW8SmallMMethod:
    """Dual copy: INT8 (layer.vp_q8, layer.vp_s8) for <= maxm rows, the original BF16 method above."""

    def __init__(self, n, k, maxm, orig):
        self.n, self.k, self.maxm, self.orig = n, k, maxm, orig

    def process_weights_after_loading(self, layer):
        return

    def apply(self, layer, x, bias=None):
        rows = x.numel() // x.shape[-1]
        if rows > self.maxm:
            return self.orig.apply(layer, x, bias)
        from vllm.campaign_w8_gemv import w8_linear

        y = w8_linear(x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16), layer.vp_q8, layer.vp_s8)
        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        return y if bias is None else y + bias

    def embedding(self, layer, input_):
        return self.orig.embedding(layer, input_)


class CampaignW8LiveMethod:
    """vp-w8dense-v4 (DECISIONS VP9DL): the drafter's in-boot A/B. The BF16 weight stays (layer.weight) and the INT8
    copy sits beside it (layer.vp_q8, layer.vp_s8); calls of <= maxm rows run campaign_w8_gemv.dual_gemv, which reads
    the live device flag (INT8 or BF16 arm) inside the kernel, so CUDA graph replays follow the flag; larger calls run
    the module's original BF16 method."""

    def __init__(self, n, k, maxm, orig, flag):
        self.n, self.k, self.maxm, self.orig, self.flag = n, k, maxm, orig, flag

    def process_weights_after_loading(self, layer):
        return

    def apply(self, layer, x, bias=None):
        rows = x.numel() // x.shape[-1]
        if rows == 0 or rows > self.maxm:
            return self.orig.apply(layer, x, bias)
        from vllm.campaign_w8_gemv import dual_gemv

        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        y = dual_gemv(x2, layer.vp_q8, layer.vp_s8, layer.weight, self.flag).view(*lead, self.n)
        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        return y if bias is None else y + bias

    def embedding(self, layer, input_):
        return self.orig.embedding(layer, input_)


_LIVE = {"flag": None, "path": None, "value": None, "thread": None}
# hd1-v1 (campaign 2, DECISIONS HD1): VP_HD1=1 runs the combine mixers' hc chain (<= VP_W8_HC_MAXM rows, INT8
# copies) through vllm/campaign_hc_chain.py (split-K down + SiLU, fused up + gate mix).
_HD1 = None
if os.environ.get("VP_HD1", "0") == "1":
    import vllm.campaign_hc_chain as _HD1
_HD1_LOGGED = []


def _read_live(path):
    """The live file's "draft_int8" as 0 / 1, or None when the file is missing or unreadable (keep the last value)."""
    try:
        with open(path) as f:
            d = json.load(f)
        return 1 if int(d.get("draft_int8", 0)) else 0
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _live_flag(path, device):
    """The persistent device flag (int32, one element) and its poller thread, made once per process. The flag starts
    at the file's value at load time. The thread wakes every 0.25 s and writes the flag on a side stream only when the
    file's value changes (no CUDA call otherwise, so it never touches a stream while the engine captures graphs at
    boot: do not edit the file during the boot)."""
    if _LIVE["flag"] is not None:
        return _LIVE["flag"]
    v = _read_live(path)
    v = 0 if v is None else v
    flag = torch.full((1,), v, dtype=torch.int32, device=device)
    side = torch.cuda.Stream(device=device)
    _LIVE.update(flag=flag, path=path, value=v)

    def loop():
        torch.cuda.set_device(device)
        while True:
            time.sleep(0.25)
            nv = _read_live(path)
            if nv is None or nv == _LIVE["value"]:
                continue
            try:
                with torch.cuda.stream(side):
                    flag.fill_(nv)
                side.synchronize()
            except Exception as e:  # keep serving; the next poll retries
                log.warning("campaign_vp_w8: drafter live switch write failed (%s)", e)
                continue
            _LIVE["value"] = nv
            log.info("campaign_vp_w8: drafter live switch -> %s", "int8" if nv else "bf16")

    t = threading.Thread(target=loop, name="vp-draft-live", daemon=True)
    t.start()
    _LIVE["thread"] = t
    return flag


def _patch_hc_down(parent, maxm):
    """Instance-level _down_and_inject: calls of <= maxm rows go through the module (INT8 copy), larger calls keep
    the original method (their fused CuTeDSL down+SiLU on the BF16 weight)."""
    import sys
    import types

    if getattr(parent, "_vp_down_patched", False) or not getattr(parent, "use_combine", False):
        return
    orig = parent._down_and_inject
    hc_silu = sys.modules[type(parent).__module__].hc_silu

    def _down_and_inject(self, xn):
        if xn.shape[0] <= maxm:
            if _HD1 is not None:  # hd1-v1 (campaign 2, DECISIONS HD1)
                dm, um = self.input_mix_weight_down_block_inject, self.input_mix_weight_up
                q, uq = getattr(dm, "vp_q8", None), getattr(um, "vp_q8", None)
                if q is not None and uq is not None and _HD1.supported(xn, q, uq, self.hc_lowrank, self.hc_count):
                    d, t = _HD1.hd1_down(xn, q, dm.vp_s8, uq, self.hc_lowrank, self.hc_count,
                                         _HD1.launch_for(xn.shape[0]))
                    return t, d[:, self.hc_lowrank:self.hc_lowrank + self.hc_count]
            d = self.input_mix_weight_down_block_inject(xn)
            lowrank, injection, _ = d.split([self.hc_lowrank, self.hc_count, self.pad_size], dim=-1)
            return hc_silu(lowrank, self.hc_count), injection
        return orig(xn)

    parent._down_and_inject = types.MethodType(_down_and_inject, parent)
    parent._vp_down_patched = True
    if _HD1 is not None:
        orig_up = parent._up_gate_mix

        def _up_gate_mix(self, lowrank, xn):
            if xn.shape[0] <= maxm:
                um = self.input_mix_weight_up
                uq = getattr(um, "vp_q8", None)
                dq = getattr(self.input_mix_weight_down_block_inject, "vp_q8", None)
                if (uq is not None and dq is not None and lowrank.is_contiguous()
                        and lowrank.shape[1] == self.hc_lowrank and lowrank.dtype == torch.bfloat16
                        and _HD1.supported(xn, dq, uq, self.hc_lowrank, self.hc_count)):
                    return _HD1.hd1_up(lowrank, xn, uq, um.vp_s8, self.hc_count, _HD1.launch_for(xn.shape[0]))
            return orig_up(lowrank, xn)

        parent._up_gate_mix = types.MethodType(_up_gate_mix, parent)
        if not _HD1_LOGGED:
            _HD1_LOGGED.append(1)
            log.info("[VP-HD1] hyper-connection chain on INT8 copies: split-K down + SiLU, fused up + gate mix, "
                     "<= %d rows, launch table %s", min(maxm, _HD1.MAX_M), _HD1.TABLE)


def convert_target(model: nn.Module, drafter: nn.Module | None = None) -> int:
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    pat = os.environ.get("VP_W8_DENSE", "")
    rx = re.compile(pat) if pat else None
    head = os.environ.get("VP_W8_LMHEAD", "0") == "1"
    hc = os.environ.get("VP_W8_HC", "0") == "1"
    hc_rx = re.compile(r"(attn|mlp|final)?.*hyper_connection.*\.(input_mix_weight_down_block_inject|input_mix_weight_down|"
                       r"input_mix_weight_up)$|\.(input_mix_weight_down_block_inject|input_mix_weight_down|input_mix_weight_up)$")
    n_hc = 0
    done, skipped, saved, errs = 0, [], 0, []
    csum_q, csum_s = 0, 0.0
    dpat = os.environ.get("VP_W8_DRAFT", "")
    drx = re.compile(dpat) if dpat else None
    n_draft = 0
    hc_maxm = int(os.environ.get("VP_W8_HC_MAXM", "0") or 0)
    draft_maxm = int(os.environ.get("VP_W8_DRAFT_MAXM", "0") or 0)
    live_path = os.environ.get("VP_W8_DRAFT_LIVE", "")  # vp-w8dense-v4: drafter A/B (dual kernel, <= 16 rows)
    if live_path:
        draft_maxm = min(draft_maxm or 16, 16)
    n_live = 0
    extra = 0
    own = None
    if os.environ.get("VP_WEIGHTS"):  # this recipe's own weight files: experts, dense layers, head (vp_weights.py)
        from vllm import vp_weights
        vp_weights.install_experts(model)
        own = vp_weights.Dense()
        if vp_weights.DRAFT_BITS and drafter is not None:
            vp_weights.convert_drafter(drafter)
            drx = None
    items = [(name, mod, False) for name, mod in model.named_modules()]
    if drx is not None and drafter is not None:
        items += [("drafter." + name, mod, True) for name, mod in drafter.named_modules()]
    for name, mod, is_draft in items:
        if is_draft:
            from vllm.model_executor.layers.linear import LinearBase as _LB
            w0 = getattr(mod, "weight", None)
            if not (isinstance(mod, _LB) and drx.search(name[len("drafter."):]) and isinstance(w0, torch.Tensor)
                    and w0.dim() == 2 and w0.numel() > 0 and w0.dtype == torch.bfloat16):
                continue
        is_head = isinstance(mod, ParallelLMHead) and not is_draft
        if is_head:
            if not head or re.search(r"(mtp|visual|draft)", name):
                continue
        is_hc = (not is_draft) and hc and isinstance(mod, LinearBase) and bool(hc_rx.search(name)) and not re.search(r"(mtp|visual)", name)
        if is_head or is_hc or is_draft:
            pass
        elif not (rx is not None and isinstance(mod, LinearBase) and rx.search(name)):
            continue
        w = getattr(mod, "weight", None)
        meth = type(getattr(mod, "quant_method", None)).__name__
        if not (isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16 and w.dim() == 2) or meth not in _BF16_METHODS:
            skipped.append(f"{name} ({meth}, {getattr(w, 'dtype', None)})")
            continue
        w = w.data
        n, k = int(w.shape[0]), int(w.shape[1])
        if own is not None and not is_hc and not is_draft and own.convert(mod, name):
            if is_head:
                mod._campaign_w8_head = True
            del w
            continue
        s = w.float().abs().amax(dim=1).clamp_min(1e-12) / 127.0
        q8 = torch.clamp(torch.round(w.float() / s[:, None]), -128, 127).to(torch.int8).contiguous()
        s8 = s.contiguous() if is_hc else s.to(torch.bfloat16).float().contiguous()   # hcmix-v1 keeps the fp32 scale
        x = torch.randn(4, k, device=w.device, dtype=torch.bfloat16)
        ref = torch.nn.functional.linear(x, w).float()
        holder = nn.Module()
        holder.weight, holder.weight_scale = q8, s8
        out = CampaignW8Method(n, k).apply(holder, x).float()
        err = ((out - ref).norm() / ref.norm().clamp(min=1e-12)).item()
        errs.append(err)
        if not err < 0.05:
            skipped.append(f"{name} rel.err {err:.4f}")
            continue
        csum_q += int(q8.sum(dtype=torch.int64).item())
        csum_s += float(s8.double().sum().item())
        maxm = hc_maxm if is_hc else (draft_maxm if is_draft else 0)
        if maxm > 0:
            # dual copy: BF16 weight stays (fused kernels and > maxm rows), INT8 copy beside it
            mod.vp_q8, mod.vp_s8 = q8, s8
            if is_draft and live_path:
                if mod.weight.stride(1) != 1:
                    skipped.append(f"{name} (live switch: BF16 weight not row-major)")
                    del mod.vp_q8, mod.vp_s8
                    continue
                flag = _live_flag(live_path, w.device)
                mod.quant_method = CampaignW8LiveMethod(n, k, maxm, getattr(mod, "quant_method"), flag)
                n_live += 1
            else:
                mod.quant_method = CampaignW8SmallMMethod(n, k, maxm, getattr(mod, "quant_method"))
            if is_hc:
                _patch_hc_down(model.get_submodule(name.rpartition(".")[0]), maxm)
            extra += n * k + n * 4
        else:
            mod.weight = nn.Parameter(q8, requires_grad=False)
            mod.weight_scale = nn.Parameter(s8, requires_grad=False)
            mod.quant_method = CampaignW8Method(n, k)
            if is_hc:
                parent = model.get_submodule(name.rpartition(".")[0])
                for flag in ("_use_hc_down_silu", "_use_hc_down_silu_sm100"):
                    if getattr(parent, flag, False):
                        setattr(parent, flag, False)
            saved += n * k - n * 4
        if is_head:
            mod._campaign_w8_head = True
        n_hc += is_hc
        n_draft += is_draft
        done += 1
        log.debug("campaign_vp_w8: %s %s rel.err %.5f", name, (n, k), err)
        del w
    if own is not None:
        own.report(model)
    torch.cuda.empty_cache()
    if skipped:
        log.warning("campaign_vp_w8: %d matched modules not converted: %s", len(skipped), skipped[:12])
    if live_path:
        log.info("campaign_vp_w8: drafter live switch on: %d modules, <= %d rows, file %s, start %s, launches %s",
                 n_live, draft_maxm, live_path, "int8" if _LIVE["value"] else "bf16",
                 __import__("vllm.campaign_w8_gemv", fromlist=["DUAL_LAUNCH"]).DUAL_LAUNCH)
    from vllm import campaign_w8_gemv as _G  # vp-w8dense-v3 (KT2): report the mid-row launch table in use
    log.info("campaign_vp_w8: %d modules INT8 W8A16 (head %s, hc modules %d, drafter modules %d; small-M hc %d drafter %d), "
             "%.1f MB saved, %.1f MB INT8 copies added, output rel.err max %.5f mean %.5f, checksum q %d s %.6f; "
             "mid-row table %s", done, head,
             n_hc, n_draft, hc_maxm, draft_maxm, saved / 1e6, extra / 1e6, max(errs) if errs else 0.0,
             sum(errs) / len(errs) if errs else 0.0, csum_q, csum_s, _G.MID_TAG)
    return saved
