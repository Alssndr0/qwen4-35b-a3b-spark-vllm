# New file in github.com/Alssndr0/qwen4-35b-a3b-spark-vllm (Apache-2.0), loaded by vLLM as vllm/vp_weights.py; see PATCHES.md.
"""This recipe's own weights: the target's dense layers in 5 and 6 bits, its LM head as a 3-bit screen with exact scores for the best tokens, and
its routed experts in 4 bits. All were quantized with GPTQ (Frantar et al., 2022) on public text; run.sh downloads the files and checks their
sha256. VP_WEIGHTS=<dir> turns them on; campaign_vp_w8.convert_target calls this module after the checkpoint is loaded.

  dense.safetensors       int6 / FP6 E2M3 per tensor (attention input projections int5 / FP5 E2M2), one E4M3 scale per row and 32 input columns,
                          one BF16 scale per row (0.25 bits more), BF16 activations, Humming's kernels. A layer that is not in the file stays INT8.
  lm_head (same file)     int3 codes score the whole vocabulary; the VP_HEAD_K best tokens of every row are then scored again with the
                          checkpoint's BF16 weights and kept in fp32. The sampled tokens come from those exact scores.
  experts-NN.safetensors  int4, quantized from Qwen's FP8 checkpoint, scales as above (4.25 bits), Humming's indexed kernels. They replace the
                          checkpoint's NVFP4 experts for calls of up to VP_EXPERTS_MAXM rows (0 = all calls)."""
import functools
import glob
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import torch
import triton
import triton.language as tl
from torch import nn

from vllm.logger import init_logger
from vllm.vp_compact import COMPACT

log = init_logger("vllm.vp_weights")
_PF = None
if os.environ.get("VP_PF"):
    import vllm.campaign_pf as _PF
DIR = os.environ.get("VP_WEIGHTS", "")
TOPK = int(os.environ.get("VP_HEAD_K", "256"))
LOW_K = int(os.environ.get("VP_HEAD_LOW_K", "512"))
MAXM = int(os.environ.get("VP_EXPERTS_MAXM", "0") or 0)
G = 32  # input columns per group scale
DRAFT_BITS = int(os.environ.get("VP_DRAFT_BITS", "0") or 0)  # the drafter's dense layers in 4, 5 or 6 bits (0 = INT8), quantized here at load


def _layer(fmt, group, n, k, tensors, device, experts=None):
    from humming.layer import HummingLayer, HummingLayerMethod

    kw = {} if experts is None else {"num_experts": experts}
    with torch.device(device):  # built there: moving 286 MB of fresh host pages per tensor took 2 s
        lay = HummingLayer(shape_n=n, shape_k=k, torch_dtype=torch.bfloat16, **kw,
                           weight_config={"dtype": fmt, "group_size": group, "scale_dtype": "float8e4m3", "scale_2_type": "channel"})
    lay.load_from_tensors({key: t.to(device) for key, t in tensors.items()})
    lay.transform()
    if experts is None:
        # Humming's own launches, but every output summed by one thread block: its stream-k launches add partial sums in the order the blocks
        # finish, so the same input gave other bits from run to run, and at decode sizes they were not faster (GB10).
        own = HummingLayerMethod.get_default_tuning_configs(lay, gemm_type="dense")
        lay.forward = functools.partial(lay.forward, tuning_config=json.dumps([(lo, hi, dict(c, use_stream_k=False)) for lo, hi, c in own]))
    return lay


class _File:
    """A safetensors file read with parallel requests: 17 GB in seconds, where page faults on a mapped file take minutes."""

    TYPES = {"I32": torch.int32, "BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn, "U8": torch.uint8, "I8": torch.int8, "F32": torch.float32}
    pool, CHUNK = ThreadPoolExecutor(8), 8 << 20

    def __init__(self, path):
        self.fd = os.open(path, os.O_RDONLY)
        n = int.from_bytes(os.pread(self.fd, 8, 0), "little")
        self.head, self.base = json.loads(os.pread(self.fd, n, 8)), 8 + n
        self.meta = self.head.pop("__metadata__", {})

    def _fill(self, view, at):
        while view:
            n = os.preadv(self.fd, [view], at)
            if n <= 0:
                raise OSError("vp_weights: a weight file is shorter than its header says")
            view, at = view[n:], at + n

    def tensor(self, name):
        e = self.head[name]
        a, b = e["data_offsets"]
        t = torch.empty(b - a, dtype=torch.uint8)
        view = memoryview(t.numpy())
        list(self.pool.map(lambda i: self._fill(view[i:i + self.CHUNK], self.base + a + i), range(0, b - a, self.CHUNK)))
        return t.view(self.TYPES[e["dtype"]]).view(e["shape"])

    def layer(self, name):
        return {key: self.tensor(f"{name}.{key}") for key in ("weight", "weight_scale", "weight_scale_2")}

    def close(self):
        os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)  # the page cache is worth more to the engine than a second copy of these weights
        os.close(self.fd)


class DenseMethod:
    """Stand-in quant method; the Humming layer is held here, not on the module, so the module tree stays as it was."""

    def __init__(self, lay, n):
        self.lay, self.n = lay, n

    def process_weights_after_loading(self, layer):
        return

    def scores(self, x):
        return self.lay(x)

    def apply(self, layer, x, bias=None):
        x2 = x.reshape(-1, x.shape[-1])
        if x2.dtype != torch.bfloat16:
            x2 = x2.to(torch.bfloat16)
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        y = self.scores(x2) if x2.shape[0] else x2.new_empty((0, self.n))
        y = y.view(*x.shape[:-1], self.n)
        return y if bias is None else y + bias

    def embedding(self, layer, input_):
        raise RuntimeError("vp_weights: a quantized head cannot embed")


@triton.jit(do_not_specialize=["SX", "SY"])
def _rescore_kernel(X, W, IDX, Y, SX, SY, IN_PLACE: tl.constexpr, TOPK: tl.constexpr, K: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0)
    ids = tl.load(IDX + m * TOPK + tl.program_id(1) * BC + tl.arange(0, BC)).to(tl.int64)
    acc = tl.zeros((BC,), tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        w = tl.load(W + ids[:, None] * K + k[None, :]).to(tl.float32)
        x = tl.load(X + m.to(tl.int64) * SX + k).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
    at = ids if IN_PLACE else tl.program_id(1) * BC + tl.arange(0, BC)
    tl.store(Y + m.to(tl.int64) * SY + at, acc)


class HeadMethod(DenseMethod):
    """A 3-bit screen, then exact scores for the best tokens. fp32 out: at usual logits (16 to 32) BF16 has steps of 0.125.
    low = (screen, projection, K): for batches verified on the best tokens alone (vp_compact.py) the screen reads the hidden state in RANK
    directions instead of 2,048, half the bytes; it only names the K tokens, whose scores are exact all the same."""

    def __init__(self, lay, w, low=None):
        super().__init__(lay, w.shape[0])
        self.w, self.low = w, low

    def scores(self, x):
        from flashinfer import top_k

        compact, COMPACT.want = COMPACT.want, False
        if compact and self.low is not None:
            lay, project, k = self.low
            y = lay(torch.nn.functional.linear(x, project))
        else:
            y, k = self.lay(x), TOPK
        ids = top_k(y, k, sorted=False)[1].contiguous()
        out = torch.empty(ids.shape, dtype=torch.float32, device=x.device) if compact else y.float()
        _rescore_kernel[(x.shape[0], k // 8)](x, self.w, ids, out, x.stride(0), out.stride(0), IN_PLACE=not compact, TOPK=k, K=x.shape[1], BC=8, BK=256,
                                              num_warps=4)
        if not compact:
            return out
        COMPACT.ids, COMPACT.vals = ids, out
        return y  # the screen: the rejection sampler reads its shape only


# --- the drafter ------------------------------------------------------------------------------------------------------------------------------


def _fp(mb):
    s0 = 2.0 ** -mb

    def f(v):
        a = v.abs()
        step = torch.where(a < 2, s0, torch.where(a < 4, 2 * s0, 4 * s0))
        return torch.sign(v) * torch.clamp(torch.round(a / step) * step, max=8 - 4 * s0)
    return f


def _quantize(w, bits, chunk=4096):
    """w [N, K] -> (format, tensors for _layer, relative error). Integer or E2Mx codes, whichever fits the layer better; every group's scale is
    the one of a grid with the least squared error. No data is used: a draft that is a little worse costs speed, never output quality."""
    from humming import ops

    n, k = w.shape
    half, mb = 1 << bits - 1, bits - 3
    forms = {f"int{bits}": (lambda v: torch.clamp(torch.round(v), -half, half - 1), half - 0.5, (1.0, -1.0)), f"float{bits}e2m{mb}": (_fp(mb), 7.5, (1.0,))}

    def run(x, rnd, qmax, signs):
        x = x.float().view(-1, k // G, G)
        m = x.abs().amax(-1) / qmax
        r = (m.amax(1, keepdim=True).clamp_min(1e-12) / 240.0).to(torch.bfloat16)
        be = bs = None
        for f in (1.03, 1.0, 0.97, 0.94, 0.91, 0.88, 0.85, 0.82, 0.78, 0.74, 0.7, 0.65):
            t = (m * f / r.float()).clamp(2.0 ** -6, 448.0).to(torch.float8_e4m3fn).float()
            for sg in signs:
                q = (t * sg * r.float())[..., None]
                e = ((rnd(x / q) * q - x) ** 2).sum(-1)
                be, bs = (e, t * sg) if be is None else (torch.minimum(e, be), torch.where(e < be, t * sg, bs))
        c = rnd(x / (bs * r.float())[..., None]).view(-1, k)
        return c, bs.to(torch.float8_e4m3fn), r.view(-1), be.sum().item()

    sample = w[torch.linspace(0, n - 1, min(n, 1024), device=w.device).long()]
    fmt = min(forms, key=lambda f: run(sample, *forms[f])[3])
    parts = [run(w[i:i + chunk], *forms[fmt]) for i in range(0, n, chunk)]
    c = torch.cat([p[0] for p in parts])
    if fmt.startswith("int"):
        codes = (c + half).to(torch.int32)
    else:  # sign, 2 exponent bits, mantissa
        a = c.abs()
        e = (a >= 1).int() + (a >= 2).int() + (a >= 4).int()
        m = torch.where(e == 0, a, a / torch.pow(2.0, (e - 1).float()) - 1) * (1 << mb)
        codes = ((c < 0).int() << bits - 1) | (e << mb) | m.round().int()
    t = {"weight": ops.pack_weight(codes, bits), "weight_scale": torch.cat([p[1] for p in parts]), "weight_scale_2": torch.cat([p[2] for p in parts])}
    return fmt, t, (sum(p[3] for p in parts) / (w.float() ** 2).sum().item()) ** 0.5


class _Projection(nn.Module):
    """The keys and values of all drafter layers from one product, as qwen3_dflash's own fused weight."""

    def __init__(self, method):
        super().__init__()
        self.method = method

    def forward(self, x):
        return self.method.apply(None, x)


def convert_drafter(drafter):
    """Every dense layer of the drafter in VP_DRAFT_BITS bits: context projection, attention, MLP, the convolutions' and the candidate head's
    small projections. The draft head (campaign_vp_hot.py) and the candidate codebooks stay as they are."""
    from vllm.model_executor.layers.linear import LinearBase

    forms, errs, total = {}, [], 0

    def make(w):
        nonlocal total
        fmt, t, err = _quantize(w, DRAFT_BITS)
        lay = _layer(fmt, G, w.shape[0], w.shape[1], t, w.device)
        x = torch.randn(4, w.shape[1], device=w.device, dtype=torch.bfloat16)
        ref = torch.nn.functional.linear(x, w).float()
        out = ((lay(x).float() - ref).norm() / ref.norm()).item()
        if not out < {6: 0.08, 5: 0.12, 4: 0.2}[DRAFT_BITS]:
            raise RuntimeError(f"vp_weights: drafter layer {tuple(w.shape)}: output error {out:.3f}")
        forms[fmt] = forms.get(fmt, 0) + 1
        errs.append(out)
        total += sum(p.numel() * p.element_size() for p in lay.parameters())
        return DenseMethod(lay, w.shape[0])

    inner = drafter.model
    if getattr(inner, "_fused_kv_weight", None) is not None and inner._fused_kv_bias is None:
        inner._context_kv_proj = _Projection(make(inner._fused_kv_weight))
        inner._fused_kv_weight = None
    for name, mod in drafter.named_modules():
        w = getattr(mod, "weight", None)
        if not isinstance(mod, LinearBase) or not isinstance(w, torch.Tensor) or w.dim() != 2 or w.dtype != torch.bfloat16 or w.shape[1] % G or "lm_head" in name:
            continue
        mod.quant_method = make(w.data)
        mod.weight = nn.Parameter(torch.zeros(1, 1, dtype=torch.int8, device=w.device).expand(w.shape), requires_grad=False)
    log.info("vp_weights: drafter in %d bits: %d layers %s, %.0f MB, output error mean %.3f max %.3f", DRAFT_BITS, len(errs), forms, total / 1e6,
             sum(errs) / len(errs), max(errs))


class Dense:
    def __init__(self):
        self.file = _File(f"{DIR}/dense.safetensors")
        self.formats = json.loads(self.file.meta["formats"])
        self.done, self.bytes, self.worst, self.methods = 0, 0, 0.0, {}

    def convert(self, mod, name):
        """Replaces mod's BF16 weight; its attribute stays as a one-byte view of the same shape. False: name is not in the file."""
        fmt = self.formats.get(name)
        if fmt is None:
            return False
        w = mod.weight.data
        n, k = int(w.shape[0]), int(w.shape[1])
        lay = _layer(fmt, G, n, k, self.file.layer(name), w.device)
        # The kernel's result against the checkpoint's own weight: a wrong file, order or format cannot pass.
        x = torch.randn(4, k, device=w.device, dtype=torch.bfloat16)
        ref = torch.nn.functional.linear(x, w).float()
        err = ((lay(x).float() - ref).norm() / ref.norm()).item()
        if not err < {"6": 0.08, "5": 0.12, "4": 0.2, "3": 0.3}[re.search(r"\d", fmt)[0]]:
            raise RuntimeError(f"vp_weights: {name}: output error {err:.3f} against the checkpoint: {DIR} does not belong to these weights")
        if fmt == "int3":
            mod.quant_method = HeadMethod(lay, w, self.low_head(w))
        else:
            mod.quant_method = self.methods[name] = DenseMethod(lay, n)
            mod.weight = nn.Parameter(torch.zeros(1, 1, dtype=torch.int8, device=w.device).expand(n, k), requires_grad=False)
            self.worst = max(self.worst, err)
        self.done += 1
        self.bytes += sum(p.numel() * p.element_size() for p in lay.parameters())
        return True

    def low_head(self, w):
        """The low-rank screen: W's best map of its rank for hidden states of ordinary text, 3 bits, with probes (inputs inside those directions)
        that its scores are checked on against W's own, up to the same constant for every token."""
        name = "lm_head_low"
        if name + ".project" not in self.file.head:
            return None
        project = self.file.tensor(name + ".project").to(w.device)
        lay = _layer("int3", G, w.shape[0], project.shape[0], self.file.layer(name), w.device)
        x = self.file.tensor(name + ".probe").to(w.device)
        ref = torch.nn.functional.linear(x, w).float()
        ref -= ref.mean(1, keepdim=True)
        out = lay(torch.nn.functional.linear(x, project)).float()
        err = ((out - out.mean(1, keepdim=True) - ref).norm() / ref.norm()).item()
        if not err < 0.25:
            raise RuntimeError(f"vp_weights: low-rank head screen: output error {err:.3f} against the checkpoint")
        self.bytes += sum(p.numel() * p.element_size() for p in lay.parameters())
        log.info("vp_weights: head screen of rank %d for verification, the best %s tokens scored exactly, error %.3f", project.shape[0], LOW_K, err)
        return lay, project, LOW_K

    def report(self, model):
        self.file.close()
        log.info("vp_weights: %d dense layers and the head from %s, %.1f MB, largest output error %.4f", self.done, DIR, self.bytes / 1e6,
                 self.worst)
        if self.done != len(self.formats):
            raise RuntimeError(f"vp_weights: only {self.done} of the {len(self.formats)} layers in dense.safetensors were found in the model")


# --- routed experts ---------------------------------------------------------------------------------------------------------------------------


def _cfg(bs, bn, bk, stages, ctas, wn, wk):
    return {"block_shape": (bs, bn, bk), "warp_shape": (bs, wn, wk), "num_stages": stages, "num_ctas_per_sm": ctas, "use_stream_k": False}


# (format, group) -> rows <= key: launch of the gate/up projection, launch of the down projection; measured on whole calls at 8 and 48 rows.
# Above 64 rows: Humming's own choice.
LAUNCH = {("int4", 32): {16: (_cfg(8, 64, 128, 4, 1, 32, 32), _cfg(8, 64, 128, 3, 2, 32, 64)),
                         64: (_cfg(8, 128, 128, 3, 1, 32, 64), _cfg(8, 64, 128, 4, 2, 32, 32))},
          ("int3", 16): {16: (_cfg(8, 128, 128, 3, 2, 32, 64), _cfg(8, 128, 128, 4, 2, 64, 32)),
                         64: (_cfg(16, 128, 256, 3, 2, 64, 64), _cfg(16, 128, 128, 3, 2, 64, 32))},
          ("int3", 32): {16: (_cfg(8, 128, 128, 3, 2, 64, 32), _cfg(8, 128, 128, 4, 2, 64, 64)),
                         64: (_cfg(8, 128, 256, 3, 2, 64, 64), _cfg(8, 128, 128, 4, 2, 64, 64))}}
EXPERTS = {}
FUSE = os.environ.get("VP_EXPERTS_FUSE", "1") != "0"  # activation inside the gate/up product


def _run_experts(L, output, x, topk_weights, topk_ids, activation):
    from humming.layer import HummingLayerMethod as H
    from vllm.model_executor.layers.fused_moe.activation import apply_moe_activation
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum

    up, down, n_exp, hidden, inter, default, table = L
    m, topk = topk_ids.shape
    rows = m * topk
    lc = next((v for k, v in table.items() if m <= k), None)
    c1, c2 = lc or [next(c for lo, hi, c in d if lo < rows <= hi) for d in default]
    b1, b2 = c1["block_shape"][0], c2["block_shape"][0]

    def align(block):
        r = moe_align_block_size(topk_ids=topk_ids, block_size=block, num_experts=n_exp, expert_map=None, ignore_invalid_experts=True)
        return dict(zip(("sorted_ids", "expert_ids", "num_tokens_padded"), r[:3]))

    a1 = align(b1)
    a2 = a1 if b2 == b1 else align(b2)
    kw = {"valid_shape_m": rows, "compute_config": {"gemm_type": "indexed"}}
    gate_up = torch.empty((rows, 2 * inter), dtype=x.dtype, device=x.device)
    if FUSE:  # the kernel writes the activated rows, half as wide, into the front of the buffer
        assert activation == "silu" or getattr(activation, "value", "") in ("silu", "swiglu"), activation
        H.forward_layer(up, x, outputs=gate_up, top_k=topk, tuning_config=c1, valid_shape_m=rows, compute_config={"gemm_type": "indexed", "fuse_swiglu": True}, **a1)
        act = gate_up.view(-1)[:rows * inter].view(rows, inter)
    else:
        H.forward_layer(up, x, outputs=gate_up, top_k=topk, tuning_config=c1, **a1, **kw)
        act = torch.empty((rows, inter), dtype=x.dtype, device=x.device)
        apply_moe_activation(activation, act, gate_up)
    y = torch.empty((rows, hidden), dtype=x.dtype, device=x.device)
    H.forward_layer(down, act, outputs=y, top_k=1, tuning_config=c2, **a2, **kw)
    if m >= 512 and _PF is not None and not torch.cuda.is_current_stream_capturing():
        return _PF.vp_sum(output, y, topk_weights, topk_ids)
    moe_fused_mul_sum(inputs=y.view(m, topk, hidden), topk_weights=topk_weights, topk_ids=topk_ids, expert_map=None, outputs=output)


def install_experts(model):
    """Loads the expert files and routes the engine's expert calls to them."""
    files = sorted(glob.glob(f"{DIR}/experts-*.safetensors"))
    if not files:
        return
    from humming.layer import HummingLayerMethod as H
    from vllm.model_executor.layers.fused_moe.experts import marlin_moe as mm

    mods = {}
    for name, mod in model.named_modules():
        k = re.search(r"layers\.(\d+)\.mlp\.experts(\.\w+)*$", name)
        if k and getattr(mod, "w13_weight", None) is not None and "mtp" not in name:
            mods[int(k.group(1))] = mod
    total = 0
    for path in files:
        f = _File(path)
        for i, (fmt, group) in json.loads(f.meta["formats"]).items():
            mod = mods.pop(int(i))
            t1, t2 = f.layer(f"{i}.up"), f.layer(f"{i}.down")
            n_exp, two_inter, cols = t1["weight_scale"].shape
            hidden, dev = cols * group, mod.w13_weight.device
            if FUSE:  # gate and value rows in alternating chunks of 8, as humming's fuse_swiglu reads them
                half = two_inter // 2
                p = torch.stack([torch.arange(half).view(-1, 8), torch.arange(half, two_inter).view(-1, 8)], 1).view(-1)
                t1 = {key: t[:, p] for key, t in t1.items()}
            up = _layer(fmt, group, two_inter, hidden, t1, dev, n_exp)
            down = _layer(fmt, group, hidden, two_inter // 2, t2, dev, n_exp)
            if not MAXM:  # the NVFP4 weights are never read again: a one-element view keeps their shape and a unique address
                for a in ("w13_weight", "w2_weight"):
                    t = getattr(mod, a)
                    t.data = torch.zeros(1, dtype=t.dtype, device=t.device).expand(t.shape)
            default = [[(lo, hi, dict(c, use_stream_k=False)) for lo, hi, c in H.get_default_tuning_configs(q, gemm_type="indexed")] for q in (up, down)]
            EXPERTS[mod.w13_weight.data_ptr()] = (up, down, n_exp, hidden, two_inter // 2, default, LAUNCH[(fmt, group)])
            total += sum(p.numel() * p.element_size() for q in (up, down) for p in q.parameters())
        f.close()
    if mods:
        raise RuntimeError(f"vp_weights: no expert weights for layers {sorted(mods)} in {DIR}")
    orig = mm.MarlinExperts.apply

    def apply(self, *a, **kw):
        q = dict(kw)
        q.update(zip(("output", "hidden_states", "w1", "w2", "topk_weights", "topk_ids", "activation"), a))
        L = EXPERTS.get(q["w1"].data_ptr())
        x = q["hidden_states"]
        if L is None or (MAXM and x.shape[0] > MAXM):
            return orig(self, *a, **kw)
        _run_experts(L, q["output"], x, q["topk_weights"], q["topk_ids"], q["activation"])

    mm.MarlinExperts.apply = apply
    log.info("vp_weights: experts of %d layers, %.2f GB, for calls of up to %s rows", len(EXPERTS), total / 1e9, MAXM or "any number of")
