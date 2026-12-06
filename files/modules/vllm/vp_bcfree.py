# New file in github.com/Alssndr0/qwen4-35b-a3b-spark-vllm (Apache-2.0), loaded by vLLM as vllm/vp_bcfree.py; see PATCHES.md.
"""(bcf-v3 = vp-bcfree-v2 + set_paused(): mbx_sidecar pauses the sync-free path on steps that carry a prefill
slice, which then sync as without BCF; DECISIONS E9.)
VP-BCF: a sync-free torch.bincount for the closed depth controller (mbx_depth.observe).

On CUDA, torch.bincount reads max(x) back to the host to size its output (aten::aminmax + a blocking copy), so every
decode step the host waits for the GPU to drain, then launches the next step's graph while the GPU idles. When the
caller passes minlength and every value lies in [0, minlength), the output is exactly a fixed-size scatter_add_ of
ones (or of the weights), which needs no host read. Values outside that range are counted (never silently dropped
from the report) and routed to a spare bin, so the returned bins match torch.bincount whenever the count stays 0.

VP_BCFREE=1       sync-free path for CUDA calls with minlength > 0 outside graph capture; others fall through.
VP_BCFREE=verify  same, but the first VP_BCFREE_VERIFY_N (default 64) calls also run torch.bincount and compare
                  values, dtype and shape (these calls sync, as today), then the sync-free path alone.
VP_BCFREE_LIVE=<json file> (vp-bcfree-v2): a daemon thread re-reads {"bcfree": 0|1} every 0.25 s; with 0 every call
                  falls through to torch.bincount (today's sync), with 1 the sync-free path; flips are logged and
                  counted ("VP-BCF: live switch -> on|off"). Both arms give the same bins, hence the same decisions.
Every 4096 calls (one host read) and at exit it logs "VP-BCF: calls N, fallthrough F, out-of-range R, verify V/M".
"""
import atexit
import os

import torch

_orig_fn = torch.bincount
_orig_method = torch.Tensor.bincount
_MODE = os.environ.get("VP_BCFREE", "0")
_VN = int(os.environ.get("VP_BCFREE_VERIFY_N", "64"))
_st = {"calls": 0, "fall": 0, "ver": 0, "mism": 0, "sig": None, "off": 0, "flips": 0, "paused": 0}
_paused = [False]
_LIVE_PATH = os.environ.get("VP_BCFREE_LIVE", "")
_on = [True]
_bad = {}


def _log(msg):
    print(f"VP-BCF: {msg}", flush=True)


def _report(final=False):
    r = sum(int(t.item()) for t in _bad.values()) if _bad else 0
    _log(f"calls {_st['calls']}, paused calls {_st['paused']}, live-off calls {_st['off']}, flips {_st['flips']}, fallthrough {_st['fall']}, out-of-range {r}, verify {_st['ver'] - _st['mism']}/"
         f"{_st['ver']} equal, first signature {_st['sig']}{' (exit)' if final else ''}")


def set_paused(v):
    """bcf-v3: True while the current step carries a layer-sliced prefill (set by mbx_sidecar each step)."""
    _paused[0] = bool(v)


def _free(x, weights=None, minlength=0):
    if not _on[0]:
        _st["off"] += 1
        return _orig_fn(x, weights=weights, minlength=minlength)
    if _paused[0]:
        _st["paused"] += 1
        return _orig_fn(x, weights=weights, minlength=minlength)
    if (_MODE == "0" or not x.is_cuda or minlength is None or int(minlength) <= 0
            or torch.cuda.is_current_stream_capturing() or x.dim() != 1):
        _st["fall"] += 1
        return _orig_fn(x, weights=weights, minlength=minlength)
    n = int(minlength)
    _st["calls"] += 1
    if _st["sig"] is None:
        _st["sig"] = (str(x.dtype), tuple(x.shape), n, None if weights is None else str(weights.dtype))
        _log(f"active ({_MODE}), first call x {x.dtype} {tuple(x.shape)} minlength {n} weights "
             f"{None if weights is None else weights.dtype}")
    idx = x.long()
    bad = (idx < 0) | (idx >= n)
    idx = torch.where(bad, n, idx)
    if weights is None:
        out = torch.zeros(n + 1, dtype=torch.int64, device=x.device)
        out.scatter_add_(0, idx, torch.ones_like(idx))
    else:
        dt = torch.float32 if weights.dtype == torch.float32 else torch.float64
        out = torch.zeros(n + 1, dtype=dt, device=x.device)
        out.scatter_add_(0, idx, weights.to(dt))
    acc = _bad.get(x.device)
    if acc is None:
        acc = _bad[x.device] = torch.zeros((), dtype=torch.int64, device=x.device)
    acc.add_(bad.sum())
    res = out[:n]
    if _MODE == "verify" and _st["ver"] < _VN:
        ref = _orig_fn(x, weights=weights, minlength=minlength)
        _st["ver"] += 1
        same = ref.dtype == res.dtype and ref.shape == res.shape and bool(torch.equal(ref, res))
        if not same:
            _st["mism"] += 1
            if _st["mism"] <= 5:
                _log(f"MISMATCH call {_st['calls']}: ref {ref.dtype} {tuple(ref.shape)} vs {res.dtype} "
                     f"{tuple(res.shape)}; x min/max {int(x.min())}/{int(x.max())}")
        if _st["ver"] == _VN:
            _report()
    if _st["calls"] % 4096 == 0:
        _report()
    return res


def _free_method(self, weights=None, minlength=0):
    return _free(self, weights=weights, minlength=minlength)


def _poller():
    import json
    import threading
    import time

    def loop():
        last = None
        while True:
            try:
                with open(_LIVE_PATH) as f:
                    v = bool(int(json.load(f).get("bcfree", 1)))
            except Exception:  # missing or partial file: keep the current arm
                v = _on[0]
            if v != _on[0] or last is None:
                if last is not None:
                    _st["flips"] += 1
                _on[0] = v
                _log(f"live switch -> {'on' if v else 'off'}")
                last = v
            time.sleep(0.25)

    threading.Thread(target=loop, name="vp-bcf-live", daemon=True).start()


def install():
    if _MODE == "0" or getattr(torch, "_vp_bcfree", False):
        return
    torch.bincount = _free
    torch.Tensor.bincount = _free_method
    torch._vp_bcfree = True
    atexit.register(_report, True)
    if _LIVE_PATH:
        _poller()
    _log(f"installed (mode {_MODE}, verify n {_VN if _MODE == 'verify' else 0}, live {_LIVE_PATH or 'no'})")
