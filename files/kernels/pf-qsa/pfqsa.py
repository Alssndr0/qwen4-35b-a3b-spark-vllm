"""pf-qsa: grouped-query QSA NVFP4 prefill attention (G adjacent rows per CTA share each decoded K/V tile).

Python side of kernels/pf-qsa: builds src/*.cu with nvcc inside the serve image (cake's JIT flags), loads the library
with ctypes, and exposes

  qsa_nvfp4_paged_attention(q, k, v, block_ids, table, token_to_req, positions, compress_ratio, is_prefill, out, gate)

with the signature of vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py, so a hook can swap it in (install()). Calls with
is_prefill False or below PF_QSA_MIN_ROWS rows (decode and small batches) go to the stock function. Slots whose rows
belong to different requests are handled inside the kernel as separate segments (correct, cost = sum of both rows).

Exactness class (pre-registered): K/V decode, score scaling, masking, exp2, P -> BF16 and the epilogue are cake's code
unchanged; only the token order (sorted union instead of the indexer's order) and so the running-max grouping and
the FP32 summation order differ. Gate: error vs an FP64 dense reference <= 1.05x cake's; bitwise run to run.
"""
import ctypes
import hashlib
import math
import os
import subprocess
import threading

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
BUILD = os.environ.get("PF_QSA_BUILD", os.path.join(HERE, "build"))
NVCC = os.environ.get("PF_QSA_NVCC", "/usr/local/cuda/bin/nvcc")
# cake's JIT flags (flashinfer 0.7.6 cached_ops build.ninja for cake_qsa_nvfp4_ecb46..._sm_120a), minus its defines.
NVCC_FLAGS = ["-std=c++17", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr", "--compiler-options=-fPIC",
              "-static-global-template-stub=false", "-gencode=arch=compute_121a,code=sm_121a", "--use_fast_math",
              "-diag-suppress", "177", "-Xptxas=-v"]
UNITS = ("pfqsa_g2_unit.cu", "cake_ctrl_unit.cu", "union.cu")
DEPS = ("pfqsa_g2_kernel.cu", "cake_ecb46_kernel.orig.cu", "launch_common.h")
UNITS_G4 = ("pfqsa_g4_unit.cu",)
DEPS_G4 = ("pfqsa_g4_kernel.cu", "launch_common.h")
MIN_ROWS = int(os.environ.get("PF_QSA_MIN_ROWS", "1024"))
GROUP = int(os.environ.get("PF_QSA_G", "2"))  # rows per CTA: 2 (D1) or 4 (D2)
PAGE_TOKENS = 4  # compress ratio the kernels are built for
_LOG2E = math.log2(math.e)
_SQRT_HEAD_DIM = math.sqrt(256)

_lock = threading.Lock()
_lib = None
_lib_g4 = None


def _source_hash(units=UNITS, deps=DEPS):
    h = hashlib.sha256()
    for name in units + deps:
        with open(os.path.join(SRC, name), "rb") as fh:
            h.update(name.encode() + b"\0" + fh.read())
    h.update(" ".join(NVCC_FLAGS).encode())
    return h.hexdigest()[:16]


def build(verbose=True, units=UNITS, deps=DEPS, name="libpfqsa.so"):
    """Compile the units into build/<hash>/<name> (once per source hash); returns the path."""
    tag = _source_hash(units, deps)
    out_dir = os.path.join(BUILD, tag)
    so = os.path.join(out_dir, name)
    if os.path.exists(so):
        return so
    os.makedirs(out_dir, exist_ok=True)
    objs, logs = [], []
    for unit in units:
        obj = os.path.join(out_dir, unit.replace(".cu", ".o"))
        cmd = [NVCC] + NVCC_FLAGS + ["-I", SRC, "-c", os.path.join(SRC, unit), "-o", obj]
        r = subprocess.run(cmd, capture_output=True, text=True)
        logs.append(f"$ {' '.join(cmd)}\n{r.stdout}{r.stderr}")
        if r.returncode != 0:
            raise RuntimeError(f"nvcc failed for {unit}:\n{r.stderr[-4000:]}")
        objs.append(obj)
    tmp = so + ".tmp"
    cmd = [NVCC, "-shared", "-o", tmp] + objs + ["-lcudart"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    logs.append(f"$ {' '.join(cmd)}\n{r.stdout}{r.stderr}")
    if r.returncode != 0:
        raise RuntimeError(f"link failed:\n{r.stderr[-4000:]}")
    os.replace(tmp, so)
    with open(os.path.join(out_dir, "build.log"), "w") as fh:
        fh.write("\n".join(logs))
    if verbose:
        for line in "\n".join(logs).splitlines():
            if "registers" in line or "spill" in line or "Compiling entry" in line:
                print("  " + line.strip())
    return so


def lib():
    global _lib
    with _lock:
        if _lib is None:
            so = os.environ.get("PF_QSA_SO") or build()
            L = ctypes.CDLL(so)
            vp, ll, i, f = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int, ctypes.c_float
            L.pfqsa_union_launch.argtypes = [i, vp, ll, i, vp, i, vp, i, i, i, vp, vp, vp, ll, vp]
            L.pfqsa_union_launch.restype = i
            L.pfqsa_g2_launch.argtypes = [vp] * 12 + [ll] * 12 + [f, f] + [i] * 9 + [vp]
            L.pfqsa_g2_launch.restype = i
            L.pfqsa_cake_ctrl_launch.argtypes = [vp] * 10 + [ll] * 12 + [f, f] + [i] * 9 + [vp]
            L.pfqsa_cake_ctrl_launch.restype = i
            _lib = L
    return _lib


def lib_g4():
    global _lib_g4
    with _lock:
        if _lib_g4 is None:
            so = os.environ.get("PF_QSA_SO_G4") or build(units=UNITS_G4, deps=DEPS_G4, name="libpfqsa_g4.so")
            L = ctypes.CDLL(so)
            vp, ll, i, f = ctypes.c_void_p, ctypes.c_longlong, ctypes.c_int, ctypes.c_float
            L.pfqsa_g4_launch.argtypes = [vp] * 13 + [ll] * 12 + [f, f] + [i] * 9 + [vp]
            L.pfqsa_g4_launch.restype = i
            _lib_g4 = L
    return _lib_g4


def _stream():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def _check(code, what):
    if code != 0:
        raise RuntimeError(f"{what} failed: CUDA error {code}")


def union_stride(G, topk_blocks):
    return (G * (topk_blocks + 1) + 15) // 16 * 16


def bitmap_words(table_width, page_size):
    """Bitmap words per row: every compressed block a request can address (block table capacity), plus the tail."""
    blocks = table_width * page_size // PAGE_TOKENS + 1
    return (blocks + 31) // 32


def build_union(block_ids, positions, token_to_req, table_width, page_size, num_requests, G=2):
    """(ublk int32 [slots, ustride], umem uint16 [slots, ustride], ucount int32 [slots]) for slots of G rows."""
    rows, topk_blocks = block_ids.shape
    assert block_ids.dtype == torch.int32 and block_ids.stride(1) == 1
    assert positions.dtype in (torch.int64, torch.int32) and positions.is_contiguous()
    assert token_to_req.dtype == torch.int32 and token_to_req.is_contiguous()
    slots = (rows + G - 1) // G
    ustride = union_stride(G, topk_blocks)
    dev = block_ids.device
    ublk = torch.empty((slots, ustride), dtype=torch.int32, device=dev)
    umem = torch.empty((slots, ustride), dtype=torch.int16, device=dev)
    ucount = torch.empty((slots,), dtype=torch.int32, device=dev)
    words = bitmap_words(table_width, page_size)
    _check(lib().pfqsa_union_launch(G, block_ids.data_ptr(), block_ids.stride(0), topk_blocks, positions.data_ptr(),
                                    int(positions.dtype == torch.int64), token_to_req.data_ptr(), rows,
                                    num_requests, words, ublk.data_ptr(), umem.data_ptr(), ucount.data_ptr(), ustride,
                                    _stream()), "pfqsa_union_launch")
    return ublk, umem, ucount


def _cache_views(k, v, data_dim=128):
    """cake's views of the NVFP4 cache: data [blocks, page, kv_heads, 128] and E4M3 scales [.., 16] (uint8)."""
    k_data, v_data = k[..., :data_dim], v[..., :data_dim]
    k_sf, v_sf = k[..., data_dim:], v[..., data_dim:]
    if k_sf.dtype != torch.uint8:
        k_sf, v_sf = k_sf.view(torch.uint8), v_sf.view(torch.uint8)
    assert k_data.dtype == torch.uint8 and k_data.stride() == v_data.stride() and k_sf.stride() == v_sf.stride()
    return k_data, v_data, k_sf, v_sf


def attention_g2(q, k, v, ublk, umem, ucount, table, token_to_req, out, gate, k_scale=1.0, v_scale=1.0):
    """The G=2 grouped kernel on a prepared union (build_union(..., G=2)). gate: contiguous bf16, shape of q."""
    rows, qo_heads, head_dim = q.shape
    assert head_dim == 256 and q.dtype == torch.bfloat16 and q.stride(2) == 1
    k_data, v_data, k_sf, v_sf = _cache_views(k, v)
    num_blocks, page_size, kv_heads, _ = k_data.shape
    gate = gate.reshape_as(q).contiguous()
    assert out.shape == q.shape and out.dtype == torch.bfloat16 and out.stride(2) == 1
    ds, ss = k_data.stride(), k_sf.stride()
    _check(lib().pfqsa_g2_launch(
        q.data_ptr(), k_data.data_ptr(), v_data.data_ptr(), k_sf.data_ptr(), v_sf.data_ptr(), ublk.data_ptr(),
        umem.data_ptr(), ucount.data_ptr(), table.data_ptr(), token_to_req.data_ptr(), gate.data_ptr(), out.data_ptr(),
        q.stride(0), q.stride(1), ds[0], ds[1], ds[2], ss[0], ss[1], ss[2], ublk.stride(0), table.stride(0),
        out.stride(0), out.stride(1), float(k_scale) * _LOG2E / _SQRT_HEAD_DIM, float(v_scale), rows,
        table.shape[0], num_blocks, page_size, table.shape[1], 4 * ublk.shape[1], qo_heads // kv_heads, qo_heads,
        kv_heads, _stream()), "pfqsa_g2_launch")
    return out


def attention_g4(q, k, v, ublk, umem, ucount, table, token_to_req, out, gate, k_scale=1.0, v_scale=1.0,
                 scratch=None):
    """The G=4 grouped kernel on a prepared union (build_union(..., G=4)). scratch: 8 KB per CTA (allocated if None)."""
    rows, qo_heads, head_dim = q.shape
    assert head_dim == 256 and q.dtype == torch.bfloat16 and q.stride(2) == 1
    k_data, v_data, k_sf, v_sf = _cache_views(k, v)
    num_blocks, page_size, kv_heads, _ = k_data.shape
    gate = gate.reshape_as(q).contiguous()
    assert out.shape == q.shape and out.dtype == torch.bfloat16 and out.stride(2) == 1
    slots = (rows + 3) // 4
    if scratch is None:
        scratch = torch.empty((slots * kv_heads * 8192,), dtype=torch.uint8, device=q.device)
    assert scratch.numel() >= slots * kv_heads * 8192
    ds, ss = k_data.stride(), k_sf.stride()
    _check(lib_g4().pfqsa_g4_launch(
        q.data_ptr(), k_data.data_ptr(), v_data.data_ptr(), k_sf.data_ptr(), v_sf.data_ptr(), ublk.data_ptr(),
        umem.data_ptr(), ucount.data_ptr(), scratch.data_ptr(), table.data_ptr(), token_to_req.data_ptr(),
        gate.data_ptr(), out.data_ptr(), q.stride(0), q.stride(1), ds[0], ds[1], ds[2], ss[0], ss[1], ss[2],
        ublk.stride(0), table.stride(0), out.stride(0), out.stride(1), float(k_scale) * _LOG2E / _SQRT_HEAD_DIM,
        float(v_scale), rows, table.shape[0], num_blocks, page_size, table.shape[1], 4 * ublk.shape[1],
        qo_heads // kv_heads, qo_heads, kv_heads, _stream()), "pfqsa_g4_launch")
    return out


def cake_ctrl(q, k, v, logical_indices, table, token_to_req, out, gate, k_scale=1.0, v_scale=1.0):
    """cake's unmodified kernel source built by us (control), on cake's expanded indices [rows, width + 1]."""
    rows, qo_heads, _ = q.shape
    k_data, v_data, k_sf, v_sf = _cache_views(k, v)
    num_blocks, page_size, kv_heads, _ = k_data.shape
    gate = gate.reshape_as(q).contiguous()
    ds, ss = k_data.stride(), k_sf.stride()
    _check(lib().pfqsa_cake_ctrl_launch(
        q.data_ptr(), k_data.data_ptr(), v_data.data_ptr(), k_sf.data_ptr(), v_sf.data_ptr(),
        logical_indices.data_ptr(), table.data_ptr(), token_to_req.data_ptr(), gate.data_ptr(), out.data_ptr(),
        q.stride(0), q.stride(1), ds[0], ds[1], ds[2], ss[0], ss[1], ss[2], logical_indices.stride(0),
        table.stride(0), out.stride(0), out.stride(1), float(k_scale) * _LOG2E / _SQRT_HEAD_DIM, float(v_scale),
        rows, table.shape[0], num_blocks, page_size, table.shape[1], logical_indices.shape[1] - 1,
        qo_heads // kv_heads, qo_heads, kv_heads, _stream()), "pfqsa_cake_ctrl_launch")
    return out


def _stock():
    from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import qsa_nvfp4_paged_attention as stock
    return stock


def qsa_nvfp4_paged_attention(q, k, v, block_ids, table, token_to_req, positions, compress_ratio, is_prefill, out,
                              gate) -> None:
    """Drop-in for ops/qsa_nvfp4.py qsa_nvfp4_paged_attention (same arguments, writes `out`)."""
    rows = q.shape[0]
    qo_heads = q.shape[1]
    kv_heads = k.shape[2]
    if (not is_prefill or rows < MIN_ROWS or compress_ratio != PAGE_TOKENS or q.shape[2] != 256 or qo_heads // kv_heads != 8
            or block_ids.dtype != torch.int32 or block_ids.stride(1) != 1):
        return _stock()(q, k, v, block_ids, table, token_to_req, positions, compress_ratio, is_prefill, out, gate)
    if not positions.is_contiguous():
        positions = positions.contiguous()
    ublk, umem, ucount = build_union(block_ids, positions, token_to_req, table.shape[1], k.shape[1], table.shape[0],
                                     G=GROUP)
    (attention_g4 if GROUP == 4 else attention_g2)(q, k, v, ublk, umem, ucount, table, token_to_req, out, gate)


def install():
    """Swap this entry point into the serve's QSA layer (vllm/models/qwen4_exp/nvidia/qsa.py imports the op by name).
    Builds/loads the library first so the first prefill does not pay for it."""
    lib()
    if GROUP == 4:
        lib_g4()
    import vllm.models.qwen4_exp.nvidia.qsa as qsa_mod
    qsa_mod.qsa_nvfp4_paged_attention = qsa_nvfp4_paged_attention
    return qsa_mod
