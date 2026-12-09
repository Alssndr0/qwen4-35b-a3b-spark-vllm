"""pf-silu2 (pf-silu + SKE for the serve: pf-ms4 template, op namespace pf_marlin2): build the torch extension (runs INSIDE the serve image; no GPU needed; started by build.sh).

env: PF_BUILD_DIR (output dir, required), PF_SILU_VARIANT (0 or 1), TORCH_CUDA_ARCH_LIST (set by build.sh:
"12.0" = native sm_120 cubin like vLLM's _C act kernels; "8.0+PTX" = compute_80 PTX that the driver JIT-compiles on
GB10, the route vLLM's stock Marlin MoE kernels take, CMakeLists.txt:1498 at a24668bd), MAX_JOBS.

Flags follow vLLM's CUDA build for the parts that change arithmetic: no --use_fast_math (so -ftz=false,
-prec-div=true, -prec-sqrt=true, -fmad=true are nvcc defaults, as for _C and _moe_C), and the four
-U__CUDA_NO_HALF*/BFLOAT16* undefines (vLLM drops torch's NO_HALF defines for CUDA >= 12). -Xptxas=-v prints registers
and spills per kernel into the build log.
"""
import os
import subprocess
import sys
import time

from torch.utils import cpp_extension

HERE = "/k"
out = os.environ["PF_BUILD_DIR"]
variant = os.environ.get("PF_SILU_VARIANT", "1")
assert variant in ("0", "1"), variant
os.makedirs(out, exist_ok=True)

cuda_flags = [
    "-O3",
    "-std=c++20",  # torch 2.14 headers require C++20
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    f"-DPF_SILU_VARIANT={variant}",
    "-Xptxas=-v",
    "-lineinfo",
]
for f in cuda_flags:
    assert "fast_math" not in f and "ftz=true" not in f and "prec-div=false" not in f

t0 = time.time()
so = cpp_extension.load(
    name="pf_marlin2",
    sources=[f"{HERE}/csrc/pf_marlin/pf_marlin_ops.cu"],
    extra_include_paths=[f"{HERE}/csrc"],
    extra_cflags=["-O3", "-std=c++20"],
    extra_cuda_cflags=cuda_flags,
    build_directory=out,
    is_python_module=False,
    verbose=True,
)
print(f"built {so} in {time.time() - t0:.0f} s (arch {os.environ.get('TORCH_CUDA_ARCH_LIST')}, variant {variant})")

# The library is loaded by load(); check that the ops registered (no GPU call).
import torch  # noqa: E402

for op in ("moe_wna16_marlin_gemm_silu", "ske_info", "variant_info", "silu_mul_test", "fused_config"):
    getattr(torch.ops.pf_marlin2, op)
print("ops registered: torch.ops.pf_marlin2")

# Registers / stack / local memory of every kernel in the cubin (no GPU, no nvdisasm needed). For a PTX-only build
# (8.0+PTX) there is no sm_12x cubin: the driver decides registers at load; fused_config() reports them at run time.
lib = os.path.join(out, "pf_marlin2.so")
try:
    r = subprocess.run(["cuobjdump", "-res-usage", lib], capture_output=True, text=True, timeout=120)
    keep = [ln for ln in r.stdout.splitlines() if "Function" in ln or "REG" in ln]
    with open(os.path.join(out, "res-usage.txt"), "w") as fh:
        fh.write(r.stdout)
    print("\n".join(keep[-40:]))
except Exception as e:  # cuobjdump missing or failed: the -Xptxas=-v lines above say the same
    print(f"cuobjdump -res-usage skipped: {e}", file=sys.stderr)
