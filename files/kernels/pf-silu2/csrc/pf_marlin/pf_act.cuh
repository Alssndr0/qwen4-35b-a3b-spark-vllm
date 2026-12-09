// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project (silu_and_mul semantics reproduced from
// csrc/activation_kernels.cu); pf-silu additions 2026-12-08.
// pf-silu: bit-exact replica of vLLM's silu_and_mul element math, for use inside the
// fused Marlin MoE gate/up epilogue and the part-2 tail kernel.
//
// Reference (vllm-project/vllm a24668bd, Apache-2.0):
//   csrc/activation_kernels.cu:58-103   packed_compute<packed_t, PACKED_ACT_FN, act_first, HAS_CLAMP>
//   csrc/activation_kernels.cu:170-178  packed_silu_kernel
//   csrc/activation_kernels.cu:299-304  silu_and_mul -> act_first=true, HAS_CLAMP=false,
//                                       alpha=1.0f, beta=0.0f passed as RUNTIME kernel arguments
//   csrc/cuda_vec_utils.cuh:328-342     cast_to_float2 = __bfloat1622float2,
//                                       cast_to_packed = __float22bfloat162_rn
// Serve instance (prof/b0p-prefill.csv): act_and_mul_kernel<c10::BFloat16, __nv_bfloat162, silu_kernel,
//   packed_silu_kernel, true, true, false, true>, sm_120 cubin of _C_stable_libtorch.abi3.so (nvcc 13.2.78,
//   no fast-math: IEEE expf (FFMA.SAT/FFMA.RM/MUFU.EX2), IEEE div (MUFU.RCP + FCHK + slow path), no FTZ).
//
// Per element (gate g, up u, both bf16):
//   s   = bf16_rn( g / (1 + expf(-g * alpha)) )      <- silu result is rounded to bf16 first
//   out = bf16_rn( float(s) * (float(u) + beta) )     <- beta added at runtime: -0.0 + 0.0 = +0.0
//
// Two device implementations:
//   PF_SILU_VARIANT 0: the upstream source expression verbatim. Matches when this TU is compiled like _C
//     (no --use_fast_math, -fmad=true, -ftz=false, -prec-div=true) AND nvcc makes the same contraction
//     choice where it is inlined: in the stock SASS expf's final scale multiply and the "+ 1.0f" became
//     one FFMA. Inside the Marlin epilogue that choice is the compiler's, so the standalone test does not
//     carry over with certainty.
//   PF_SILU_VARIANT 1 (default): the stock sm_120 SASS sequence written with explicit intrinsics (decoded
//     from cuobjdump of the serve's act_and_mul instance). Intrinsics with a rounding mode are never
//     contracted, so the exhaustive standalone test carries over to the inlined copy.
// bench_pf_silu.py tests both against torch.ops._C.silu_and_mul on all 65,536 bf16 gate values.
#pragma once

#include <cuda_bf16.h>
#include <cstdint>

#ifndef PF_SILU_VARIANT
  #define PF_SILU_VARIANT 1
#endif

namespace pf_act {

// ---- variant 0: upstream source, verbatim semantics ----------------------------------------------
__device__ __forceinline__ __nv_bfloat162 silu_mul_v0(const __nv_bfloat162 gate,
                                                      const __nv_bfloat162 up,
                                                      const float alpha,
                                                      const float beta) {
  // packed_compute<..., act_first=true, HAS_CLAMP=false>
  float2 u = __bfloat1622float2(up);
  // packed_silu_kernel(gate, alpha)
  float2 fval = __bfloat1622float2(gate);
  fval.x = fval.x / (1.0f + expf(-fval.x * alpha));
  fval.y = fval.y / (1.0f + expf(-fval.y * alpha));
  float2 activated = __bfloat1622float2(__float22bfloat162_rn(fval));
  activated.x *= u.x + beta;
  activated.y *= u.y + beta;
  return __float22bfloat162_rn(activated);
}

// ---- variant 1: the stock SASS sequence, explicit ------------------------------------------------
// Stock sm_120 SASS per element (x = gate as float, constants from the instruction stream):
//   FMUL      y  = x * -alpha
//   FFMA.SAT  t  = y * 0x3bbb989d + 0.5             (0x3bbb989d = log2(e)/252)
//   FFMA.RM   j  = t * 252.0 + 12582913.0           (0x437c0000, 0x4b400001)
//   FADD      f  = j + -12583039.0                  (0xcb40007f)
//   SHF.L     sc = bits(j) << 23
//   FFMA      r  = y * 1.44269502 (0x3fb8aa3b) - f
//   FFMA      r  = y * 1.92596303e-08 (0x32a57060) + r
//   MUFU.EX2  e  = 2^r
//   FFMA      d  = sc * e + 1.0                     (expf's final multiply contracted with the + 1)
//   x / d     IEEE division (MUFU.RCP + FCHK + Newton, slow-path call)
__device__ __forceinline__ float pf_ex2_approx(float r) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(r));
  return e;
}

__device__ __forceinline__ float silu_v1_scalar(const float x, const float alpha) {
  const float y = __fmul_rn(x, -alpha);
  const float t = __saturatef(__fmaf_rn(y, __int_as_float(0x3bbb989d), 0.5f));
  const float j = __fmaf_rd(t, __int_as_float(0x437c0000), __int_as_float(0x4b400001));
  const float f = __fadd_rn(j, __int_as_float(0xcb40007f));
  const float sc = __int_as_float(__float_as_int(j) << 23);
  float r = __fmaf_rn(y, __int_as_float(0x3fb8aa3b), -f);
  r = __fmaf_rn(y, __int_as_float(0x32a57060), r);
  const float e = pf_ex2_approx(r);
  const float d = __fmaf_rn(sc, e, 1.0f);
  return __fdiv_rn(x, d);
}

__device__ __forceinline__ __nv_bfloat162 silu_mul_v1(const __nv_bfloat162 gate,
                                                      const __nv_bfloat162 up,
                                                      const float alpha,
                                                      const float beta) {
  const float2 u = __bfloat1622float2(up);
  float2 fval = __bfloat1622float2(gate);
  fval.x = silu_v1_scalar(fval.x, alpha);
  fval.y = silu_v1_scalar(fval.y, alpha);
  float2 activated = __bfloat1622float2(__float22bfloat162_rn(fval));
  activated.x = __fmul_rn(activated.x, __fadd_rn(u.x, beta));
  activated.y = __fmul_rn(activated.y, __fadd_rn(u.y, beta));
  return __float22bfloat162_rn(activated);
}

template <int variant>
__device__ __forceinline__ __nv_bfloat162 silu_mul(const __nv_bfloat162 gate,
                                                   const __nv_bfloat162 up,
                                                   const float alpha,
                                                   const float beta) {
  if constexpr (variant == 1) {
    return silu_mul_v1(gate, up, alpha, beta);
  } else {
    return silu_mul_v0(gate, up, alpha, beta);
  }
}

// 8 consecutive columns (one int4 of bf16) of gate and up -> 8 outputs.
template <int variant>
__device__ __forceinline__ int4 silu_mul_int4(const int4 g, const int4 u,
                                              const float alpha,
                                              const float beta) {
  int4 o;
  const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&g);
  const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&u);
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
  for (int i = 0; i < 4; i++) op[i] = silu_mul<variant>(gp[i], up[i], alpha, beta);
  return o;
}

// Rows of the stream-K (part 2) tail: the fused kernel writes their gate|up in the stock layout
// (C, [size_m * top_k, size_n]); this applies silu_and_mul to exactly those rows into C2.
// The part-2 range is recomputed from num_tokens_past_padded with the formula of
// csrc/moe/marlin_moe_wna16/marlin_template.h:345-363 (a24668bd).
template <int variant>
__global__ void tail_silu_kernel(const int4* __restrict__ C, int4* __restrict__ C2,
                                 const int32_t* __restrict__ sorted_token_ids,
                                 const int32_t* __restrict__ num_tokens_past_padded,
                                 const int prob_m_top_k, const int prob_n,
                                 const int moe_block_size, const int n_tiles,
                                 const int grid_blocks, const float alpha,
                                 const float beta) {
  const int parallel = num_tokens_past_padded[0] / moe_block_size;
  const int global_mn_tiles = parallel * n_tiles;
  int part2_mn_tiles = global_mn_tiles;
  if (global_mn_tiles > grid_blocks) {
    part2_mn_tiles = global_mn_tiles % grid_blocks;
    if (part2_mn_tiles * 3 <= grid_blocks) part2_mn_tiles += grid_blocks;
  }
  const int block = (global_mn_tiles - part2_mn_tiles) / n_tiles + blockIdx.x;
  if (block >= parallel) return;

  const int c_stride = prob_n / 8;    // int4 per row of C (gate|up)
  const int c2_stride = prob_n / 16;  // int4 per row of C2
  for (int idx = threadIdx.x; idx < moe_block_size * c2_stride; idx += blockDim.x) {
    const int r = idx / c2_stride;
    const int j = idx % c2_stride;
    const int sid = sorted_token_ids[block * moe_block_size + r];
    if (sid >= prob_m_top_k) continue;
    const int4 g = C[(int64_t)sid * c_stride + j];
    const int4 u = C[(int64_t)sid * c_stride + c2_stride + j];
    C2[(int64_t)sid * c2_stride + j] = silu_mul_int4<variant>(g, u, alpha, beta);
  }
}

// Exhaustive-test helper: same layout as silu_and_mul ([rows, 2d] -> [rows, d]).
template <int variant>
__global__ void silu_mul_rows_kernel(__nv_bfloat162* __restrict__ out,
                                     const __nv_bfloat162* __restrict__ in,
                                     const int64_t rows, const int d,
                                     const float alpha, const float beta) {
  const int half_pairs = d / 2;
  const int64_t total = rows * half_pairs;
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < total;
       i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t row = i / half_pairs;
    const int p = (int)(i % half_pairs);
    const __nv_bfloat162 g = in[row * d + p];
    const __nv_bfloat162 u = in[row * d + half_pairs + p];
    out[row * half_pairs + p] = silu_mul<variant>(g, u, alpha, beta);
  }
}

}  // namespace pf_act
