/*
 * Modified by Neural Magic
 * Copyright (C) Marlin.2024 Elias Frantar
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * Adapted from https://github.com/IST-DASLab/marlin
 */

/*
 * pf-silu host side (2026-12-08). The thread configs, get_scales_cache_size,
 * get_kernel_cache_size, is_valid_config, the exec-config selection, the
 * c_tmp sizing and the launch are copied from vllm-project/vllm
 * csrc/moe/marlin_moe_wna16/ops.cu at a24668bddee510373f87dfd439b7d1bbf326bb00
 * (lines 54-68, 93-131, 133-160, 181-242, 244-375, 500-511), reduced to the
 * one case pf-silu supports: bf16 activations, NVFP4 weights (fp4 e2m1,
 * fp8 e4m3 group-16 scales, fp32 per-expert global scale), no bias, no zero
 * points, mul_topk_weights = false, use_atomic_add = false,
 * use_fp32_reduce = true, moe_block_size in {32, 48, 64}. The torch binding
 * uses the regular (non-stable) torch API.
 *
 * Exactness depends on launching with the SAME grid as the stock kernel
 * (sms * blocks_per_sm): it fixes the data-parallel / stream-K split and the
 * stream-K reduction order. See determine_exec_config_pf below.
 */

#define MARLIN_NAMESPACE_NAME pf_marlin

#include "pf_marlin/marlin_silu_template.h"
#include "pf_marlin/pf_act.cuh"

#include <torch/all.h>
#include <torch/library.h>
#include <c10/cuda/CUDAStream.h>  // not ATen/cuda/CUDAContext.h: the image lacks cusparse.h
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <vector>

namespace pf_marlin {

static constexpr vllm::ScalarTypeId kIdBF16 = vllm::kBFloat16.id();
static constexpr vllm::ScalarTypeId kIdFE2M1f = vllm::kFE2M1f.id();
static constexpr vllm::ScalarTypeId kIdFE4M3fn = vllm::kFE4M3fn.id();
// Same ids as the stock instances in the image's _moe_C PTX
// (Marlin<1125899906909960, 562949953487106, 1125899906909960, 2814749767172868, ...>).
static_assert(kIdBF16 == 1125899906909960LL, "bf16 id");
static_assert(kIdFE2M1f == 562949953487106LL, "fe2m1f id");
static_assert(kIdFE4M3fn == 2814749767172868LL, "fe4m3fn id");

static constexpr int kStages = 4;       // stock: 4 for every arch but sm_75
static constexpr int kGroupBlocks = 1;  // NVFP4: group 16 = 1 k16 block

#ifndef PF_SILU_VARIANT
  #define PF_SILU_VARIANT 1
#endif

// ---- the three instances the stock selection picks for moe_block_size 32/48/64 ----
// (threads, thread_m_blocks, thread_n_blocks, thread_k_blocks)
//   tm 4 -> (256, 4, 16, 4)   thread_k 64, thread_n 256, 1 block / SM
//   tm 3 -> (128, 3,  8, 4)   thread_k 64, thread_n 128, 2 blocks / SM
//   tm 2 -> (128, 2,  8, 4)   thread_k 64, thread_n 128, 2 blocks / SM
#define PF_KERNEL(THREADS, TM, TN, TK)                                     \
  MarlinSilu<kIdBF16, kIdFE2M1f, kIdBF16, kIdFE4M3fn, THREADS, TM, TN, TK, \
             false, kStages, kGroupBlocks, false>

// Instantiated implicitly by get_pf_kernel below (taking the address of each
// instance); stock uses explicit instantiations in generated files instead.

using PfFuncPtr = void (*)(const int4*, const int4*, int4*, int4*, const int4*,
                           const int4*, const float*, const int4*,
                           const int32_t*, const int32_t*, const int32_t*,
                           const float*, int, bool, int, int, int, int*, bool,
                           bool, bool, int4*, const float, const float);

// ---- verbatim from ops.cu (a24668bd) ----------------------------------------
typedef struct {
  int thread_k;
  int thread_n;
  int num_threads;
} thread_config_t;

thread_config_t large_batch_thread_configs[] = {
    // Ordered by priority

    // thread_k, thread_n, num_threads
    {64, 256, 256},
    {64, 128, 128},
    {128, 64, 128}};

typedef struct {
  int blocks_per_sm;
  thread_config_t tb_cfg;
} exec_config_t;

int get_scales_cache_size(thread_config_t const& th_config, int prob_m,
                          int prob_n, int prob_k, int num_bits, int group_size,
                          int stages) {
  int tb_n = th_config.thread_n;
  int tb_k = th_config.thread_k;

  // Get max scale groups per thread-block
  int tb_groups;
  if (group_size == -1) {
    tb_groups = 1;
  } else {
    tb_groups = div_ceil(tb_k, group_size);
  }

  int tb_scales = tb_groups * tb_n * 2;
  return tb_scales * stages;
}

int get_kernel_cache_size(thread_config_t const& th_config, bool m_block_size_8,
                          int thread_m_blocks, int prob_m, int prob_n,
                          int prob_k, int num_bits, int group_size, int has_zp,
                          int is_zp_float, int stages) {
  int pack_factor = 32 / num_bits;

  // Get B size
  int tb_k = th_config.thread_k;
  int tb_n = th_config.thread_n;
  int tb_m = thread_m_blocks * 16;

  // shm size for block_sorted_ids/rd_block_sorted_ids/block_topk_weights
  // both of them requires tb_m * 4 bytes (tb_m * int32 or tb_m * float32)
  int sh_block_meta_size = tb_m * 16;
  int sh_a_size = stages * (tb_m * tb_k) * 2;
  int sh_b_size = stages * (tb_k * tb_n / pack_factor) * 4;
  int sh_red_size = tb_m * (tb_n + 8) * 2;
  int sh_bias_size = tb_n * 2;
  int tmp_size =
      (sh_b_size > sh_red_size ? sh_red_size : sh_b_size) + sh_bias_size;
  tmp_size = max(max(sh_b_size, sh_red_size), tmp_size);

  int sh_s_size = get_scales_cache_size(th_config, prob_m, prob_n, prob_k,
                                        num_bits, group_size, stages);
  int sh_zp_size = 0;
  if (has_zp) {
    if (is_zp_float)
      sh_zp_size = sh_s_size;
    else if (num_bits == 4)
      sh_zp_size = sh_s_size / 4;
    else if (num_bits == 8)
      sh_zp_size = sh_s_size / 2;
  }

  int total_size =
      tmp_size + sh_a_size + sh_s_size + sh_zp_size + sh_block_meta_size;

  return total_size;
}

bool is_valid_config(thread_config_t const& th_config, bool m_block_size_8,
                     int thread_m_blocks, int prob_m, int prob_n, int prob_k,
                     int num_bits, int group_size, int has_zp, int is_zp_float,
                     int stages, int max_shared_mem) {
  // Sanity
  if (th_config.thread_k == -1 || th_config.thread_n == -1 ||
      th_config.num_threads == -1) {
    return false;
  }

  // Verify K/N are divisible by thread K/N
  if (prob_k % th_config.thread_k != 0 || prob_n % th_config.thread_n != 0) {
    return false;
  }

  // Verify min for thread K/N
  if (th_config.thread_n < min_thread_n || th_config.thread_k < min_thread_k) {
    return false;
  }

  // num_threads must be at least 128 (= 4 warps)
  if (th_config.num_threads < 128) {
    return false;
  }

  // Check that pipeline fits into cache
  int cache_size = get_kernel_cache_size(
      th_config, m_block_size_8, thread_m_blocks, prob_m, prob_n, prob_k,
      num_bits, group_size, has_zp, is_zp_float, stages);
  return cache_size <= max_shared_mem;
}
// ---- end verbatim ------------------------------------------------------------

// The pf-silu kernel for a stock thread config, or nullptr when not built.
PfFuncPtr get_pf_kernel(int thread_m_blocks, thread_config_t const& c) {
  if (c.thread_k == 64 && c.thread_n == 256 && c.num_threads == 256 &&
      thread_m_blocks == 4)
    return PF_KERNEL(256, 4, 16, 4);
  if (c.thread_k == 64 && c.thread_n == 128 && c.num_threads == 128) {
    if (thread_m_blocks == 3) return PF_KERNEL(128, 3, 8, 4);
    if (thread_m_blocks == 2) return PF_KERNEL(128, 2, 8, 4);
  }
  return nullptr;
}

// ---- pf-ms1: MarlinSilu config variants (microbenchmark only) ---------------
#define PF_KERNEL_S(THREADS, TM, TN, TK, ST)                               \
  MarlinSilu<kIdBF16, kIdFE2M1f, kIdBF16, kIdFE4M3fn, THREADS, TM, TN, TK, \
             false, ST, kGroupBlocks, false>
#define PF_KERNEL_SO(THREADS, TM, TN, TK, ST, OPTS)                        \
  MarlinSilu<kIdBF16, kIdFE2M1f, kIdBF16, kIdFE4M3fn, THREADS, TM, TN, TK, \
             false, ST, kGroupBlocks, false, OPTS>

struct MsVariant {
  PfFuncPtr k;
  int threads, tm, tn, tk, stages, bps;
  int ske = 0;  // pf-ms3: stream-K of the 2x wider config
};

// v0 is the served instance (PF_KERNEL(256, 4, 16, 4), stages kStages = 4).
MsVariant ms_variant(int v) {
  switch (v) {
    case 0: return {PF_KERNEL_S(256, 4, 16, 4, 4), 256, 4, 16, 4, 4, 1};
    case 3: return {PF_KERNEL_S(128, 4, 8, 4, 3), 128, 4, 8, 4, 3, 2};
    // v10 = v3 + SKE: v0's stream-K split on 64x128 tiles, 2 CTAs / SM (bitwise vs v0)
    case 10: return {PF_KERNEL_SO(128, 4, 8, 4, 3, 2), 128, 4, 8, 4, 3, 2, 1};
    default: return {nullptr, 0, 0, 0, 0, 0, 0};
  }
}


// determine_exec_config (ops.cu:181-242) for thread_m_blocks > 1, NVFP4.
// Differences from stock, and why they cannot change the choice:
//  - stock skips configs whose Marlin instance was not generated
//    (MarlinDefault). For bf16 x fe2m1f x fe4m3fn, group_blocks 1, the image's
//    _moe_C PTX has all three large-batch configs for tm 2, 3, 4
//    (Li256ELi{2,3,4}ELi16ELi4, Li128ELi{2,3,4}ELi8ELi4, Li128ELi{2,3,4}ELi4ELi8),
//    so nothing is skipped.
//  - stock reads attr.numRegs of the STOCK kernel. The register term is
//    255*1024 / (numRegs * threads * 4) = 255 / numRegs (256 threads) or
//    510 / numRegs (128 threads). With numRegs <= 255 it is >= 1 and >= 2;
//    the shared-memory term for (64,256,256) is 1 at tm 2..4 and the cap for
//    thread_m_blocks > 1 is 2, so the register term never decides. It is
//    therefore left out (registers of the pf kernel are reported separately).
exec_config_t determine_exec_config_pf(int prob_m, int prob_n, int prob_k,
                                       int top_k, int thread_m_blocks,
                                       int max_shared_mem, int sms) {
  const int num_bits = 4, group_size = 16, stages = kStages;
  const bool m_block_size_8 = false, has_zp = false, is_zp_float = false;
  exec_config_t exec_cfg = exec_config_t{1, thread_config_t{-1, -1, -1}};
  int count = 0;
  for (auto const& th_config : large_batch_thread_configs) {
    if (!is_valid_config(th_config, m_block_size_8, thread_m_blocks, prob_m,
                         prob_n, prob_k, num_bits, group_size, has_zp,
                         is_zp_float, stages, max_shared_mem - 512)) {
      continue;
    }
    int cache_size = get_kernel_cache_size(
        th_config, m_block_size_8, thread_m_blocks, prob_m, prob_n, prob_k,
        num_bits, group_size, has_zp, is_zp_float, stages);
    int allow_count = max_shared_mem / (cache_size + 1536);
    allow_count = max(min(allow_count, 2), 1);  // thread_m_blocks > 1
    if (prob_n / th_config.thread_n * prob_m * top_k * 4 < sms * allow_count) {
      allow_count =
          max(prob_n / th_config.thread_n * prob_m * top_k * 4 / sms, 1);
    }
    if (allow_count > count) {
      count = allow_count;
      exec_cfg = {count, th_config};
    }
  }
  return exec_cfg;
}

struct PfPlan {
  bool ok = false;
  const char* why = "";
  exec_config_t cfg{1, {-1, -1, -1}};
  int blocks = 0;         // grid of the Marlin launch (sms * blocks_per_sm)
  int n_tiles = 0;        // prob_n / thread_n
  int dyn_smem = 0;       // dynamic shared memory of the launch (as stock)
  int thread_m_blocks = 0;
  PfFuncPtr kernel = nullptr;
  int tail_n_tiles = 0;  // pf-ms3: the stream-K split's tiles / grid (tail kernel)
  int tail_blocks = 0;
};

PfPlan make_plan(int dev, int size_m, int size_n, int size_k,
                 int moe_block_size, int top_k) {
  PfPlan p;
  if (moe_block_size != 32 && moe_block_size != 48 && moe_block_size != 64) {
    p.why = "moe_block_size not in {32, 48, 64}";
    return p;
  }
  if (size_n % 256 != 0 || size_k % 64 != 0) {
    p.why = "size_n % 256 or size_k % 64";
    return p;
  }
  int max_shared_mem = 0, sms = 0, major = 0, minor = 0;
  cudaDeviceGetAttribute(&max_shared_mem,
                         cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
  if (major * 10 + minor < 80) {
    p.why = "needs sm_80+ (stock uses 4 stages there)";
    return p;
  }
  p.thread_m_blocks = div_ceil(moe_block_size, 16);
  p.cfg = determine_exec_config_pf(size_m, size_n, size_k, top_k,
                                   p.thread_m_blocks, max_shared_mem, sms);
  p.kernel = get_pf_kernel(p.thread_m_blocks, p.cfg.tb_cfg);
  if (p.kernel == nullptr) {
    p.why = "stock would pick a config pf-silu does not build";
    return p;
  }
  p.blocks = sms * p.cfg.blocks_per_sm;
  p.dyn_smem = max_shared_mem;
  if (p.cfg.blocks_per_sm > 1)
    p.dyn_smem = max_shared_mem / p.cfg.blocks_per_sm - 1024;
  if (!is_valid_config(p.cfg.tb_cfg, false, p.thread_m_blocks, size_m, size_n,
                       size_k, 4, 16, false, false, kStages, p.dyn_smem)) {
    p.why = "config does not fit (stock would fail too)";
    return p;
  }
  p.n_tiles = size_n / p.cfg.tb_cfg.thread_n;
  // Part 1 / part 2 boundary on a whole moe block: global_mn_tiles and
  // part2_mn_tiles are then multiples of n_tiles, so no moe block has tiles in
  // both parts (the tail kernel works per moe block).
  if (p.blocks % p.n_tiles != 0) {
    p.why = "grid not a multiple of n_tiles";
    return p;
  }
  // A virtual tile holds thread_n / 2 gate columns: they must tile size_n / 2.
  if ((size_n / 2) % (p.cfg.tb_cfg.thread_n / 2) != 0) {
    p.why = "size_n / 2 not a multiple of thread_n / 2";
    return p;
  }
  p.tail_n_tiles = p.n_tiles;
  p.tail_blocks = p.blocks;
  p.ok = true;
  return p;
}


// pf-ms1: plan for a forced variant (same checks as make_plan, the variant's
// stages and blocks per SM instead of the stock selection).
PfPlan make_plan_v(int dev, int size_m, int size_n, int size_k,
                   int moe_block_size, int top_k, int v) {
  PfPlan p;
  MsVariant mv = ms_variant(v);
  if (mv.k == nullptr) {
    p.why = "unknown variant";
    return p;
  }
  if (moe_block_size != 16 * mv.tm) {
    p.why = "moe_block_size != 16 * thread_m_blocks";
    return p;
  }
  int max_shared_mem = 0, sms = 0;
  cudaDeviceGetAttribute(&max_shared_mem,
                         cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  p.thread_m_blocks = mv.tm;
  p.cfg = exec_config_t{mv.bps, thread_config_t{mv.tk * 16, mv.tn * 16, mv.threads}};
  p.kernel = mv.k;
  p.blocks = sms * mv.bps;
  p.dyn_smem = max_shared_mem;
  if (mv.bps > 1) p.dyn_smem = max_shared_mem / mv.bps - 1024;
  if (!is_valid_config(p.cfg.tb_cfg, false, mv.tm, size_m, size_n, size_k, 4,
                       16, false, false, mv.stages, p.dyn_smem)) {
    p.why = "variant does not fit";
    return p;
  }
  p.n_tiles = size_n / p.cfg.tb_cfg.thread_n;
  if (p.blocks % p.n_tiles != 0) {
    p.why = "grid not a multiple of n_tiles";
    return p;
  }
  if ((size_n / 2) % (p.cfg.tb_cfg.thread_n / 2) != 0) {
    p.why = "size_n / 2 not a multiple of thread_n / 2";
    return p;
  }
  p.tail_n_tiles = mv.ske ? p.n_tiles / 2 : p.n_tiles;
  p.tail_blocks = mv.ske ? p.blocks / 2 : p.blocks;
  if (mv.ske && (p.blocks % 2 != 0 || p.n_tiles % 2 != 0 ||
                 p.tail_blocks % p.tail_n_tiles != 0)) {
    p.why = "SKE needs an even grid and n_tiles, wide grid a multiple of wide n_tiles";
    return p;
  }
  p.ok = true;
  return p;
}

// pf-silu2: the stock plan, or (ske, moe_block_size 64) v10 when the stock
// plan is the 256-thread 64x256 instance at 1 CTA / SM, i.e. exactly the
// config v10 emulates (same grid / 2 and n_tiles / 2 for the stream-K split).
PfPlan make_plan_ske(int dev, int size_m, int size_n, int size_k,
                     int moe_block_size, int top_k, bool ske, bool* used) {
  *used = false;
  PfPlan p = make_plan(dev, size_m, size_n, size_k, moe_block_size, top_k);
  if (!ske || !p.ok || p.thread_m_blocks != 4 || p.cfg.blocks_per_sm != 1 ||
      p.cfg.tb_cfg.thread_k != 64 || p.cfg.tb_cfg.thread_n != 256 ||
      p.cfg.tb_cfg.num_threads != 256 || p.kernel != PF_KERNEL(256, 4, 16, 4))
    return p;
  PfPlan q = make_plan_v(dev, size_m, size_n, size_k, moe_block_size, top_k, 10);
  if (!q.ok || q.tail_blocks != p.blocks || q.tail_n_tiles != p.n_tiles)
    return p;
  *used = true;
  return q;
}

}  // namespace pf_marlin

// -----------------------------------------------------------------------------
// torch ops
// -----------------------------------------------------------------------------

// fused_config(size_m, size_n, size_k, moe_block_size, top_k) ->
//   [ok, thread_k, thread_n, threads, blocks_per_sm, grid, n_tiles, dyn_smem,
//    num_regs, local_bytes, max_threads_per_block, variant]
std::vector<int64_t> pf_fused_config(int64_t size_m, int64_t size_n,
                                     int64_t size_k, int64_t moe_block_size,
                                     int64_t top_k) {
  using namespace pf_marlin;
  int dev = 0;
  cudaGetDevice(&dev);
  PfPlan p = make_plan(dev, size_m, size_n, size_k, moe_block_size, top_k);
  int regs = -1, local = -1, maxthr = -1;
  if (p.kernel != nullptr) {
    cudaFuncAttributes attr;
    if (cudaFuncGetAttributes(&attr, p.kernel) == cudaSuccess) {
      regs = attr.numRegs;
      local = (int)attr.localSizeBytes;
      maxthr = attr.maxThreadsPerBlock;
    }
  }
  return {p.ok ? 1 : 0,
          p.cfg.tb_cfg.thread_k,
          p.cfg.tb_cfg.thread_n,
          p.cfg.tb_cfg.num_threads,
          p.cfg.blocks_per_sm,
          p.blocks,
          p.n_tiles,
          p.dyn_smem,
          regs,
          local,
          maxthr,
          PF_SILU_VARIANT};
}

// variant_info(v, size_m, size_n, size_k, moe_block_size, top_k) ->
//   [ok, threads, tm, tn, tk, stages, blocks_per_sm, grid, n_tiles, dyn_smem, regs, local]
std::vector<int64_t> pf_variant_info(int64_t v, int64_t size_m, int64_t size_n,
                                     int64_t size_k, int64_t moe_block_size,
                                     int64_t top_k) {
  using namespace pf_marlin;
  int dev = 0;
  cudaGetDevice(&dev);
  MsVariant mv = ms_variant((int)v);
  PfPlan p = make_plan_v(dev, size_m, size_n, size_k, moe_block_size, top_k, (int)v);
  int regs = -1, local = -1;
  if (mv.k != nullptr) {
    cudaFuncAttributes attr;
    if (cudaFuncGetAttributes(&attr, mv.k) == cudaSuccess) {
      regs = attr.numRegs;
      local = (int)attr.localSizeBytes;
    }
  }
  return {p.ok ? 1 : 0, mv.threads, mv.tm, mv.tn, mv.tk, mv.stages, mv.bps,
          p.blocks, p.n_tiles, p.dyn_smem, regs, local};
}

// ske_info(size_m, size_n, size_k, moe_block_size, top_k) -> [ske used, grid, n_tiles, tail grid, tail n_tiles]
std::vector<int64_t> pf_ske_info(int64_t size_m, int64_t size_n, int64_t size_k,
                                 int64_t moe_block_size, int64_t top_k) {
  using namespace pf_marlin;
  int dev = 0;
  cudaGetDevice(&dev);
  bool used = false;
  PfPlan p = make_plan_ske(dev, size_m, size_n, size_k, moe_block_size, top_k, true, &used);
  return {used ? 1 : 0, p.blocks, p.n_tiles, p.tail_blocks, p.tail_n_tiles};
}

// GEMM1 (gate|up) + silu_and_mul in one Marlin launch plus a small tail launch.
//   c2      [size_m * top_k, size_n / 2] bf16: the silu_and_mul output
//           (what torch.ops._C.silu_and_mul(c2, gemm1_out) would write)
//   c_tmp_gu [size_m * top_k, size_n] bf16: scratch; only the rows of the
//           stream-K tail blocks are written (gate|up, stock values)
void pf_moe_wna16_marlin_gemm_silu2(
    torch::Tensor const& a, torch::Tensor& c_scratch, torch::Tensor& c2,
    torch::Tensor const& b_q_weight, torch::Tensor const& b_scales,
    torch::Tensor const& global_scale, torch::Tensor& workspace,
    torch::Tensor const& sorted_token_ids, torch::Tensor const& expert_ids,
    torch::Tensor const& num_tokens_past_padded, int64_t moe_block_size,
    int64_t top_k, int64_t b_type_id, int64_t size_m, int64_t size_n,
    int64_t size_k, double act_alpha, double act_beta, int64_t ske) {
  using namespace pf_marlin;
  TORCH_CHECK(a.scalar_type() == at::kBFloat16, "pf-silu: a must be bf16");
  TORCH_CHECK(b_type_id == kIdFE2M1f, "pf-silu: weights must be fe2m1f");
  TORCH_CHECK(b_scales.scalar_type() == at::kFloat8_e4m3fn,
              "pf-silu: NVFP4 scales (float8_e4m3fn)");
  TORCH_CHECK(global_scale.scalar_type() == at::kFloat &&
                  global_scale.numel() == b_q_weight.size(0),
              "pf-silu: fp32 global scale per expert");
  TORCH_CHECK(a.is_cuda() && a.is_contiguous() && a.size(0) == size_m &&
                  a.size(1) == size_k,
              "pf-silu: a shape / layout");
  TORCH_CHECK(b_q_weight.is_contiguous() && b_scales.is_contiguous(),
              "pf-silu: weights contiguous");
  TORCH_CHECK(size_k % tile_size == 0 &&
                  size_k / tile_size == b_q_weight.size(1),
              "pf-silu: b_q_weight dim 1");
  TORCH_CHECK((b_q_weight.size(2) / tile_size) * 8 == size_n,
              "pf-silu: b_q_weight dim 2");
  TORCH_CHECK(b_scales.dim() == 3 && b_scales.size(2) == size_n &&
                  b_scales.size(1) * 16 == size_k,
              "pf-silu: group-16 scales");
  TORCH_CHECK(c_scratch.scalar_type() == at::kBFloat16 &&
                  c_scratch.is_contiguous() &&
                  c_scratch.size(0) == size_m * top_k &&
                  c_scratch.size(1) == size_n,
              "pf-silu: c_scratch [size_m * top_k, size_n] bf16");
  TORCH_CHECK(c2.scalar_type() == at::kBFloat16 && c2.is_contiguous() &&
                  c2.size(0) == size_m * top_k && c2.size(1) == size_n / 2,
              "pf-silu: c2 [size_m * top_k, size_n / 2] bf16");
  TORCH_CHECK(sorted_token_ids.scalar_type() == at::kInt &&
                  expert_ids.scalar_type() == at::kInt &&
                  num_tokens_past_padded.scalar_type() == at::kInt,
              "pf-silu: int32 routing tensors");

  const int dev = a.get_device();
  const c10::cuda::OptionalCUDAGuard device_guard(a.device());
  bool used = false;
  PfPlan p = make_plan_ske(dev, size_m, size_n, size_k, moe_block_size, top_k, ske != 0, &used);
  TORCH_CHECK(p.ok, "pf-silu: unsupported case: ", p.why);

  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  // workspace check as stock (ops.cu:613-618)
  const int max_n_tiles = size_n / min_thread_n;
  const int min_workspace_size =
      min(max_n_tiles * (int)(sorted_token_ids.size(0) / moe_block_size),
          sms * 4);
  TORCH_CHECK(workspace.numel() >= min_workspace_size,
              "pf-silu: workspace too small");

  // c_tmp as stock (ops.cu:500-511), use_fp32_reduce && !use_atomic_add
  const long max_c_tmp_size =
      std::min((long)size_n * sorted_token_ids.size(0),
               (long)sms * 4 * moe_block_size * max_thread_n);
  torch::Tensor c_tmp =
      torch::empty({max_c_tmp_size}, a.options().dtype(at::kFloat));

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev);
  cudaFuncSetAttribute(p.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       p.dyn_smem);
  // clang-format off
  p.kernel<<<p.blocks, p.cfg.tb_cfg.num_threads, p.dyn_smem, stream>>>(
      (const int4*)a.data_ptr(), (const int4*)b_q_weight.data_ptr(),
      (int4*)c_scratch.data_ptr(), (int4*)c_tmp.data_ptr(),
      /*b_bias_ptr=*/nullptr, (const int4*)b_scales.data_ptr(),
      global_scale.data_ptr<float>(), /*zp_ptr=*/nullptr,
      sorted_token_ids.data_ptr<int32_t>(), expert_ids.data_ptr<int32_t>(),
      num_tokens_past_padded.data_ptr<int32_t>(), /*topk_weights_ptr=*/nullptr,
      (int)top_k, /*mul_topk_weights=*/false, (int)size_m, (int)size_n,
      (int)size_k, workspace.data_ptr<int>(), /*has_bias=*/false,
      /*use_atomic_add=*/false, /*use_fp32_reduce=*/true,
      (int4*)c2.data_ptr(), (float)act_alpha, (float)act_beta);
  // clang-format on
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Stream-K tail: at most G + G/3 tiles (marlin_template.h:345-363).
  const int tail_grid = div_ceil(p.tail_blocks + p.tail_blocks / 3, p.tail_n_tiles) + 1;
  pf_act::tail_silu_kernel<PF_SILU_VARIANT><<<tail_grid, 256, 0, stream>>>(
      (const int4*)c_scratch.data_ptr(), (int4*)c2.data_ptr(),
      sorted_token_ids.data_ptr<int32_t>(),
      num_tokens_past_padded.data_ptr<int32_t>(), (int)(size_m * top_k),
      (int)size_n, (int)moe_block_size, p.tail_n_tiles, p.tail_blocks, (float)act_alpha,
      (float)act_beta);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Exhaustive act test: out [rows, d] = silu_and_mul(input [rows, 2d]) with the
// given variant (both variants are always built for this test).
void pf_silu_mul_test(torch::Tensor& out, torch::Tensor const& input,
                      int64_t variant) {
  TORCH_CHECK(input.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16 && input.is_contiguous() &&
                  out.is_contiguous() && input.dim() == 2 && out.dim() == 2 &&
                  input.size(0) == out.size(0) &&
                  input.size(1) == 2 * out.size(1) && out.size(1) % 2 == 0,
              "pf-silu: silu_mul_test shapes");
  const c10::cuda::OptionalCUDAGuard device_guard(input.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const int64_t rows = input.size(0);
  const int d = (int)out.size(1);
  const int64_t pairs = rows * (d / 2);
  const int grid = (int)std::min<int64_t>((pairs + 255) / 256, 65535);
  auto* o = reinterpret_cast<__nv_bfloat162*>(out.data_ptr());
  auto* i = reinterpret_cast<const __nv_bfloat162*>(input.data_ptr());
  if (variant == 1)
    pf_act::silu_mul_rows_kernel<1>
        <<<grid, 256, 0, stream>>>(o, i, rows, d, 1.0f, 0.0f);
  else
    pf_act::silu_mul_rows_kernel<0>
        <<<grid, 256, 0, stream>>>(o, i, rows, d, 1.0f, 0.0f);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY(pf_marlin2, m) {
  m.def(
      "moe_wna16_marlin_gemm_silu(Tensor a, Tensor(a!) c_scratch, "
      "Tensor(b!) c2, Tensor b_q_weight, Tensor b_scales, "
      "Tensor global_scale, Tensor(c!) workspace, Tensor sorted_token_ids, "
      "Tensor expert_ids, Tensor num_tokens_past_padded, int moe_block_size, "
      "int top_k, int b_type_id, int size_m, int size_n, int size_k, "
      "float act_alpha, float act_beta, int ske) -> ()");
  m.def(
      "ske_info(int size_m, int size_n, int size_k, int moe_block_size, "
      "int top_k) -> int[]",
      &pf_ske_info);
  m.def(
      "variant_info(int v, int size_m, int size_n, int size_k, "
      "int moe_block_size, int top_k) -> int[]",
      &pf_variant_info);
  m.def(
      "silu_mul_test(Tensor(a!) out, Tensor input, int variant) -> ()");
  m.def(
      "fused_config(int size_m, int size_n, int size_k, int moe_block_size, "
      "int top_k) -> int[]",
      &pf_fused_config);
}

TORCH_LIBRARY_IMPL(pf_marlin2, CUDA, m) {
  m.impl("moe_wna16_marlin_gemm_silu", &pf_moe_wna16_marlin_gemm_silu2);
  m.impl("silu_mul_test", &pf_silu_mul_test);
}
