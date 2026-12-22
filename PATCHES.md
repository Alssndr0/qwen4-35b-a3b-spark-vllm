# What is changed

Every change this recipe makes to the myllmbox vLLM recipe for Qwen4-35B-A3B on a DGX Spark: the launch flags and
environment switches `run.sh` adds, its own weight files, the engine files it changes at startup, the pacing policy
file, and what each change does to the model's outputs. The short tags in brackets (VP2, KT3...) are the names the changes had during
tuning; the code comments use them too.

## How the changes are applied

The engine is their public image, `myllmbox/qwen4-35b-a3b-vllm:v1`, pinned by digest
(`sha256:0ce8fa44f839e35f36d061eac777957f6a6a112efb13aace53304572237e6b34`): vLLM `f247de72b` with their patches. This
repository does not copy any of its files. Instead, `run.sh` starts the container with `files/apply.py` as its entry
point, which:

1. reads `files/manifest.json`, the list of every engine file this recipe changes;
2. for a file of the image, checks that its sha256 is the one this recipe was measured on, applies our unified diff
   from `files/edits/`, and checks that the result's sha256 is the measured file's;
3. for a new file, copies it from `files/modules/` and checks its sha256;
4. then replaces itself with `vllm serve` and the flags from `run.sh`.

Any other hash stops the start with an error, so a different image never runs with half of the changes. A restarted
container finds the files already in place and skips them. `run.sh` also runs `apply.py --check` in a throwaway
container before every boot.

One CUDA kernel of this recipe ships as source in `files/kernels/` ([Custom CUDA kernel](#custom-cuda-kernel)).
On the first run, `run.sh` builds it inside the pinned image with its own compiler (no GPU needed, a minute or two)
into `cache/kernels/<hash of the sources>/`, and the serve mounts that directory read-only at `/pfk`. A changed
source gets a new directory, so a stale build is never loaded. The diffs have no context lines (the file they apply to is pinned by its sha256): they
hold our added lines and the original lines we replace. Every changed file starts with a one-line notice naming
this repository.

## Launch: what differs from their recipe

Everything in their `recipe.yaml` (commit `a04ddda`) is kept: the same image, flags, environment and CPU set. Added:

| Flag or switch | Value | What it does |
|---|---|---|
| `--use-replayssm` | | vLLM's RecoverSSM for the linear-attention (GDN) layers, already in their image but not enabled by their recipe: the verify step reads the state at one checkpoint and replays the accepted tokens from an fp32 record, instead of writing one recurrent state per draft position [VP1]. |
| `--scheduler-cls` | `mbx_sched.SmoothScheduler` | The scheduler that runs the prefill pacing policy (below). With the policy off it schedules exactly like vLLM's async scheduler. |
| `--served-model-name` | `qwen4-35b-a3b` | Theirs is `Qwen/Qwen4-35B-A3B`. |
| `VP_WEIGHTS` | `/spark-weights` | This recipe's own weight files ([Weights](#weights)): the target's dense layers in 5 and 6 bits, its LM head behind a 3-bit screen, its routed experts in 4 bits. `run.sh` downloads them and checks their sha256 [W6Q, IN5, X4]. |
| `VP_W8_DENSE` | a regex (see `run.sh`) | The target linears that take part: the linear-attention `in_proj_qkvz` and `out_proj`, the full-attention `qkv_proj` and `o_proj`, the shared-expert MLP, the per-layer-embedding `kv_proj` and the sparse-attention indexer projection; never the vision tower or MTP. Without `VP_WEIGHTS` they would get per-row INT8 weights at load. |
| `VP_W8_LMHEAD` | 1 | The target LM head takes part too. The drafter's NVFP4 head copy (theirs) is made from the BF16 head first, so the drafter is unchanged [VP2]. |
| `VP_HEAD_K`, `VP_HEAD_LOW_K` | 256, 512 | How many tokens per row get an exact score after the head's screen: 256 behind the full 3-bit screen, 512 behind the low-rank one ([Weights](#weights)) [HD3, HLR]. |
| `VP_COMPACT` | 1 | Verification and sampling run on the tokens that can matter instead of the whole vocabulary ([Compact sampling](#compact-sampling)) [CL]. |
| `VP_W8_HC` | 1 | Per-row INT8 copies of the hyper-connection projections, kept next to the BF16 weights [VP3b]. |
| `VP_W8_HC_MAXM` | 128 | The INT8 hyper-connection copies serve calls of up to 128 rows: decode and verify up to 16 requests. Prefill keeps the BF16 path [KT3]. |
| `VP_DRAFT_BITS` | 5 | The drafter's dense layers (context projection, attention, MLP, the small projections of its convolutions and candidate head) are quantized to 5 bits while the server loads, from its own BF16 weights and without data [DR]. |
| `VP_STATE_STREAM` | 1 | The bookkeeping of the linear-attention states (commit, checkpoints) is launched on its own CUDA stream beside the drafter instead of in line with the step [SS]. |
| `VP_GROUP_META` | 1 | The layer groups of a batch share one set of batch metadata; they differ only in their state indices, which used to be the reason to build and copy the same tensors again for each group [GM]. |
| `VP_W8_MID_EXTRA` | a table (see `run.sh`) | Launches measured on the GB10 for INT8 shapes at 17 to 64 rows; the final hyper-connection mixer uses them [FM1]. |
| `VP_HD1`, `VP_HD1_MAXM`, `VP_HD1_TABLE` | 1, 64, a table | The hyper-connection chain of each sublayer (INT8 down projection, SiLU, INT8 up projection, gate mix) runs as two kernels: the down projection split along K, with the last block to finish summing the parts in a fixed order, then the up projection fused with the gate mix. Used for calls of up to 64 rows (decode and verify up to about 10 requests); larger calls keep the previous path [HD1b]. |
| `--speculative-config` | adds `"attention_backend":"TRITON_ATTN"` | The drafter's attention runs on vLLM's Triton attention kernel instead of FlashAttention 2. The target keeps its backends [DA1b]. |
| `VP_DA1B` | a table (see `run.sh`) | Launch parameters for that Triton kernel per batch size, measured on the GB10 for the drafter's short sliding-window queries, with the split over the context laid over the window only. Other attention calls launch as before [DA1b]. |
| `VP_CV1` | 1 | Commit in verify: after a verify step, a linear-attention state whose accepted tokens stay inside their KV block is no longer updated and written back at once. The next verify step folds those tokens in first, with the same arithmetic in the same order, so each such state is read and written once per step instead of twice. A request that skips a step, finishes or is preempted gets its pending tokens folded in right away [CV1]. |
| `VP_GV3` | 4 | The linear-attention verify kernel loads the next token's inputs before it computes the current token, and skips the positions past each request's draft window [GV4]. |
| `VP_BCFREE` | `verify` | A sync-free count for their draft-length controller. The controller (closed source, in their image) calls `torch.bincount` every decode step, and on CUDA that call reads a value back to the CPU, so the CPU waits for the GPU to finish before it can launch the next step. When the caller gives the number of bins, the same counts come from a fixed-size `scatter_add_` with no read-back. `verify` also runs `torch.bincount` on the first 64 calls after each start and checks that the counts are identical. On steps that carry a slice of layer-sliced prefill the count keeps the read-back, so the pacing keeps its timing [BCF]. |
| `VP_DRAFT_HOT` | `/draftvocab/hot.pt` | The drafter scores only these 49,152 of the 248,320 tokens, with an NVFP4 copy of those rows of the head, and maps its candidates back to target ids [VP5h]. `run.sh` mounts the file `DRAFT_VOCAB` names there (default `files/data/hot49152_mix.pt`); `DRAFT_VOCAB=off` leaves the variable unset and the drafter scores its full head. `./draft-vocab.sh` (`tools/draft_vocab.py`) builds a list from your own text. |
| `VP_CUTE_CACHE` | `/cache/cutedsl` | Compiled CuTeDSL kernels (the hyper-connection down projection and the skinny GEMMs, 127 units) are saved as object files in `cache/cutedsl/` and loaded on the next start instead of being compiled again: the start is about 40 s shorter, with the same kernels. Each file's key covers the GPU and CPU architecture, the CuTeDSL and TVM-FFI versions, the sha256 of the kernel sources and the kernel's parameters, so another GPU or image compiles its own; a file that fails to load is compiled again. A port of sfxnz's cache (MIT) [ST1]. |
| `--load-format` | `instanttensor` | The checkpoint is read with the image's InstantTensor loader instead of vLLM's default safetensors iterator: about 9 s instead of about 29 s for the 44 GiB of weights, the same weights (identical logprobs on our probe) [ST2]. |
| `VP_PFC` | 1 | Moves RecoverSSM's fp32 replay record off the KV cache page into its own buffer, so the page is back to 1,344 tokens and prefix-cache hits land on a 1,344-token grid instead of 2,688 [VP-PFC]. |
| `VP_HCMIX` | `512,32,256,32,4,3` | Their fused hyper-connection "up projection + gate mix" Triton kernel, which their image runs only on other GPUs, also runs on the GB10 for batches of 512 tokens or more, with a launch tuned on this GPU [HM1]. |
| `MBX_SIDECAR` | 1 | The worker side of layer-sliced prefill (below). |
| `MBX_SMOOTH_FILE` | `/cache/mbx-smooth.json` | The pacing policy file. The serve re-reads it when it changes. `run.sh` copies `files/mbx-smooth.json` there when `cache/` has none. |
| `VP_PF` | 7 items (see `run.sh`) | The exact prefill items, listed in [Exact prefill](#exact-prefill). `VP_PF_LIVE` is empty: no live switch file. |
| `VP_PF_DOWN`, `VP_PF_MIX`, `VP_PF_DET_BR`, `VP_PF_DET_WARPS`, `VP_PF_HCF_MINM`, `VP_PF_QSA_LO`, `PF_QSA_MIN_ROWS` | tables and thresholds | Launches and row thresholds for those items, measured on the GB10. Each is documented at the top of `files/modules/vllm/campaign_pf.py`. |
| `PF_QSA_SO`, `PF_QSA_SO_G4`, `VP_PF_QSA_DIR` | paths under `/pfk` | The custom kernel `run.sh` builds ([Custom CUDA kernel](#custom-cuda-kernel)). |
| `HUMMING_CACHE_DIR` | `/cache/humming` | Where the Humming library in the image keeps the kernels it compiles for this recipe's weights. |
| `--prefix-match-unit` | 64 | Prefix-cache hits can end at any 64-token boundary inside the 1,344-token page instead of only at page ends (the image's fine-grained hits) [PMU]. |
| `VP_PMU_DFLASH` | 1 | The drafter's KV gets the same 64-token hits; its cache manager otherwise stops at page ends, which made the target's finer hit useless [PMU-D]. |
| `VP_PMU_NOSPLIT` | 1 | The 64-token checkpoint at a prompt's tail is kept only when the chunk being computed contains it; the scheduler never adds a chunk for it [PMU-D2]. |
| `VP_RR`, `VP_RR_MAXLEN`, `VP_RR_SPARES` | 1, 300000, 2 | Reply reuse ([Agent follow-up turns](#agent-follow-up-turns-reply-reuse)) [RR, RR2]. |
| `VP_JX` | 1 | A follow-up turn's prompt is computed as one chunk instead of being stopped at the old cache junction [JX]. |
| `VP_XB` | 1 | The drafter's blocks of a reply that crossed a page boundary are cached too [XB-g3]. |
| `VP_COPY_MIN` | 5 | Copy drafts: when at least this many last tokens of a request occurred earlier in its own prompt or output, what followed them may be verified instead of the drafter's drafts ([Copy drafts and confidence cutoff](#copy-drafts-and-confidence-cutoff)) [CD]. |
| `VP_CUT_TAU` | `0.09,4:0.15` | Confidence cutoff: drafts whose predicted chance of being reached and accepted is below 0.09 (0.15 from 4 running requests) are not verified [CC]. |
| `MBX_DFLASH_DRAFT_SCALE` | 1.15 | The image's knob (theirs 1.0): the drafter's scores are multiplied by 1.15 before its drafts are drawn. Sharper drafts: more of them are accepted per step on code (+2 to +3 % tokens per second on public code prompts kept out of the tuning). The drafter only proposes; the target verifies every token, so outputs keep the target's distribution [DS]. |
| `VP_DRAFT_PAIR`, `VP_DRAFT_TOP_P` | 0.85, 0.92 | The distribution drafts are drawn from, for requests with a temperature above 0 ([Draft distribution](#draft-distribution)). 1 and 1 turn both off [DTP]. |
| `MBX_DEPTH_DEMOTE`, `MBX_DEPTH_CEIL` | `0,0`, `[4 -> 7, 8 -> 7]` | Theirs are `8,4` and `[4 -> 6, 8 -> 5]`. Their draft-length controller no longer shortens the blocks: it would count withdrawn drafts as rejections, and the cutoff decides per request and per step instead [CC]. |
| `--enable-scale-out` | | Registers vLLM's token-in route `/inference/v1/generate`, which our cache probes used during tuning. Serving through `/v1` is unchanged. |

## Weights

`run.sh` downloads 18.5 GB of weight files from this repository's release `weights-1` into `models/spark-weights/`
(`WEIGHTS_DIR` moves them) and checks them against `assets.sha256`. They replace the same layers of the NVFP4
checkpoint, which is still needed for everything else. At load, each dense layer is checked against the checkpoint's own
weights on random inputs, so files that do not belong to the checkpoint stop the start.

| Layers | Format | Quantized from |
|---|---|---|
| Linear-attention `in_proj_qkvz`, full-attention `qkv_proj` | 5 bits (int5 or FP5 E2M2, whichever fits the tensor better) | the BF16 weights of the NVFP4 checkpoint |
| The other dense layers: `out_proj`, `o_proj`, shared expert, per-layer-embedding `kv_proj`, indexer projection | 6 bits (int6 or FP6 E2M3) | the same |
| Routed experts, all 40 layers | int4 | Qwen's FP8 checkpoint, [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) |
| LM head | two int3 screens (full rank; rank 1024) in front of the checkpoint's BF16 head | the BF16 head |

Every format has one E4M3 scale per output row and 32 input columns and one BF16 scale per row (0.25 bits per weight in all),
and BF16 activations. The products run on the Humming kernels in the image: the experts with launches measured on the GB10, the
dense layers with Humming's own, except that one thread block sums each output (`use_stream_k` off). Humming's default adds partial
sums in the order the thread blocks finish, which gives other bits from run to run and is not faster at decode sizes.

**How they were quantized.** GPTQ (Frantar et al., 2022): the codes are chosen one block of 32 columns after the other, and each
block's rounding error is compensated in the columns that follow, weighted by the second moments of the layer's inputs. The
inputs were recorded on public text only: source files (CPython's standard library, C headers, Rust crates, npm packages) and
replies of this server to Spec-Bench prompts and to coding tasks over such files. An expert that saw few tokens is blended with
the moments of its layer. No text of the quality tests below was used.

**The head.** The LM head scores 248,320 tokens per row and is read in full for each step. Only the best few hundred scores
matter, so a 3-bit copy of the head scores all tokens, and the best 256 are scored again with the checkpoint's BF16 weights and
kept in fp32. For compact sampling the screen is smaller still: the hidden state is first projected on the 1,024 directions that
carry most of the head's output on ordinary text, and the best 512 tokens are scored exactly. On 2,048 held-out positions the sampled
distribution (top-k 20, top-p 0.95) differs from the exact head's by a KL of 0.00015; the BF16 rounding of the logits that a plain
serve has costs 0.0099.

**Experts.** In 4 bits with a scale per 32 columns they are smaller than the NVFP4 experts and closer to Qwen's FP8 weights
(error of a layer's whole output on held-out tokens, layers 0, 8 and 19: 4.0, 8.7 and 9.4 % against 6.1, 10.9 and 11.5 %). The
activation between an expert's two products is part of the first product's kernel (a small addition to Humming, bit-identical to
the separate kernel) [GLU].

## Engine files

Relative to the image's `dist-packages`. Lines added and removed by our diff, not counting the notice line.

| File | Kind | Lines | What changes |
|---|---|---|---|
| `vllm/vp_weights.py` | new | | This recipe's weight files: loading, checks, the head's screens, the routing of the engine's expert calls to the 4-bit experts, and the drafter's quantization at load [W6Q, IN5, X4, HD3, HLR, DR]. |
| `vllm/vp_compact.py` | new | | Compact sampling [CL]. |
| `vllm/vp_prefill.py` | new | | The hyper-connection combine that takes the experts' weighted sum with it, for prompt reading. |
| `vllm/campaign_vp_w8.py` | new | | Goes through the target's layers at load: hands dense layers, head and experts to `vp_weights.py`, makes the INT8 copies of the hyper-connection projections and routes calls to them by row count. |
| `vllm/campaign_w8_gemv.py` | new | | The INT8 W8A16 Triton GEMV and GEMM with launch tables measured on the GB10 for 1 to 128 rows [KT2, KT3]; the hyper-connection projections use them. |
| `vllm/campaign_hc_chain.py` | new | | The two hyper-connection chain kernels and their launch table [HD1b]. |
| `vllm/campaign_pf.py` | new | | The exact prefill items ([Exact prefill](#exact-prefill)): their Triton kernels, the hooks into the hyper-connection and sparse-attention paths, and the loading of the custom kernel. |
| `vllm/vp_rr.py` | new | | Reply reuse: where a reply's state is written and when it is published [RR]. |
| `vllm/v1/worker/gpu/model_runner.py` | edit | +71, -4 | Calls the weight conversion once the drafter has loaded, installs the prefill items and the CuTeDSL disk cache [ST1], calls the draft policy (after the drafter, and around the forward for withdrawn rows) [CD, CC], decides per batch whether the compact path fits [CL], and launches the state bookkeeping on its own stream [SS]. |
| `vllm/vp_cutedsl_cache.py` | new | | The CuTeDSL disk cache [ST1]: a port of `kernels/cutedsl_disk_cache.py` from [sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark) (MIT, notice kept in the file), switched on by `VP_CUTE_CACHE`. |
| `vllm/vp_drafts.py` | new | | Copy drafts and the confidence cutoff: the match search, the fitted rule, the cut, and the stand-ins for withdrawn rows [CD, CC]. |
| `vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py` | edit | +40, -3 | Keeps the drafter's candidate scores of the last step, which the copy rule reads [CD]. For sampled requests, the draft distribution of [DTP]. |
| `vllm/v1/worker/gpu/sample/sampler.py` | edit | +11, -5 | Marks the requests whose sampling needs only the best tokens [CL]; no copy of the logits when nobody reads it. |
| `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` | edit | +27, -16 | Hands those batches to `vp_compact.py` [CL]. |
| `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` | edit | +14, -2 | The resampling noise of a column is that of its token id, so a seed gives the same token with and without compact sampling [CL]. |
| `humming/config/config.py`, `humming/include/humming/epilogue/gmem_writer.cuh` | edit | +43 | SiLU and the product of an expert's two halves inside the first product's epilogue [GLU]. |
| `vllm/campaign_vp_hot.py` | new | | Builds the 49,152-row NVFP4 draft head. |
| `vllm/v1/worker/gpu/spec_decode/dflash/utils.py` | edit | +5 | Calls it after their head copy. |
| `vllm/model_executor/models/qwen3_dflash2.py` | edit | +7 | The drafter's candidate step uses the pruned head and maps ids back. |
| `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | edit | +184, -4 | The replay record in a per-layer buffer indexed by batch row [VP-PFC], kept in two copies that alternate between steps, plus the table of pending folds [CV1]; a hook for a fused prefill convolution that INT8 weights used, unused with this recipe's weights. |
| `vllm/model_executor/layers/mamba/gdn/recoverssm_gdn.py` | edit | +485, -71 | The verify and commit kernels address that buffer by row [VP-PFC]; the commit defers in-block states and the verify folds them in first [CV1]; the verify's token loop loads ahead and stops at the window [GV4]; the commit also writes the state at the reply's 64-token point into a spare page [RR]. |
| `vllm/v1/attention/backends/gdn_recoverssm.py` | edit | +25, -2 | Passes the speculative rows to the layers [CV1]; one set of batch metadata for all layer groups [GM]. |
| `vllm/v1/attention/backends/ple_recoverssm.py` | edit | +12 | The same 64-token point for the per-layer-embedding layer's convolution window [RR]. |
| `vllm/v1/worker/gpu/model_states/recoverssm.py` | edit | +73 | Tracks each request's previous batch row, folds in the pending tokens of requests that skip a step, finish or are preempted, and switches the record copy after each step [CV1]. |
| `vllm/v1/worker/gpu/model_states/mamba_hybrid.py` | edit | +8, -1 | Hands those calls to the RecoverSSM state [CV1]. |
| `vllm/v1/attention/ops/triton_unified_attention.py` | edit | +103, -3 | The `VP_DA1B` launch table for the drafter's attention [DA1b]. |
| `vllm/models/qwen4_exp/nvidia/model.py` | edit | +209, -4 | The page layout without the record [VP-PFC], the layer-sliced prefill hook [VP-SL], and the prefill hooks of the exact items. |
| `vllm/models/qwen4_exp/nvidia/hyperconnection.py` | edit | +55 | The fused up + gate mix on sm12x from `VP_HCMIX` [HM1]; prefill rows take the chain of [HCF]. |
| `vllm/v1/core/single_type_kv_cache_manager.py` | edit | +355, -3 | 64-token hits for the drafter [PMU-D]; the spare state pages and the publication of a reply's 64-token point [RR, RR2]; the drafter blocks of block-crossing replies, with the prompt's own key kept [XB-g3, TKEY]. |
| `vllm/v1/core/sched/scheduler.py` | edit | +58, -2 | No extra chunk for the tail checkpoint [PMU-D2]; no junction stop on follow-up turns [JX]; a live chunk cap that only tuning probes used, inert without `VP_CK_LIVE` [CK]. |
| `mbx_sched.py` | new | | The scheduler with the pacing policies (a port of the one in [qwen38-flash-coder](https://github.com/Alssndr0/qwen38-flash-coder)). |
| `mbx_sidecar.py` | new | | The worker side of layer-sliced prefill (same origin). It also tells the sync-free count which steps carry a slice [BCF]. |
| `vllm/vp_bcfree.py` | new | | The sync-free `torch.bincount` [BCF]. |
| `vllm/v1/worker/gpu/spec_decode/speculator.py` | edit | +11, -1 | Installs it when their draft-length controller is present and `VP_BCFREE` is set [BCF]; the controller's bookkeeping runs on the state stream [SS]. |

Plus one data file, `files/data/hot49152_mix.pt`, the draft vocabulary (a list of token ids), mounted read-only at
`/draftvocab/hot.pt` (`DRAFT_VOCAB` picks another list or none).

### Custom CUDA kernel

`files/kernels/pf-qsa` holds the source of the one kernel the prefill items load. `run.sh` builds it once in the image
(see [How the changes are applied](#how-the-changes-are-applied)) as `libpfqsa.so` and `libpfqsa_g4.so` (nvcc, loaded with
ctypes); nothing is downloaded for it. It is a fork of FlashInfer's cake QSA NVFP4 sparse-attention kernel (Apache-2.0; the original
is `src/cake_ecb46_kernel.orig.cu`) in which 2 or 4 adjacent prompt rows share each decoded K/V tile [QSA]. The fork is made
by exact text edits, so the decoding, scaling, masking, softmax and epilogue arithmetic is cake's own. The build was checked
against the one measured during tuning: identical GPU code, compared instruction by instruction.

### Exact prefill

Prompt reading on this box is mostly the routed experts, the hyper-connection chain, the linear-attention projections and the
sparse attention. These items speed up the middle and the last for prefill calls only (decode and verify steps keep their
kernels). Each one either gives the same bits or only changes the order of fp32 sums. All of them are on (`VP_PF`):

| Item | What it does | Outputs |
|---|---|---|
| `hcf`, `hcft` | The hyper-connection chain for calls of 1,024 rows or more: the combine writes no normalized copy, the down GEMM (Triton) rebuilds it in its prologue and applies the SiLU in its epilogue, and the up + gate mix rebuilds it again; `hcft` splits the down GEMM in column blocks with a launch table. | fp32 order of the down GEMM (Triton instead of cuBLAS) |
| `wf` | The weighted sum of the experts' rows runs inside the next hyper-connection combine, its only reader, instead of being written to memory and read back (`vp_prefill.py`). | bit-identical |
| `qsa4`, `qsalo` | Sparse attention for prompt rows: 4 adjacent rows per CTA over the union of their selected blocks (`pf-qsa`), from 512 rows (`qsalo`) instead of 4,096. | fp32 order of the attention sums |
| `det` | Sorts each prompt row's selected attention blocks before the attention, so the sums run in the same order every time. | fp32 order, now fixed |
| `gnz` | The linear attention's gated norm reads its gate input in place instead of from a contiguous copy. | bit-identical |

### Agent follow-up turns (reply reuse)

A coding agent sends the whole conversation again on every turn: the old prompt, the model's own reply (reasoning
and tool calls, token for token), then the new tool results. vLLM's prefix cache could reuse only the old prompt,
cut back to the last full 1,344-token page, so every turn recomputed the reply and up to a page of prompt. These
changes let the next turn start much later:

- **64-token hits** [PMU, PMU-D, PMU-D2]: hits end at the last 64-token boundary, for the target and for the drafter.
- **Reply reuse** [RR, RR2]: the linear-attention state is also written at the last 64-token boundary the reply
  reaches (into one of two spare pages per request, alternating), and published with the attention and drafter
  blocks when the request finishes, so the next turn's hit can extend over the reply. The page's earlier key at the
  old prompt's end is kept beside the new one [RRK], so a next turn that does not repeat the reply (a client that
  edits it, or a template that drops the reasoning after a new user message) still hits where it did before.
- **Drafter blocks of block-crossing replies** [XB-g3]: when a reply crosses a page boundary, the drafter's blocks
  below that point are cached too, so those turns hit as well. The block that holds the old prompt's end keeps its key
  there beside the new one [TKEY]: without it, a next turn that changes or retries such a reply finds no common entry
  and reads the whole prompt again (3.4 s instead of 0.1 s at 25,000 tokens).
- **One chunk per follow-up turn** [JX]: the scheduler no longer stops a short follow-up prompt at the old cache
  junction, which split it into two forward passes.

The reused states are the ones the serve computed while it generated those tokens. Computing them again in a
prefill would round differently, so a follow-up turn can differ from a recomputed one at rounding level; the gates
checked that this stays at the noise floor (see [Effect on outputs](#effect-on-outputs)).

### Compact sampling

Verifying the drafts and sampling the next token used to stream about 60 MB of fp32 arrays per step, one score for each of the
248,320 tokens in ten kernels. With top-k sampling only the best tokens can come out. So when every request of a batch is greedy or
has a top-k of at most 256 (the checkpoint's default is 20), the head hands over the tokens it scored exactly and nothing else
(`vp_compact.py`): the engine's own sampling and rejection kernels run on a narrow array whose columns are those tokens plus the
drafter's candidates, and the answer is mapped back to token ids. The random numbers of a column are those of its token, so a
request with a seed gets the tokens the full path would give. With one request, sampling takes 0.2 ms per step instead of 0.33.

A batch in which a request asks for logprobs, a grammar, a thinking budget, penalties or any other logits processing, or has no
top-k, takes the full path. Checked on 1,152 requests with the same logits, drafts and seeds (greedy, temperature 1 and 0.6, mixed),
where every accepted length, accepted token and next token equals the full path's, and inside a running server that computed both
paths from the same hidden states (public code prompts at temperature 1): 28,858 of 28,859 request steps give the same tokens. The one
other is what the head's low-rank screen can do ([Weights](#weights)).

### Copy drafts and confidence cutoff

The drafter proposes 7 tokens per step and the target verifies them together with the last token, 8 rows in all. Two
decisions are taken on the GPU between the two (`files/modules/vllm/vp_drafts.py`, about 20 microseconds per step):

**Copy drafts** (`VP_COPY_MIN`). Coding agents repeat text they have already seen: file contents, paths, code they are
editing. When the last 5 or more tokens of a request occurred earlier in its own prompt or output, the tokens that
followed them (longest match, then the most recent) are a second proposal. A long match is not enough to prefer it: on
code written from scratch the drafter often does better than a 7 to 10 token match. So the copy replaces the drafts only
when it is expected to have at least 0.3 more tokens accepted. The expectation comes from two small logistic models
fitted on randomised steps of agent sessions and of text written from scratch; they read the match length and the
drafter's own scores, along the copy's tokens and along the drafter's best path. Nothing is kept across requests.

**Confidence cutoff** (`VP_CUT_TAU`). Every verified row brings its own experts to read from memory, about 0.75 ms per
row with one request. A third small model predicts from the drafter's probabilities how likely each draft is to be
reached and accepted, and the drafts from the first one below the threshold are withdrawn: their rows are marked as
padding, so the expert kernels skip them. Shapes and CUDA graphs stay the same, and every request of a batch gets its
own cut, copies included.

Measured against the same recipe without them, boots alternated:

| Measure | Off | On (shipped) |
|---|---|---|
| Recorded agent turns, one at a time: time per decode step | 26.4 ms | 23.8 ms |
| The same turns: tokens per decode step | 2.91 | 3.03 |
| The same turns: time per token | 9.09 ms | 7.84 ms (-13.8 %, 90 % interval -15.9 to -11.7) |
| Five whole agent sessions: generation speed | 118 tok/s | 128 tok/s |
| Five whole agent sessions: time the agent waited | 171 s | 154 s |
| Speed card, code, total at 1, 2, 4, 8, 12 requests | 260, 385, 485, 695, 840 tok/s | 242, 380, 512, 777, 896 tok/s |
| Speed card, prose, total at 1, 2, 4, 8, 12 requests | 130, 203, 314, 496, 622 tok/s | 143, 216, 325, 495, 629 tok/s |

The agent turns are 222 contexts from sessions that were not used to fit the models, at temperature 1. Each column is
the mean of two boots. Code with a single request reads 7 % lower on the card's one short prompt, where the same boot
varies by more than that from run to run; on 70 other prompts that ask for code from scratch, one at a time, there is
no measurable difference (time per token -0.9 %, 90 % interval -2.5 to +0.6).

Set `VP_COPY_MIN=0` and `VP_CUT_TAU=0` to turn them off (then also restore `MBX_DEPTH_DEMOTE=8,4` and
`MBX_DEPTH_CEIL=[4 -> 6, 8 -> 5]`).

### Draft distribution

At a temperature above 0 the drafter draws its tokens too, and a draft is most often accepted when it is drawn from a distribution
close to the target's. Two settings bring it closer. The drafter's candidate head scores each token by itself and as the
successor of the draft before it; the second score counts 85 % (`VP_DRAFT_PAIR`). And the drafts come from the smallest set of
tokens that holds 92 % of the probability (`VP_DRAFT_TOP_P`): the target samples with a top-p too, so it would never accept
most of the rest. Both values were picked on public code prompts by an exact estimate of the accepted length, and then measured on
288 such prompts at temperature 1, 8 at a time, two boots each: 2.0 % more tokens per step (95 % interval 0.9 to 2.9), 1.6 % more
tokens per second. Greedy requests keep the drafter's own scores: there the best single guess counts, and the full pair score
guesses better.

## Prefill pacing: layer-sliced prefill (on by default)

Without pacing, a new request's prompt is prefilled in one go and every other stream stops decoding until it is done:
in our tests 0.8 to 2.7 seconds for prompts of 3,000 to 40,000 new tokens, and longer for longer prompts. This recipe
ships layer-sliced prefill on (`files/mbx-smooth.json`):

```json
{"mode":"slice","gap_ms":220,"gap_ms_busy":260,"gap_ms_late":320,"late_s":4,"idle_ms":600,"min_tokens":17,"la":0.81,"lb":0.00445}
```

A prompt that arrives while others decode is prefilled a slice of layers at a time between their decode steps, each
slice sized to keep the gap between their tokens near 220 ms (260 ms when more requests wait behind it, 320 ms once
the newcomer has waited 4 s). The prompt runs through every layer exactly once with the same kernels; only the order
of steps changes. Prompts of 16 new tokens or fewer, and any prompt when nothing else is decoding, prefill as before,
so a single user never sees it.

To turn it off, write `{"mode":"off"}` into `cache/mbx-smooth.json` while the serve runs: it takes effect at once,
and `mbx_sched.SmoothScheduler` then schedules exactly like vLLM's async scheduler. `run.sh` copies
`files/mbx-smooth.json` into `cache/` only when `cache/` has none, so an edited copy survives restarts. (A `cache/`
left by an earlier version of this recipe holds that version's `{"mode":"off"}`: delete `cache/mbx-smooth.json` once
to get the new default.)

What it does, measured on this recipe with four coding agents replaying recorded sessions at once (means of four runs
with it on and two with it off, sync-free count on in both):

| Measure | Off | On (shipped) |
|---|---|---|
| Decoding time lost to the part of each text gap over 250 ms | 5.8 % | 0.9 % |
| Gap between tokens, 99th percentile | 586 ms | 253 ms |
| Time to first token, median | 0.47 s | 0.54 s |
| Total output, all four agents | 174.5 tok/s | 170.2 tok/s (-2.5 %) |

The total-output difference is inside the spread between identical runs (2 to 4 %: the agents write different
amounts of text each time, and runs that write more read higher). Adjusted for the amount of text, it is about -1 %.

With three streams decoding and one more request arriving with 3,000 to 40,000 new prompt tokens, the engine paused
the others for 0.8 to 2.7 s with pacing off and for 0.19 to 0.30 s with it on (off measured without the sync-free
count). The trade is the newcomer's own first token: 21 to 34 % later (a 40,000-token prompt: 6.4 s off, 7.9 s on).
Turn it off if one user at a time sends long prompts while background jobs decode and you would rather have the first
token sooner.

## Effect on outputs

**Same numbers, different place or order** (checked bitwise or by identical tokens): the replay record's new buffer
(same floats from the same kernels, only the address changes); the sync-free count [BCF] (the same counts, so their
controller picks the same draft lengths); the fused hyper-connection kernel (bitwise equal to the
unfused path at every launch tested); the INT8 launch tables (the same INT8 values, other tiles); commit in verify
[CV1] and the verify loop [GV4] (bitwise equal to the previous kernels, checked over a 60-step simulation with
requests joining, finishing and skipping steps); the fused up projection and gate mix of the hyper-connection chain
[HD1b] (bitwise equal at every row count from 1 to 128); the experts' activation inside their first product [GLU] and
their weighted sum inside the combine (`wf`) (bitwise equal); the state bookkeeping on its own stream [SS] and the shared
batch metadata [GM] (the same kernels on the same inputs); compact sampling [CL] (the same tokens from the same scores, see
[Compact sampling](#compact-sampling)); layer-sliced prefill (greedy outputs with forced slicing
diverge from the unsliced serve no earlier than two unsliced runs diverge from each other: this vLLM build is not
run-to-run deterministic).

**Same math, other rounding:** RecoverSSM replay verification (`--use-replayssm`) recomputes the linear-attention
state of the accepted tokens from its fp32 record instead of keeping one stored state per drafted position. On its
own, its next-token drift against the model card's settings was 0.0220 per token (their recipe 0.0217; two boots of
the model card's settings 0.0220). The hyper-connection down projection split along K [HD1b] adds its fp32 partial
sums in another fixed order: its output differs from the previous path by 2 to 4 x 10^-4 (relative RMS), an order
below either path's own error against an fp64 reference (about 2 x 10^-3).

**Prompt reading** (`VP_PF`): each item gives the same bits as the path it replaces or adds fp32 sums in another
order (the Outputs column of [Exact prefill](#exact-prefill)); `det` fixes the order of the sparse-attention sums.

**Cache reuse** (64-token hits, reply reuse, the drafter blocks of crossing replies, one chunk per turn): a hit
reuses states the serve computed itself, so a reused turn differs from a recomputed one only by where the
computation was split, as with any prefix-cache hit. Measured at the reuse points against a cold recomputation,
a hit inside the reply is as close to cold as an ordinary 64-token prompt hit at the same point (mean KL over the
first 50 tokens 0.087 against 0.088, top-1 agreement 82.2 % against 83.1 %), and repeated hits at the same point
agree with each other (within 10^-6 KL, checked with the ties of the sparse-attention top-k broken in a fixed order).
After a reply that crossed a page, the old prompt's end reads as it does after a one-token reply: 10.9 of 641 rows differ at
all, against 10.7 between plain repeats, by at most 0.00024 in log-probability in both, with the same top token everywhere.
Follow-up forwards shorter than 512 rows are not bit-reproducible run to run on this stack, with
or without reuse (their sparse-attention sums are not sorted).

**Draft side; the target's distribution stays exact:** the 5-bit drafter layers, the drafter's attention on the Triton
kernel, the pruned draft vocabulary, the draft distribution, the copy drafts and the confidence cutoff change only what is proposed. Every
drafted token is still accepted or rejected against the target's own distribution. A copy is a fixed proposal, and the
choice between copy and drafts never looks at the drafts that were drawn; a draft is withdrawn on the distributions up
to its own position and the drafts before it, never on the draft itself, and the engine then draws that position from
the full target. Checked by sampling on this recipe as it ships: of 16,794 tokens drawn with speculation at temperature 1, none
falls outside top-k and top-p, and they come out in the proportions of the probabilities the server reports (chi-square p 0.60).

**Changes the target's numerics:** this recipe's weight files (`VP_WEIGHTS`) and the INT8 hyper-connection copies
(`VP_W8_HC`). Measured against Qwen's own FP8 checkpoint on the stock image, teacher-forced on 181,160 positions of 153
documents (public code and prose, chat replies, the ends of seven recorded coding-agent sessions):

| Weights, on this recipe | KL per token | Same top token |
|---|---|---|
| This recipe's (as shipped) | 0.0640 | 93.5 % |
| The NVFP4 checkpoint's own (dense layers in BF16, NVFP4 experts) | 0.0655, second boot 0.0647 | 93.5 % |

Two boots of the same weights differ by 0.0194 on this measure (the engine is not run-to-run deterministic when requests
share batches). On 542 coding problems with unit tests (HumanEval+ and MBPP+, temperature 0, thinking off) this recipe solves 441, the
checkpoint's own weights 438 and 444 in two boots.

