# What is changed

Every change this recipe makes to the myllmbox vLLM recipe for Qwen4-35B-A3B on a DGX Spark: the launch flags and
environment switches `run.sh` adds, the engine files it changes at startup, the pacing policy file, and what each
change does to the model's outputs. The short tags in brackets (VP2, KT3...) are the names the changes had during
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

Three CUDA kernels of this recipe ship as source in `files/kernels/` ([Custom CUDA kernels](#custom-cuda-kernels)).
On the first run, `run.sh` builds them inside the pinned image with its own compiler (no GPU needed, a few minutes)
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
| `VP_W8_DENSE` | a regex (see `run.sh`) | Target linears whose names match get per-output-row INT8 weights with BF16 activations at load: the linear-attention `in_proj_qkvz` and `out_proj`, the full-attention `qkv_proj` and `o_proj`, the shared-expert MLP, the per-layer-embedding `kv_proj` and the sparse-attention indexer projection; never the vision tower or MTP. Scale per row = absmax / 127 in fp32, codes round(w / scale). Served by our Triton GEMV (up to 16 rows) and GEMM [VP2]. |
| `VP_W8_LMHEAD` | 1 | The target LM head becomes per-row INT8 too. The drafter's NVFP4 head copy (theirs) is made from the BF16 head first, so the drafter is unchanged [VP2]. |
| `VP_W8_HC` | 1 | Per-row INT8 copies of the hyper-connection projections, kept next to the BF16 weights [VP3b]. |
| `VP_W8_HC_MAXM` | 128 | The INT8 hyper-connection copies serve calls of up to 128 rows: decode and verify up to 16 requests. Prefill keeps the BF16 path [KT3]. |
| `VP_W8_DRAFT` | a regex | The drafter's input projection (`fc`), MLP and attention projections (21 linears) get INT8 copies [VP-DL, DM2]. |
| `VP_W8_DRAFT_MAXM` | 128 | The drafter uses them for calls of up to 128 rows, so for drafting at every batch size this recipe serves; its prefill keeps BF16 [VP-DL, DM1]. |
| `VP_W8_MID_EXTRA` | a table (see `run.sh`) | Launches measured on the GB10 for four INT8 shapes that ran on default launches at 17 to 64 rows: the final hyper-connection mixer and the drafter's `o_proj`, `down_proj` and `qkv_proj` [FM1, DT1]. |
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
| `VP_PF` | 16 items (see `run.sh`) | The exact prefill items, listed in [Exact prefill](#exact-prefill). `VP_PF_LIVE` is empty: no live switch file. |
| `VP_PF_DOWN`, `VP_PF_MIX`, `VP_PF_DET_BR`, `VP_PF_DET_WARPS`, `VP_PF_HCF2_MINM`, `VP_PF_CV4_T`, `VP_PF_HG2`, `VP_PF_HG2_MINR`, `VP_PF_HG2T`, `VP_PF_QSA_LO`, `PF_QSA_MIN_ROWS` | tables and thresholds | Launches and row thresholds for those items, measured on the GB10. Each is documented at the top of `files/modules/vllm/campaign_pf.py`. |
| `VP_W8_PF` | 1 | Launches of the INT8 GEMM tuned for prefill chunks (more than 128 rows). Same INT8 values and the same single rounding, so bit-identical outputs [W8PF]. |
| `VP_PF_SILU_SO`, `VP_PF_SKE_SO`, `PF_QSA_SO`, `PF_QSA_SO_G4`, `VP_PF_QSA_DIR` | paths under `/pfk` | The custom kernels `run.sh` builds ([Custom CUDA kernels](#custom-cuda-kernels)). |
| `HUMMING_CACHE_DIR` | `/cache/humming` | Where the humming library in the image keeps the kernels it compiles for the HUMD item. |
| `--prefix-match-unit` | 64 | Prefix-cache hits can end at any 64-token boundary inside the 1,344-token page instead of only at page ends (the image's fine-grained hits) [PMU]. |
| `VP_PMU_DFLASH` | 1 | The drafter's KV gets the same 64-token hits; its cache manager otherwise stops at page ends, which made the target's finer hit useless [PMU-D]. |
| `VP_PMU_NOSPLIT` | 1 | The 64-token checkpoint at a prompt's tail is kept only when the chunk being computed contains it; the scheduler never adds a chunk for it [PMU-D2]. |
| `VP_RR`, `VP_RR_MAXLEN`, `VP_RR_SPARES` | 1, 300000, 2 | Reply reuse ([Agent follow-up turns](#agent-follow-up-turns-reply-reuse)) [RR, RR2]. |
| `VP_JX` | 1 | A follow-up turn's prompt is computed as one chunk instead of being stopped at the old cache junction [JX]. |
| `VP_XB` | 1 | The drafter's blocks of a reply that crossed a page boundary are cached too [XB-g3]. |
| `VP_COPY_MIN` | 5 | Copy drafts: when at least this many last tokens of a request occurred earlier in its own prompt or output, what followed them may be verified instead of the drafter's drafts ([Copy drafts and confidence cutoff](#copy-drafts-and-confidence-cutoff)) [CD]. |
| `VP_CUT_TAU` | `0.09,4:0.15` | Confidence cutoff: drafts whose predicted chance of being reached and accepted is below 0.09 (0.15 from 4 running requests) are not verified [CC]. |
| `MBX_DFLASH_DRAFT_SCALE` | 1.15 | The image's knob (theirs 1.0): the drafter's scores are multiplied by 1.15 before its drafts are drawn. Sharper drafts: more of them are accepted per step on code (+2 to +3 % tokens per second on public code prompts kept out of the tuning). The drafter only proposes; the target verifies every token, so outputs keep the target's distribution [DS]. |
| `MBX_DEPTH_DEMOTE`, `MBX_DEPTH_CEIL` | `0,0`, `[4 -> 7, 8 -> 7]` | Theirs are `8,4` and `[4 -> 6, 8 -> 5]`. Their draft-length controller no longer shortens the blocks: it would count withdrawn drafts as rejections, and the cutoff decides per request and per step instead [CC]. |
| `--enable-scale-out` | | Registers vLLM's token-in route `/inference/v1/generate`, which our cache probes used during tuning. Serving through `/v1` is unchanged. |

## Engine files

Relative to the image's `dist-packages`. Lines added and removed by our diff, not counting the notice line.

| File | Kind | Lines | What changes |
|---|---|---|---|
| `vllm/campaign_vp_w8.py` | new | | The INT8 conversion at load (dense, head, hyper-connections, drafter) and the routing of calls to the INT8 kernels by row count. |
| `vllm/campaign_w8_gemv.py` | new | | The INT8 W8A16 Triton GEMV and GEMM, with launch tables measured on the GB10 for every INT8 shape at 1 to 128 rows [KT2, KT3] and for prefill chunks [W8PF]. |
| `vllm/campaign_hc_chain.py` | new | | The two hyper-connection chain kernels and their launch table [HD1b]. |
| `vllm/campaign_pf.py` | new | | The exact prefill items ([Exact prefill](#exact-prefill)): their Triton kernels, the hooks into the MoE, hyper-connection and sparse-attention paths, and the loading of the custom kernels. |
| `vllm/campaign_pf_gdn.py` | new | | The GDN in-projection GEMM with the causal convolution in its epilogue [CV, CV4]. |
| `vllm/campaign_humd.py` | new | | The routed experts' down projection on the image's humming kernel, with Marlin's epilogue rebuilt around it [HUMD, HG2]. |
| `vllm/vp_rr.py` | new | | Reply reuse: where a reply's state is written and when it is published [RR]. |
| `vllm/v1/worker/gpu/model_runner.py` | edit | +36, -1 | Calls the INT8 conversion once the drafter has loaded, installs the prefill items and the CuTeDSL disk cache [ST1], and calls the draft policy: after the drafter, and around the forward for withdrawn rows [CD, CC]. |
| `vllm/vp_cutedsl_cache.py` | new | | The CuTeDSL disk cache [ST1]: a port of `kernels/cutedsl_disk_cache.py` from [sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark) (MIT, notice kept in the file), switched on by `VP_CUTE_CACHE`. |
| `vllm/vp_drafts.py` | new | | Copy drafts and the confidence cutoff: the match search, the fitted rule, the cut, and the stand-ins for withdrawn rows [CD, CC]. |
| `vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py` | edit | +5 | Keeps the drafter's whole candidate score table of the last step, which the copy rule reads [CD]. |
| `vllm/campaign_vp_hot.py` | new | | Builds the 49,152-row NVFP4 draft head. |
| `vllm/v1/worker/gpu/spec_decode/dflash/utils.py` | edit | +5 | Calls it after their head copy. |
| `vllm/model_executor/models/qwen3_dflash2.py` | edit | +7 | The drafter's candidate step uses the pruned head and maps ids back. |
| `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | edit | +184, -4 | The replay record in a per-layer buffer indexed by batch row [VP-PFC], kept in two copies that alternate between steps, plus the table of pending folds [CV1]; the prefill path through the fused convolution GEMM [CV]. |
| `vllm/model_executor/layers/mamba/gdn/recoverssm_gdn.py` | edit | +485, -71 | The verify and commit kernels address that buffer by row [VP-PFC]; the commit defers in-block states and the verify folds them in first [CV1]; the verify's token loop loads ahead and stops at the window [GV4]; the commit also writes the state at the reply's 64-token point into a spare page [RR]. |
| `vllm/v1/attention/backends/gdn_recoverssm.py` | edit | +5, -1 | Passes the speculative rows to the layers [CV1]. |
| `vllm/v1/attention/backends/ple_recoverssm.py` | edit | +12 | The same 64-token point for the per-layer-embedding layer's convolution window [RR]. |
| `vllm/v1/worker/gpu/model_states/recoverssm.py` | edit | +73 | Tracks each request's previous batch row, folds in the pending tokens of requests that skip a step, finish or are preempted, and switches the record copy after each step [CV1]. |
| `vllm/v1/worker/gpu/model_states/mamba_hybrid.py` | edit | +8, -1 | Hands those calls to the RecoverSSM state [CV1]. |
| `vllm/v1/attention/ops/triton_unified_attention.py` | edit | +103, -3 | The `VP_DA1B` launch table for the drafter's attention [DA1b]. |
| `vllm/models/qwen4_exp/nvidia/model.py` | edit | +207, -4 | The page layout without the record [VP-PFC], the layer-sliced prefill hook [VP-SL], and the prefill hooks of the exact items. |
| `vllm/models/qwen4_exp/nvidia/hyperconnection.py` | edit | +55 | The fused up + gate mix on sm12x from `VP_HCMIX` [HM1]; prefill rows take the chain of [HCF]. |
| `vllm/v1/core/single_type_kv_cache_manager.py` | edit | +334, -3 | 64-token hits for the drafter [PMU-D]; the spare state pages and the publication of a reply's 64-token point [RR, RR2]; the drafter blocks of block-crossing replies [XB-g3]. |
| `vllm/v1/core/sched/scheduler.py` | edit | +58, -2 | No extra chunk for the tail checkpoint [PMU-D2]; no junction stop on follow-up turns [JX]; a live chunk cap that only tuning probes used, inert without `VP_CK_LIVE` [CK]. |
| `mbx_sched.py` | new | | The scheduler with the pacing policies (a port of the one in [qwen38-flash-coder](https://github.com/Alssndr0/qwen38-flash-coder)). |
| `mbx_sidecar.py` | new | | The worker side of layer-sliced prefill (same origin). It also tells the sync-free count which steps carry a slice [BCF]. |
| `vllm/vp_bcfree.py` | new | | The sync-free `torch.bincount` [BCF]. |
| `vllm/v1/worker/gpu/spec_decode/speculator.py` | edit | +4 | Installs it when their draft-length controller is present and `VP_BCFREE` is set [BCF]. |

Plus one data file, `files/data/hot49152_mix.pt`, the draft vocabulary (a list of token ids), mounted read-only at
`/draftvocab/hot.pt` (`DRAFT_VOCAB` picks another list or none).

### Custom CUDA kernels

`files/kernels/` holds the source of three kernels the prefill items load. `run.sh` builds them once in the image
(see [How the changes are applied](#how-the-changes-are-applied)); nothing is downloaded for them.

| Directory | Built as | What it is |
|---|---|---|
| `pf-silu` | `pf_marlin.so` (torch extension) | vLLM's Marlin MoE kernel (Apache-2.0) with SiLU-and-mul fused into the epilogue of the routed experts' first GEMM, plus a small kernel for the stream-K tail rows. Same grid, tiles, K split and fp32 reduction as Marlin, and the same SiLU instruction sequence as vLLM's `silu_and_mul`, so bit-identical outputs [SILU]. The vLLM headers it needs are vendored unchanged from vLLM `a24668bd`. |
| `pf-silu2` | `pf_marlin2.so` | The same, plus a narrower launch for calls of 8,192 rows or more that reproduces the wide launch's stream-K split, so every output sums the same partials in the same order [SKE]. |
| `pf-qsa` | `libpfqsa.so`, `libpfqsa_g4.so` (nvcc, loaded with ctypes) | A fork of FlashInfer's cake QSA NVFP4 sparse-attention kernel (Apache-2.0; the original is `src/cake_ecb46_kernel.orig.cu`) in which 2 or 4 adjacent prompt rows share each decoded K/V tile [QSA]. The fork is made by exact text edits, so the decoding, scaling, masking, softmax and epilogue arithmetic is cake's own. |

The builds were checked against the ones measured during tuning: every library carries identical GPU code, compared
instruction by instruction. The files themselves differ only in the temporary names nvcc writes into them (and, for
the QSA sources, the two-line notice at the top).

### Exact prefill

Prompt reading on this box is mostly the routed experts, the hyper-connection chain, the GDN projections and the
sparse attention. These items speed those up for prefill calls only (decode and verify steps keep their kernels).
Each one either gives the same bits or only changes the order of fp32 sums. All of them are on (`VP_PF`):

| Item | What it does | Outputs |
|---|---|---|
| `dpack` | Packs each expert's rows in ascending order with a counting sort, instead of the stock packing whose atomic slot claims put rows in a different order on every call. Routed expert outputs become reproducible run to run. | one of the orders stock produces |
| `silu`, `ske` | The routed experts' first GEMM and SiLU-and-mul in one Marlin launch, and a narrower launch for large calls (`pf-silu`, `pf-silu2`). | bit-identical |
| `humd`, `wf`, `hg2`, `hg2t` | The routed experts' down projection runs on the humming GEMM in the image (one block per output tile over the whole K), with Marlin's epilogue (top-k weight, scale, sum) rebuilt op for op in a Triton kernel; `wf` folds that sum into the next hyper-connection kernel; `hg2` and `hg2t` pick humming's tile configs by row count. Needs a humming-format copy of the expert down weights: about 5.6 GiB more memory. | fp32 order of the GEMM's K loop |
| `hcf`, `hcft` | The hyper-connection chain for calls of 3,072 rows or more: the combine writes no normalized copy, the down GEMM (Triton) rebuilds it in its prologue and applies the SiLU in its epilogue, and the up + gate mix rebuilds it again; `hcft` splits the down GEMM in column blocks with a launch table. | fp32 order of the down GEMM (Triton instead of cuBLAS) |
| `qsa4`, `qsalo` | Sparse attention for prompt rows: 4 adjacent rows per CTA over the union of their selected blocks (`pf-qsa`), from 512 rows (`qsalo`) instead of 4,096. | fp32 order of the attention sums |
| `det` | Sorts each prompt row's selected attention blocks before the attention, so the sums run in the same order every time. | fp32 order, now fixed |
| `cv`, `cv4` | The GDN causal convolution, SiLU and the small per-token preparation fused into the epilogue of the GDN in-projection GEMM, with a restructured epilogue and two launches from 2,048 rows. | bit-identical |
| `gnz` | The GDN gated norm reads its gate input in place instead of from a contiguous copy. | bit-identical |
| `w8pf` | Prefill launches of the INT8 GEMM (`VP_W8_PF`). | bit-identical |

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
  below that point are cached too, so those turns hit as well.
- **One chunk per follow-up turn** [JX]: the scheduler no longer stops a short follow-up prompt at the old cache
  junction, which split it into two forward passes.

The reused states are the ones the serve computed while it generated those tokens. Computing them again in a
prefill would round differently, so a follow-up turn can differ from a recomputed one at rounding level; the gates
checked that this stays at the noise floor (see [Effect on outputs](#effect-on-outputs)).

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
[HD1b] (bitwise equal at every row count from 1 to 128); layer-sliced prefill (greedy outputs with forced slicing
diverge from the unsliced serve no earlier than two unsliced runs diverge from each other: this vLLM build is not
run-to-run deterministic).

**Same math, other rounding:** RecoverSSM replay verification (`--use-replayssm`) recomputes the linear-attention
state of the accepted tokens from its fp32 record instead of keeping one stored state per drafted position. On its
own, its next-token drift against the model card's settings was 0.0220 per token (their recipe 0.0217; two boots of
the model card's settings 0.0220). The hyper-connection down projection split along K [HD1b] adds its fp32 partial
sums in another fixed order: its output differs from the previous path by 2 to 4 x 10^-4 (relative RMS), an order
below either path's own error against an fp64 reference (about 2 x 10^-3).

**Prompt reading** (`VP_PF`): each item gives the same bits as the path it replaces or adds fp32 sums in another
order (the Outputs column of [Exact prefill](#exact-prefill)), and with `det` and `dpack` prompt reading is
deterministic run to run. The whole stack against the previous version of this recipe: KL 0.0205 per token, top-1
agreement 95.2 % (teacher-forced, 10,048 positions).

**Cache reuse** (64-token hits, reply reuse, the drafter blocks of crossing replies, one chunk per turn): a hit
reuses states the serve computed itself, so a reused turn differs from a recomputed one only by where the
computation was split, as with any prefix-cache hit. Measured at the reuse points against a cold recomputation,
a hit inside the reply is as close to cold as an ordinary 64-token prompt hit at the same point (mean KL over the
first 50 tokens 0.087 against 0.088, top-1 agreement 82.2 % against 83.1 %), and repeated hits at the same point
give the same bits. Follow-up forwards shorter than 512 rows are not bit-reproducible run to run on this stack, with
or without reuse (their sparse-attention sums are not sorted).

**Draft side; the target's distribution stays exact:** the INT8 drafter layers, the drafter's attention on the Triton
kernel, the pruned draft vocabulary, the copy drafts and the confidence cutoff change only what is proposed. Every
drafted token is still accepted or rejected against the target's own distribution. A copy is a fixed proposal, and the
choice between copy and drafts never looks at the drafts that were drawn; a draft is withdrawn on the distributions up
to its own position and the drafts before it, never on the draft itself, and the engine then draws that position from
the full target. Checked by sampling, both on against both off in one boot (8 prompts, 600 samples of 8 tokens each): no
difference at any position, alone or given the tokens before it (smallest corrected p 0.83), while a deliberate change
of top-p to 0.9 is caught.

**Changes the target's numerics:** the INT8 weights (`VP_W8_DENSE`, `VP_W8_LMHEAD`, `VP_W8_HC`). The whole stack's
next-token drift is in the README, [Quality](README.md#quality).
