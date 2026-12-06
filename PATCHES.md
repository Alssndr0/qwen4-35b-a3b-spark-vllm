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
container before every boot. The diffs have no context lines (the file they apply to is pinned by its sha256): they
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
| `VP_DRAFT_HOT` | `/draftvocab/hot49152_mix.pt` | The drafter scores only these 49,152 of the 248,320 tokens, with an NVFP4 copy of those rows of the head, and maps its candidates back to target ids [VP5h]. |
| `VP_PFC` | 1 | Moves RecoverSSM's fp32 replay record off the KV cache page into its own buffer, so the page is back to 1,344 tokens and prefix-cache hits land on a 1,344-token grid instead of 2,688 [VP-PFC]. |
| `VP_HCMIX` | `512,32,256,32,4,3` | Their fused hyper-connection "up projection + gate mix" Triton kernel, which their image runs only on other GPUs, also runs on the GB10 for batches of 512 tokens or more, with a launch tuned on this GPU [HM1]. |
| `MBX_SIDECAR` | 1 | The worker side of layer-sliced prefill (below). |
| `MBX_SMOOTH_FILE` | `/cache/mbx-smooth.json` | The pacing policy file. The serve re-reads it when it changes. `run.sh` copies `files/mbx-smooth.json` there when `cache/` has none. |

## Engine files

Relative to the image's `dist-packages`. Lines added and removed by our diff, not counting the notice line.

| File | Kind | Lines | What changes |
|---|---|---|---|
| `vllm/campaign_vp_w8.py` | new | | The INT8 conversion at load (dense, head, hyper-connections, drafter) and the routing of calls to the INT8 kernels by row count. |
| `vllm/campaign_w8_gemv.py` | new | | The INT8 W8A16 Triton GEMV and GEMM, with launch tables measured on the GB10 for every INT8 shape at 1 to 128 rows [KT2, KT3]. |
| `vllm/campaign_hc_chain.py` | new | | The two hyper-connection chain kernels and their launch table [HD1b]. |
| `vllm/v1/worker/gpu/model_runner.py` | edit | +5 | Calls the INT8 conversion once the drafter has loaded. |
| `vllm/campaign_vp_hot.py` | new | | Builds the 49,152-row NVFP4 draft head. |
| `vllm/v1/worker/gpu/spec_decode/dflash/utils.py` | edit | +5 | Calls it after their head copy. |
| `vllm/model_executor/models/qwen3_dflash2.py` | edit | +7 | The drafter's candidate step uses the pruned head and maps ids back. |
| `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | edit | +60, -3 | The replay record in a per-layer buffer indexed by batch row [VP-PFC], kept in two copies that alternate between steps, plus the table of pending folds [CV1]. |
| `vllm/model_executor/layers/mamba/gdn/recoverssm_gdn.py` | edit | +454, -71 | The verify and commit kernels address that buffer by row [VP-PFC]; the commit defers in-block states and the verify folds them in first [CV1]; the verify's token loop loads ahead and stops at the window [GV4]. |
| `vllm/v1/attention/backends/gdn_recoverssm.py` | edit | +5, -1 | Passes the speculative rows to the layers [CV1]. |
| `vllm/v1/worker/gpu/model_states/recoverssm.py` | edit | +73 | Tracks each request's previous batch row, folds in the pending tokens of requests that skip a step, finish or are preempted, and switches the record copy after each step [CV1]. |
| `vllm/v1/worker/gpu/model_states/mamba_hybrid.py` | edit | +8, -1 | Hands those calls to the RecoverSSM state [CV1]. |
| `vllm/v1/attention/ops/triton_unified_attention.py` | edit | +103, -3 | The `VP_DA1B` launch table for the drafter's attention [DA1b]. |
| `vllm/models/qwen4_exp/nvidia/model.py` | edit | +136, -3 | The page layout without the record [VP-PFC], and the layer-sliced prefill hook [VP-SL]. |
| `vllm/models/qwen4_exp/nvidia/hyperconnection.py` | edit | +40 | The fused up + gate mix on sm12x from `VP_HCMIX` [HM1]. |
| `mbx_sched.py` | new | | The scheduler with the pacing policies (a port of the one in [qwen38-flash-coder](https://github.com/Alssndr0/qwen38-flash-coder)). |
| `mbx_sidecar.py` | new | | The worker side of layer-sliced prefill (same origin). It also tells the sync-free count which steps carry a slice [BCF]. |
| `vllm/vp_bcfree.py` | new | | The sync-free `torch.bincount` [BCF]. |
| `vllm/v1/worker/gpu/spec_decode/speculator.py` | edit | +4 | Installs it when their draft-length controller is present and `VP_BCFREE` is set [BCF]. |

Plus one data file, `files/data/hot49152_mix.pt`, the draft vocabulary (a list of token ids), mounted read-only at
`/draftvocab/hot49152_mix.pt`. It is the same file as in the SGLang recipe.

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

**Draft side; the target's distribution stays exact:** the INT8 drafter layers, the drafter's attention on the Triton
kernel and the pruned draft vocabulary change only what is proposed. Every drafted token is still accepted or rejected
against the target's own distribution.

**Changes the target's numerics:** the INT8 weights (`VP_W8_DENSE`, `VP_W8_LMHEAD`, `VP_W8_HC`). The whole stack's
next-token drift and task scores are in the README, [Quality](README.md#quality).
