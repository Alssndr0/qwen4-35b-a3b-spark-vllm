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
hold our added lines and the few original lines we replace. Every changed file starts with a one-line notice naming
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
| `VP_W8_DRAFT` | a regex | The drafter's MLP and attention projections (20 linears) get INT8 copies [VP-DL]. |
| `VP_W8_DRAFT_MAXM` | 16 | The drafter uses them for calls of up to 16 rows; its prefill keeps BF16 [VP-DL]. |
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
| `vllm/v1/worker/gpu/model_runner.py` | edit | +5 | Calls the INT8 conversion once the drafter has loaded. |
| `vllm/campaign_vp_hot.py` | new | | Builds the 49,152-row NVFP4 draft head. |
| `vllm/v1/worker/gpu/spec_decode/dflash/utils.py` | edit | +5 | Calls it after their head copy. |
| `vllm/model_executor/models/qwen3_dflash2.py` | edit | +7 | The drafter's candidate step uses the pruned head and maps ids back. |
| `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | edit | +35, -3 | The replay record in a per-layer buffer indexed by batch row [VP-PFC]. |
| `vllm/model_executor/layers/mamba/gdn/recoverssm_gdn.py` | edit | +60, -8 | The verify and commit kernels address that buffer by row [VP-PFC]. |
| `vllm/models/qwen4_exp/nvidia/model.py` | edit | +136, -3 | The page layout without the record [VP-PFC], and the layer-sliced prefill hook [VP-SL]. |
| `vllm/models/qwen4_exp/nvidia/hyperconnection.py` | edit | +40 | The fused up + gate mix on sm12x from `VP_HCMIX` [HM1]. |
| `mbx_sched.py` | new | | The scheduler with the pacing policies (a port of the one in [qwen38-flash-coder](https://github.com/Alssndr0/qwen38-flash-coder)). |
| `mbx_sidecar.py` | new | | The worker side of layer-sliced prefill (same origin). |

Plus one data file, `files/data/hot49152_mix.pt`, the draft vocabulary (a list of token ids), mounted read-only at
`/draftvocab/hot49152_mix.pt`. It is the same file as in the SGLang recipe.

## Prefill pacing: layer-sliced prefill (off by default)

Without pacing, a new request's prompt is prefilled in one go and every other stream stops decoding until it is done:
2.7 to 12 seconds for agent-sized prompts. `run.sh` ships the policy off (`files/mbx-smooth.json` is
`{"mode":"off"}`), and with it off `mbx_sched.SmoothScheduler` schedules exactly like vLLM's async scheduler. All the
speed and quality numbers in the README were measured that way.

The policy below turns layer-sliced prefill on. A prompt that arrives while others decode is then prefilled a slice of
layers at a time between their decode steps, each slice sized to keep the gap between their tokens near 220 ms (260 ms
when more requests wait behind it, 320 ms once the newcomer has waited 4 s). The prompt runs through every layer
exactly once with the same kernels; only the order of steps changes. Prompts of 16 new tokens or fewer, and any prompt
when nothing else is decoding, prefill as before.

```json
{"mode":"slice","gap_ms":220,"gap_ms_busy":260,"gap_ms_late":320,"late_s":4,"idle_ms":600,"min_tokens":17,"la":0.81,"lb":0.00445}
```

Write it into `cache/mbx-smooth.json` while the serve runs and it takes effect at once; `{"mode":"off"}` turns it
back off. `run.sh` copies `files/mbx-smooth.json` into `cache/` only when `cache/` has none, so an edited copy survives
restarts.

What it does, measured on this recipe with four coding agents replaying recorded sessions at once (same boot, one run
each):

| Measure | Off | Sliced |
|---|---|---|
| Decoding time lost to the part of each text gap over 250 ms | 7.74 % | 0.50 % |
| Gap between tokens, 99th percentile | 682 ms | 234 ms |
| Time to first token, median | 0.47 s | 0.55 s |
| Total output, all four agents | 171.7 tok/s | 166.5 tok/s (-3 %) |

So streams keep flowing while someone else's long prompt is read, at the cost of a slightly later first token for the
newcomer and about 3 % less total output. It is off by default because it missed our own rule for turning it on
(total output at least 97 % of off) by 0.03 points. Turn it on if several people or agents share the serve and steady
streaming matters more to you than the last 3 % of throughput.

## Effect on outputs

**Same numbers, different place or order** (checked bitwise or by identical tokens): the replay record's new buffer
(same floats from the same kernels, only the address changes); the fused hyper-connection kernel (bitwise equal to the
unfused path at every launch tested); the INT8 launch tables (the same INT8 values, other tiles); layer-sliced prefill
(greedy outputs with forced slicing diverge from the unsliced serve no earlier than two unsliced runs diverge from each
other: this vLLM build is not run-to-run deterministic).

**Same math, other rounding:** RecoverSSM replay verification (`--use-replayssm`) recomputes the linear-attention
state of the accepted tokens from its fp32 record instead of keeping one stored state per drafted position. On its
own, its next-token drift against the model card's settings was 0.0220 per token (their recipe 0.0217; two boots of
the model card's settings 0.0220).

**Draft side; the target's distribution stays exact:** the INT8 drafter layers and the pruned draft vocabulary change
only what is proposed. Every drafted token is still accepted or rejected against the target's own distribution.

**Changes the target's numerics:** the INT8 weights (`VP_W8_DENSE`, `VP_W8_LMHEAD`, `VP_W8_HC`). The whole stack's
next-token drift and task scores are in the README, [Quality](README.md#quality).
