# Qwen4-35B-A3B on one DGX Spark, on vLLM

Serves [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) as [RadixArk's NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), with [RadixArk's DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), on a single DGX Spark through an OpenAI-compatible API. It runs on vLLM: it starts from the [myllmbox vLLM recipe](https://github.com/myllmbox/qwen4-35B-A3B-recipe) (their public image, pinned by digest) and changes 12 engine files when the container starts. On sparkDash's Decode bench it produces 24 to 72 % more tokens per second than that recipe at every load from 1 to 12 parallel requests. On recorded coding-agent sessions the agent waits 34 % less in total.

The same models also have an [SGLang recipe](https://github.com/Alssndr0/qwen4-35b-a3b-spark) from the same tuning campaign. See [Which recipe](#which-recipe) to choose.

## Run it

On a DGX Spark with Docker and the NVIDIA container runtime, with nothing else on the GPU:

```bash
git clone https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm.git
cd qwen4-35b-a3b-spark-vllm
./run.sh
```

The first run downloads the models at the measured revisions (45 GB, checked by sha256) and the pinned vLLM image (27 GB). Before every boot, `run.sh` checks that the image's files are exactly the ones this recipe was measured on. Boot takes about 3 minutes once the kernel caches in `cache/` are warm; the first boot compiles kernels and takes longer. The API is then at `http://127.0.0.1:8000/v1`, serving `qwen4-35b-a3b`.

- `PORT=8001 ./run.sh` changes the port. `HOST=0.0.0.0 ./run.sh` exposes the API on your network (it listens on 127.0.0.1 by default).
- `TARGET_DIR=/path/to/Qwen4-35B-A3B-NVFP4 DRAFT_DIR=/path/to/Qwen4-35B-A3B-Dflash2 ./run.sh` reuses model copies you already have (they are checked against the same sha256 list).
- `PREPARE_ONLY=1 ./run.sh` fetches and checks only. `DRY_RUN=1 ./run.sh` prints the `docker run` command and changes nothing.
- `./stop.sh` stops the serve, and `./view.sh` follows its log.
- `python3 bench/speedcard.py mine` measures the speed card below on your box.

Thinking is on by default (the model's template). Per request, `"chat_template_kwargs": {"enable_thinking": false}` turns it off, and `"chat_template_kwargs": {"reasoning_effort": "low"}` (or `"off"`, `"high"`, `"xhigh"`) sets its effort. Tool calls and reasoning use vLLM's `qwen4` parsers. Context is 300,000 tokens, up to 16 requests run at once, and the KV pool holds about 7.0 million tokens as vLLM counts them (their recipe: 5.6 million).

### Host setting

Measured with `vm.compaction_proactiveness` at 0, as their recipe's host tuning sets it. With the kernel's default (20), background memory compaction on the Spark's unified memory can cost speed. `run.sh` says so when it finds another value. To set it until the next reboot:

```bash
sudo sysctl vm.compaction_proactiveness=0
```

## Speed

### Speed card

Measured with [sparkDash](https://github.com/MiaAI-Lab/sparkDash)'s Decode bench, ported to Python in [`bench/speedcard.py`](bench/speedcard.py) with its own prompts. All requests start at once, with thinking off, temperature 0 and exactly 400 tokens each. Speed is counted from each stream's first to last token, so prompt reading is not included. Each level runs three times and the median is reported. Measured on a clean clone of this repository.

| Parallel requests | Code, per stream | Code, total | Prose, per stream | Prose, total |
|---|---|---|---|---|
| 1 | 241 tok/s | 241 tok/s | 133 tok/s | 133 tok/s |
| 2 | 197 | 382 | 100 | 193 |
| 4 | 129 | 461 | 76 | 296 |
| 8 | 88 | 650 | 59 | 452 |
| 12 | 75 | 816 | 51 | 577 |

sparkDash's other two prompt types, total tok/s at 1, 2, 4, 8 and 12 requests: structured (counting to 200) 314, 561, 778, 1,199 and 1,545; JSON 174, 345, 430, 682 and 864.

Total tok/s against their recipe on the same box and bench (structured and JSON: +28 to +72 %):

| Parallel requests | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|
| Code, their recipe | 176 | 229 | 358 | 517 | 614 |
| Code, this recipe | 241 (+37 %) | 382 (+67 %) | 461 (+29 %) | 650 (+26 %) | 816 (+33 %) |
| Prose, their recipe | 84 | 135 | 221 | 345 | 467 |
| Prose, this recipe | 133 (+58 %) | 193 (+43 %) | 296 (+34 %) | 452 (+31 %) | 577 (+24 %) |

Read these as a best case. The prompts are about 30 tokens long, so decoding runs at almost no context. Temperature 0 with forced output favours speculative decoding. On the code type, each extra stream adds a different task, so that curve mixes content with batching. A single wave varies by about 10 %.

### Real agent work

38 recorded requests (30 OpenCode, 8 Pi) from five coding-agent sessions on coding tasks, replayed in order at temperature 1, one at a time. Prompts total about 650,000 tokens:

| Measure | Their recipe | This recipe |
|---|---|---|
| Total time the agent waited | 258 s | 170 s |
| Of which, waiting for the first token | 22.4 s | 19.8 s |
| Generation speed | 74.6 tok/s | 115.0 tok/s |
| Time per decode step (18 of these requests) | 38.7 ms | 25.7 ms |
| Recorded agent prompts at temperature 0, one stream | 84 to 85 tok/s | 126 to 142 tok/s |

Their recipe was measured on the same box, models and image. Both reuse 85 % of the prompt tokens from the prefix cache. The temperature 0 row is the range over runs on separate boots. Speed depends on the text, because it is tokens accepted per step divided by time per step. Code accepts more drafted tokens per step than prose.

### Prompt reading

About as fast as their recipe on short prompts and a little faster on long ones, measured on this repository's serve:

| Prompt | Their recipe | This recipe |
|---|---|---|
| 1,037 tokens of new text | 4,655 tok/s | 4,583 tok/s |
| 98,433 tokens of new text | 5,748 tok/s | 6,098 tok/s |
| Recorded agent prompts read cold (11 requests) | 6,300 tok/s | 6,413 tok/s |

A short prompt's first token arrives in 77 ms.

### Several agents at once: prefill pacing (optional)

Without pacing, a new request's prompt is read in one go, and every other stream stops for that long: 2.7 to 12 seconds for agent-sized prompts. This recipe includes layer-sliced prefill, which reads such a prompt a slice of layers at a time between the other streams' steps. It ships **off**. With four coding agents replaying recorded sessions at once, turning it on cut the decoding time lost to stalls from 7.7 % to 0.5 % and the 99th-percentile gap between tokens from 682 to 234 ms, for a median first token 0.08 s later and about 3 % less total output. One line turns it on while the serve runs; [PATCHES.md](PATCHES.md#prefill-pacing-layer-sliced-prefill-off-by-default) has the line and the numbers.

## Which recipe

Both recipes serve the same checkpoint and drafter with INT8 copies of the same dense layers, and were tuned in the same campaign on the same box.

| | [SGLang recipe](https://github.com/Alssndr0/qwen4-35b-a3b-spark) | This recipe (vLLM) |
|---|---|---|
| Speed card, code, total at 1 / 4 / 12 requests | 216 / 436 / 701 tok/s | 241 / 461 / 816 tok/s |
| Speed card, prose, total at 1 / 4 / 12 requests | 130 / 260 / 470 tok/s | 133 / 296 / 577 tok/s |
| Agent sessions above, total wait | 151 to 165 s | 170 s |
| Time per decode step on 18 of those requests | 23.6 ms | 25.7 ms |
| Context, KV pool | 131,072 tokens, about 470,000 | 300,000 tokens, about 7.0 million |
| Image | 38 GB | 27 GB |

In short: this one is ahead with several requests at once (6 to 23 % more total output at 4 and 12 requests) and holds far more context. For one agent working alone the SGLang recipe is level or slightly ahead: its decode steps are a little shorter and it reuses more of the prefix cache (94 to 99.8 % of prompt tokens against 85 %).

## What is changed

A decode step on this box is mostly bytes read over memory bandwidth, so most changes remove bytes or idle time from each step. [PATCHES.md](PATCHES.md) lists every switch and file and what each one does to the outputs. In short:

- **Replay verification for the linear-attention layers.** vLLM's RecoverSSM, already in their image but not enabled by their recipe: the verify step replays accepted tokens from a compact record instead of writing one recurrent state per drafted position. Its record lives in its own buffer instead of the KV cache page, so the page stays at their recipe's 1,344 tokens (the record would double it to 2,688, and prefix-cache hits would land on that coarser grid).
- **INT8 weights for the dense BF16 layers.** The linear-attention and attention projections, the shared-expert MLP, the per-layer-embedding key and value projections, the sparse-attention indexer projection, the LM head and the hyper-connection projections are stored as INT8 per output row, with BF16 activations, served by Triton GEMV and GEMM kernels tuned on the GB10. This reads fewer bytes, and it is the one group that changes the model's numerics slightly (see [Quality](#quality)).
- **A lighter drafter:** INT8 copies of its MLP and attention projections for decode, and a draft vocabulary pruned to 49,152 frequent tokens (`files/data/hot49152_mix.pt`, the same file as in the SGLang recipe). The target still verifies every token.
- **Their fused hyper-connection kernel on the GB10:** their image runs it only on other GPUs; here it also runs for prefill batches of 512 tokens or more, with a launch tuned on this GPU (same results bit for bit, faster prompt reading).
- **A scheduler** that schedules exactly like vLLM's async scheduler, plus the optional prefill pacing above.

How the changes reach the engine: this repository holds no copy of their image's files. `files/apply.py` runs as the container's entry point, checks every file it touches by sha256, applies our diffs and new modules, checks the results, and then starts `vllm serve`. [PATCHES.md](PATCHES.md#how-the-changes-are-applied) has the details.

## Quality

Every check below ran on this exact configuration, with prefill pacing off as shipped.

- **The draft side is exact by design.** The drafter, its INT8 copies, the pruned draft vocabulary and the replay verification change only which tokens are proposed and how they are checked: every token is still accepted or rejected against the target's own distribution. We checked it by sampling: 8 prompts, 300 continuations of 6 tokens each with the model's default sampling, compared position by position by chi-square against the same configuration without speculative decoding, booted twice. The test passed its A/A controls and detected a deliberate small change (top_p 0.9). Given the same text so far, the next-token distribution matched the reference on both of its boots, which is what speculative decoding has to preserve. The plain per-position frequencies did differ, and our pre-registered rule counted that as a failure until it was traced: it comes from one prompt that ends mid-word, at its first token, which is read from the prompt before any draft exists. That first token also moved between the two boots of the reference. Teacher-forced, this recipe and the reference without speculation differ by the same amount as two boots of one configuration (KL 0.018 per token).
- **Next-token drift.** Teacher-forced on a fixed text corpus (10,048 positions), against the model card's SGLang settings:

  | Serve | KL per token | Top-1 agreement |
  |---|---|---|
  | Model card settings, a second boot (the noise floor) | 0.0220 | 94.2 % |
  | Their recipe | 0.0217 | 94.1 % |
  | This recipe | 0.0256 | 93.9 % |

  The floor is not zero because the stock MoE kernels are not deterministic run to run. This recipe against their recipe directly: 0.0266, 94.0 %. Most of the difference is expected from the INT8 layers; [PATCHES.md](PATCHES.md#effect-on-outputs) says what each change does to the outputs.
- **Task scores,** against their recipe on the same image and models, and against the unchanged model (the model card's SGLang settings):

  | Test | Unchanged model | Their recipe | This recipe |
  |---|---|---|---|
  | Arithmetic tasks, two runs of 400 | 329 and 318 solved | 322 and 318 | 333 and 319 |
  | HumanEval+ (164) | 144 | 146 | 150 |
  | MBPP+ (378) | 296 | 288 | 292 |

  No difference is significant (arithmetic sign tests p = 0.22 against their recipe and 0.52 against the unchanged model; code McNemar p = 0.15 against their recipe and 0.86 against the unchanged model, both code sets together). None of the 800 arithmetic replies contained Chinese text or was empty.
- **Long context:** three needles in prompts of 55,213 and 105,673 tokens, all found. Context is set to 300,000 tokens as in their recipe; longer prompts than 105,673 tokens were not tested here.
- **Agent replays:** tool calls were valid in 100 % of the recorded replays, with no empty replies and no Chinese text.

## Pinned versions

- **Image:** `myllmbox/qwen4-35b-a3b-vllm:v1`, pinned by digest `sha256:0ce8fa44f839e35f36d061eac777957f6a6a112efb13aace53304572237e6b34`: vLLM `f247de72b` with their patches, as published in their recipe at commit `a04ddda`.
- **Models:** `RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac` and `RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b2`. The sha256 of every file is in `assets.sha256`.
- **Engine files:** `files/manifest.json` holds the sha256 of every changed file before and after, so the files that run are byte for byte the ones measured (each with a one-line notice at the top).
- **Launch:** the launch in `run.sh` matches the measured one argument by argument; container name and port differ. The measured serve mounted the changed files directly, while `run.sh` writes the same bytes through `files/apply.py`. A run from a clean clone of this repository matched the measured serve: next-token drift 0.018 per token (two boots of one configuration: 0.018), speed card 0.99 of it.

Measured in December 2026 on one DGX Spark.

## Credits

- [Qwen](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [RadixArk](https://huggingface.co/RadixArk) for the NVFP4 checkpoint and the DFlash2 drafter.
- [myllmbox](https://github.com/myllmbox/qwen4-35B-A3B-recipe) for the vLLM image and recipe this one starts from. Their image is pulled from Docker Hub; no file of it is copied here.
- [vLLM](https://github.com/vllm-project/vllm) for the engine. The image also bundles FlashInfer, Marlin and Triton kernels.
- [sparkDash](https://github.com/MiaAI-Lab/sparkDash) by Mia's AI Lab for the Decode bench and its prompts.

## License

Apache 2.0 for this repository. See [NOTICE](NOTICE) for the models, the image, vLLM and sparkDash. This project is not affiliated with Qwen, RadixArk, myllmbox, the vLLM project or sparkDash.
