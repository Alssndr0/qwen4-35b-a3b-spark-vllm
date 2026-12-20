# Qwen4-35B-A3B on one DGX Spark, on vLLM

Serves [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) as [RadixArk's NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), with [RadixArk's DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for speculative decoding, on a single DGX Spark through an OpenAI-compatible API. It runs the public [myllmbox vLLM image](https://github.com/myllmbox/qwen4-35B-A3B-recipe) (pinned by digest), changes 29 engine files when the container starts, and builds three CUDA kernels from source on the first run. [PATCHES.md](PATCHES.md) lists every change.

## Run it

On a DGX Spark with Docker and the NVIDIA container runtime, with nothing else on the GPU:

```bash
git clone https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm.git
cd qwen4-35b-a3b-spark-vllm
./run.sh
```

The first run downloads the models (45 GB, checked by sha256) and the image (27 GB), and builds the kernels (a few minutes, once). Boot then takes about 4 minutes the first time, while it compiles kernels, and about 1.5 minutes after that (compiled kernels are kept in `cache/`). The API is at `http://127.0.0.1:8000/v1`, serving `qwen4-35b-a3b`.

- `PORT=8001`, `HOST=0.0.0.0`: where the API listens (127.0.0.1:8000 by default).
- `TARGET_DIR=... DRAFT_DIR=...`: use model copies you already have.
- `GPU_UTIL=0.50`: leave more memory for other programs (smaller KV pool; the numbers below are at the default 0.80).
- `DRAFT_VOCAB=/path/list.pt`: the tokens the drafter may propose. The shipped list is picked for code; for other text, or a drafter fine-tuned on your own data, `./draft-vocab.sh list.pt your-replies.jsonl` builds one and shows how much of your text each list covers. `DRAFT_VOCAB=off` uses the full vocabulary (slower drafts on code).
- `PREPARE_ONLY=1` fetches and builds only; `DRY_RUN=1` prints the `docker run` command.
- `./stop.sh` stops the serve, `./view.sh` follows its log, `python3 bench/speedcard.py mine` measures the speed card on your box.

Context is 300,000 tokens, up to 16 requests run at once, and the KV pool holds about 6.0 million tokens. Thinking is on by default; per request, `"chat_template_kwargs": {"enable_thinking": false}` turns it off and `{"reasoning_effort": "low"}` (or `"off"`, `"high"`, `"xhigh"`) sets its effort. Tool calls and reasoning use vLLM's `qwen4` parsers.

Measured with `vm.compaction_proactiveness` at 0 (`sudo sysctl vm.compaction_proactiveness=0`); `run.sh` warns when it finds another value.

## Performance

Measured in December 2026 on one DGX Spark, from a clean clone of this repository with its own `run.sh`.

### Decode

[sparkDash](https://github.com/MiaAI-Lab/sparkDash)'s Decode bench ([`bench/speedcard.py`](bench/speedcard.py)): all requests start at once, thinking off, temperature 0, 400 tokens each, median of three runs. Prompt reading is not included.

| Parallel requests | Code, per stream | Code, total | Prose, per stream | Prose, total |
|---|---|---|---|---|
| 1 | 267 tok/s | 267 tok/s | 140 tok/s | 140 tok/s |
| 2 | 199 | 389 | 109 | 213 |
| 4 | 138 | 502 | 82 | 321 |
| 8 | 107 | 751 | 66 | 507 |
| 12 | 88 | 878 | 55 | 630 |

Structured output (counting to 200), total: 322, 558, 901, 1,588 and 1,905 tok/s at 1, 2, 4, 8 and 12 requests; JSON: 181, 372, 514, 756 and 990. These short prompts at temperature 0 are a best case for speculative decoding; code decodes faster than prose because more drafted tokens are accepted.

### Prompt reading

New prompts with no cache hit, one at a time:

| Prompt | New tokens | Speed |
|---|---|---|
| New text | 1,037 | 5,081 tok/s |
| Recorded agent prompt | 1,768 | 6,093 tok/s |
| Recorded agent prompt | 4,400 | 7,342 tok/s |
| Recorded agent prompt | 17,433 | 7,627 tok/s |
| Recorded agent prompt | 35,506 | 7,696 tok/s |
| New text | 98,433 | 7,408 tok/s |

A short prompt's first token arrives in 65 ms. The first prompt of each new size after installing takes about a second more while its kernels compile (once; they stay in `cache/`).

### Coding agents

Five recorded coding-agent sessions (OpenCode and Pi), 38 requests and about 650,000 prompt tokens, replayed in order at temperature 1, one at a time:

| Measure | Value |
|---|---|
| Total time the agent waited | 145 s |
| Of which, waiting for first tokens | 16.0 s |
| Generation speed | 133 tok/s |
| Prompt tokens served from the cache | 88 % |
| Time per decode step (18 of these requests, temperature 0) | 24.4 ms, 3.7 tokens per step |

An agent sends its whole conversation again on every turn. The cache keeps the model's own last reply, so the next turn computes only what is new. Measured in a closed loop on the same sessions (turns of about 22,000 prompt tokens on average): first token in 161 ms, 462 tokens computed per turn. If a client rewrites the reply before sending it back, the turn falls back to an earlier cache entry.

Agents also repeat text they have already seen, such as file contents and paths. When the last tokens match an earlier place in the conversation, the serve can propose the text that followed there instead of the drafter's tokens, and it leaves out drafted tokens that are unlikely to be accepted. Both are explained in [PATCHES.md](PATCHES.md#copy-drafts-and-confidence-cutoff).

### Several requests at once

A long new prompt is read a slice of layers at a time between the other streams' decode steps (prefill pacing, on by default), so running streams keep going with pauses of about 0.2 to 0.3 s instead of stopping. With four streams decoding, a newcomer's prompt of 10,000 to 40,000 tokens gets its first token in 1.6 to 7.1 s. With one request at a time pacing never triggers. [PATCHES.md](PATCHES.md#prefill-pacing-layer-sliced-prefill-on-by-default) shows how to turn it off.

## Quality

- **Speculative decoding is exact:** every drafted token is accepted or rejected against the target's own distribution (checked by sampling; see [PATCHES.md](PATCHES.md#effect-on-outputs)).
- **Next-token drift** against the model card's reference settings, teacher-forced on 10,048 positions: KL 0.0253 per token, top-1 agreement 93.8 % (a second boot of those same settings: 0.0220, 94.2 %). Most of it comes from the INT8 copies of the dense layers.
- **Long context:** three needles in a 46,830-token prompt, all found.
- **Agent replays:** all 119 tool calls valid, no empty replies, no Chinese text.

## Pinned versions

- **Image:** `myllmbox/qwen4-35b-a3b-vllm:v1@sha256:0ce8fa44f839e35f36d061eac777957f6a6a112efb13aace53304572237e6b34` (vLLM `f247de72b` with their patches).
- **Models:** `RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac`, `RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b2`; sha256 of every file in `assets.sha256`.
- **Engine files:** `files/apply.py` checks every file it changes by sha256 before and after (`files/manifest.json`); no file of the image is copied here.
- **Kernels:** source in `files/kernels/`, built by `run.sh` inside the pinned image into `cache/kernels/`.

## Credits

- [Qwen](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [RadixArk](https://huggingface.co/RadixArk) for the NVFP4 checkpoint and the DFlash2 drafter.
- [myllmbox](https://github.com/myllmbox/qwen4-35B-A3B-recipe) for the vLLM image and recipe this one starts from. Their image is pulled from Docker Hub; no file of it is copied here.
- [vLLM](https://github.com/vllm-project/vllm) for the engine. The image also bundles FlashInfer, Marlin, humming and Triton kernels. Two of this recipe's kernels are forks of vLLM's Marlin MoE kernel and one of FlashInfer's cake sparse-attention kernel (see [NOTICE](NOTICE)).
- [sparkDash](https://github.com/MiaAI-Lab/sparkDash) by Mia's AI Lab for the Decode bench and its prompts.
- [sfxnz](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark) for the CuTeDSL kernel disk cache that `files/modules/vllm/vp_cutedsl_cache.py` ports (MIT).

## License

Apache 2.0 for this repository. See [NOTICE](NOTICE) for the models, the image, vLLM and sparkDash. This project is not affiliated with Qwen, RadixArk, myllmbox, the vLLM project, sparkDash or sfxnz.
