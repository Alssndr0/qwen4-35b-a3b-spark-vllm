# Qwen4-35B-A3B on one DGX Spark, on vLLM

Serves [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) as [RadixArk's NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), with [RadixArk's DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for speculative decoding, on a single DGX Spark through an OpenAI-compatible API. It runs the public [myllmbox vLLM image](https://github.com/myllmbox/qwen4-35B-A3B-recipe) (pinned by digest) and replaces the checkpoint's dense layers, routed experts and the first pass of its LM head with this recipe's own weight files: 3 to 6 bits, as close to Qwen's FP8 weights as the NVFP4 ones and faster to read. It adds or changes 35 engine files when the container starts and builds one CUDA kernel from source on the first run. [PATCHES.md](PATCHES.md) lists every change.

## Run it

On a DGX Spark with Docker and the NVIDIA container runtime, with nothing else on the GPU:

```bash
git clone https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm.git
cd qwen4-35b-a3b-spark-vllm
./run.sh
```

The first run downloads the models (48 GB), this recipe's weight files (18.5 GB, from this repository's [release](https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm/releases/tag/weights-1)) and the image (27 GB), checks the weights by sha256, and builds the kernel (a minute or two, once). Boot then takes about 4 minutes the first time, while it compiles kernels, and about 1.5 minutes after that (compiled kernels are kept in `cache/`). The API is at `http://127.0.0.1:8000/v1`, serving `qwen4-35b-a3b`.

- `PORT=8001`, `HOST=0.0.0.0`: where the API listens (127.0.0.1:8000 by default).
- `TARGET_DIR=... DRAFT_DIR=...`: use model copies you already have. `WEIGHTS_DIR=...`: where this recipe's weight files are kept.
- `GPU_UTIL=0.50`: leave more memory for other programs (smaller KV pool; the numbers below are at the default 0.80).
- `DRAFT_VOCAB=/path/list.pt`: the tokens the drafter may propose. The shipped list is picked for code; for other text, or a drafter fine-tuned on your own data, `./draft-vocab.sh list.pt your-replies.jsonl` builds one and shows how much of your text each list covers. `DRAFT_VOCAB=off` uses the full vocabulary (slower drafts on code).
- `PREPARE_ONLY=1` fetches and builds only; `DRY_RUN=1` prints the `docker run` command.
- `./stop.sh` stops the serve, `./view.sh` follows its log, `python3 bench/speedcard.py mine` measures the speed card on your box.

Context is 300,000 tokens, up to 16 requests run at once, and the KV pool holds more than 6 million tokens. Thinking is on by default; per request, `"chat_template_kwargs": {"enable_thinking": false}` turns it off and `{"reasoning_effort": "low"}` (or `"off"`, `"high"`, `"xhigh"`) sets its effort. Tool calls and reasoning use vLLM's `qwen4` parsers.

Measured with `vm.compaction_proactiveness` at 0 (`sudo sysctl vm.compaction_proactiveness=0`); `run.sh` warns when it finds another value.

## Performance

Measured in December 2026 on one DGX Spark, with this repository's own `run.sh`.

### Decode

[sparkDash](https://github.com/MiaAI-Lab/sparkDash)'s Decode bench ([`bench/speedcard.py`](bench/speedcard.py)): all requests start at once, thinking off, temperature 0, 400 tokens each, median of three runs. Prompt reading is not included.

| Parallel requests | Code, per stream | Code, total | Prose, per stream | Prose, total |
|---|---|---|---|---|
| 1 | 314 tok/s | 314 tok/s | 184 tok/s | 184 tok/s |
| 2 | 227 | 438 | 126 | 244 |
| 4 | 158 | 610 | 99 | 379 |
| 8 | 109 | 817 | 72 | 541 |
| 12 | 96 | 982 | 61 | 706 |

Structured output (counting to 200), total: 386, 673, 1,066, 1,644 and 2,019 tok/s at 1, 2, 4, 8 and 12 requests; JSON: 215, 362, 550, 866 and 1,114. Code decodes faster than prose because more drafted tokens are accepted.

The bench has one prompt per kind of text, and these prompts are easy ones. One request at a time on 50 public prompts (thinking off, up to 400 tokens each) is closer to daily use:

| Prompts | Temperature 0 | Temperature 1 (the checkpoint's default) |
|---|---|---|
| Chat, questions, documents, summaries (31, Spec-Bench) | 141 tok/s | 146 tok/s |
| Code (19: HumanEval, MBPP, LiveCodeBench, edits) | 251 tok/s | 226 tok/s |

### Prompt reading

New prompts with no cache hit, one at a time:

| Prompt | New tokens | Speed |
|---|---|---|
| New text | 1,037 | 5,251 tok/s |
| Recorded agent prompt | 1,768 | 6,196 tok/s |
| Recorded agent prompt | 4,400 | 7,167 tok/s |
| Recorded agent prompt | 17,433 | 7,506 tok/s |
| Recorded agent prompt | 35,506 | 7,479 tok/s |
| New text | 98,433 | 7,257 tok/s |

A short prompt's first token arrives in 60 ms. The first prompt of each new size after installing takes about a second more while its kernels compile (once; they stay in `cache/`).

### Coding agents

Five recorded coding-agent sessions (OpenCode and Pi), 38 requests and about 667,000 prompt tokens, replayed in order at temperature 1, one at a time, twice:

| Measure | Value |
|---|---|
| Total time the agent waited | 115 and 121 s |
| Of which, waiting for first tokens | 15.7 and 20.0 s |
| Generation speed | 172 and 171 tok/s |
| Prompt tokens served from the cache | 87 and 82 % |
| Time per decode step (18 of these requests, temperature 0) | 19.4 ms, 3.7 tokens per step |

An agent sends its whole conversation again on every turn. The cache keeps the model's own last reply, so the next turn computes only what is new. Measured in a closed loop on the same sessions (turns of about 22,000 prompt tokens on average): first token in 138 ms, 437 tokens computed per turn. If a client rewrites the reply before sending it back, the turn falls back to an earlier cache entry, and when the reply crossed a cache page (1,344 tokens) that entry can lie far back. The replay sends the recorded replies, not the model's own, and in its second run one such turn read 35,000 tokens again, which is the 5 s between the two.

Agents also repeat text they have already seen, such as file contents and paths. When the last tokens match an earlier place in the conversation, the serve can propose the text that followed there instead of the drafter's tokens, and it leaves out drafted tokens that are unlikely to be accepted. Both are explained in [PATCHES.md](PATCHES.md#copy-drafts-and-confidence-cutoff).

### Several requests at once

A long new prompt is read a slice of layers at a time between the other streams' decode steps (prefill pacing, on by default), so running streams keep going with pauses of about 0.2 to 0.3 s instead of stopping. With four streams decoding, a newcomer's prompt of 10,000 to 40,000 tokens gets its first token in 1.6 to 7.1 s. With one request at a time pacing never triggers. [PATCHES.md](PATCHES.md#prefill-pacing-layer-sliced-prefill-on-by-default) shows how to turn it off.

## Quality

- **Speculative decoding is exact:** every drafted token is accepted or rejected against the target's own distribution (checked by sampling; see [PATCHES.md](PATCHES.md#effect-on-outputs)).
- **Weights:** measured against Qwen's own FP8 checkpoint on 181,160 positions of code, prose, chats and agent sessions, this recipe reads KL 0.0640 per token and picks the same top token at 93.5 % of them; the NVFP4 checkpoint's own weights read 0.0655 and 93.5 % (two boots of the same weights differ by 0.0194). How the weights were made is in [PATCHES.md](PATCHES.md#weights).
- **Code:** 441 of 542 HumanEval+ and MBPP+ problems solved at temperature 0, thinking off; the checkpoint's own weights solve 438 and 444 in two boots.
- **Hard coding problems with reasoning:** LiveCodeBench, 175 problems, reasoning effort `xhigh`, at most 8,192 tokens, two passes: 71 and 76 solved. The checkpoint's weights, with the dense layers in INT8, solve 77 and 76 (paired difference -1.7 points, 95 % interval -5.7 to +2.3).
- **Exact answers:** 327 and 329 of 400 (arithmetic, dates, tables) in two runs; the same reference 317 and 319.
- **Agent tasks:** a live coding agent (Pi) working in eight small Python projects, two runs each, four at a time, thinking on: 16 of 16 runs solved, 722 of 722 hidden tests passed, 178 requests without a failed one, 91 tok/s per stream.
- **Long context:** three needles in a 46,830-token prompt, all found.
- **Agent replays:** all 134 tool calls valid, no empty replies, no Chinese text.

## Pinned versions

- **Image:** `myllmbox/qwen4-35b-a3b-vllm:v1@sha256:0ce8fa44f839e35f36d061eac777957f6a6a112efb13aace53304572237e6b34` (vLLM `f247de72b` with their patches).
- **Models:** `RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac`, `RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b2`, this recipe's weight files from release `weights-1`; sha256 of every file in `assets.sha256`.
- **Engine files:** `files/apply.py` checks every file it changes by sha256 before and after (`files/manifest.json`); no file of the image is copied here.
- **Kernel:** source in `files/kernels/`, built by `run.sh` inside the pinned image into `cache/kernels/`.

## Credits

- [Qwen](https://huggingface.co/Qwen) for Qwen4-35B-A3B and its [FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), the source of this recipe's routed experts.
- [RadixArk](https://huggingface.co/RadixArk) for the NVFP4 checkpoint, the source of this recipe's dense layers, and the DFlash2 drafter.
- [myllmbox](https://github.com/myllmbox/qwen4-35B-A3B-recipe) for the vLLM image and recipe this one starts from. Their image is pulled from Docker Hub; no file of it is copied here.
- [vLLM](https://github.com/vllm-project/vllm) for the engine. The image also bundles FlashInfer, Marlin, Humming and Triton kernels. [Humming](https://github.com/vllm-project/humming) runs the products with this recipe's weights; the recipe's CUDA kernel is a fork of FlashInfer's cake sparse-attention kernel (see [NOTICE](NOTICE)).
- GPTQ (Frantar et al., 2022) for the method the weight files were quantized with.
- [sparkDash](https://github.com/MiaAI-Lab/sparkDash) by Mia's AI Lab for the Decode bench and its prompts.
- [sfxnz](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark) for the CuTeDSL kernel disk cache that `files/modules/vllm/vp_cutedsl_cache.py` ports (MIT).

## License

Apache 2.0 for this repository. See [NOTICE](NOTICE) for the weight files, the models, the image, vLLM and sparkDash. This project is not affiliated with Qwen, RadixArk, myllmbox, the vLLM project, sparkDash or sfxnz.
