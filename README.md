# Qwen4-35B-A3B on one DGX Spark, on vLLM

Serves [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) as [RadixArk's NVFP4 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), with [RadixArk's DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), on a single DGX Spark through an OpenAI-compatible API. It runs on vLLM: it starts from the [myllmbox vLLM recipe](https://github.com/myllmbox/qwen4-35B-A3B-recipe) (their public image, pinned by digest) and changes 12 engine files when the container starts. On sparkDash's Decode bench it produces @@CARD_MIN@@ to @@CARD_MAX@@ % more tokens per second than that recipe at every load from 1 to 12 parallel requests. On recorded coding-agent sessions the agent waits @@S5_LESS@@ % less in total.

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

Thinking is on by default (the model's template). Per request, `"chat_template_kwargs": {"enable_thinking": false}` turns it off, and `"chat_template_kwargs": {"reasoning_effort": "low"}` (or `"off"`, `"high"`, `"xhigh"`) sets its effort. Tool calls and reasoning use vLLM's `qwen4` parsers. Context is 300,000 tokens, up to 16 requests run at once, and the KV pool holds about 7.0 million tokens (their recipe: 5.6 million).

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
@@CARD_ROWS@@

sparkDash's other two prompt types, total tok/s at 1, 2, 4, 8 and 12 requests: structured (counting to 200) @@STRUCT@@; JSON @@JSON@@.

Total tok/s against their recipe on the same box and bench:

| Parallel requests | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|
@@VS_ROWS@@

Read these as a best case. The prompts are about 30 tokens long, so decoding runs at almost no context. Temperature 0 with forced output favours speculative decoding. On the code type, each extra stream adds a different task, so that curve mixes content with batching. A single wave varies by about 10 %.

### Real agent work

38 recorded requests (30 OpenCode, 8 Pi) from five coding-agent sessions on coding tasks, replayed in order at temperature 1, one at a time. Prompts total 649,211 tokens:

| Measure | Their recipe | This recipe |
|---|---|---|
@@S5_ROWS@@

Their recipe was measured on the same box, models and image. Speed depends on the text, because it is tokens accepted per step divided by time per step. Code accepts more drafted tokens per step than prose.

### Prompt reading

@@PREFILL@@

### Several agents at once: prefill pacing (optional)

Without pacing, a new request's prompt is read in one go, and every other stream stops for that long: 2.7 to 12 seconds for agent-sized prompts. This recipe includes layer-sliced prefill, which reads such a prompt a slice of layers at a time between the other streams' steps. It ships **off**. With four coding agents replaying recorded sessions at once, turning it on cut the decoding time lost to stalls from 7.7 % to 0.5 % and the 99th-percentile gap between tokens from 682 to 234 ms, for a median first token 0.08 s later and about 3 % less total output. One line turns it on while the serve runs; [PATCHES.md](PATCHES.md#prefill-pacing-layer-sliced-prefill-off-by-default) has the line and the numbers.

## Which recipe

Both recipes serve the same checkpoint and drafter with INT8 copies of the same dense layers, and were tuned in the same campaign on the same box.

| | [SGLang recipe](https://github.com/Alssndr0/qwen4-35b-a3b-spark) | This recipe (vLLM) |
|---|---|---|
| Speed card, code, total at 1 / 4 / 12 requests | 216 / 436 / 701 tok/s | @@CMP_CODE@@ |
| Speed card, prose, total at 1 / 4 / 12 requests | 130 / 260 / 470 tok/s | @@CMP_PROSE@@ |
| Agent sessions above, total wait | 151 to 165 s | @@CMP_S5@@ |
| Context, KV pool | 131,072 tokens, about 470,000 | 300,000 tokens, about 7.0 million |
| Image | 38 GB | 27 GB |

In short: this one is ahead under concurrency, at prose with 4 or more requests by about 10 to 25 %, and holds far more context; the SGLang recipe is level or slightly ahead for one stream of prose.

## What is changed

A decode step on this box is mostly bytes read over memory bandwidth, so most changes remove bytes or idle time from each step. [PATCHES.md](PATCHES.md) lists every switch and file and what each one does to the outputs. In short:

- **Replay verification for the linear-attention layers.** vLLM's RecoverSSM, already in their image but not enabled by their recipe: the verify step replays accepted tokens from a compact record instead of writing one recurrent state per drafted position. Its record moves off the KV cache page into its own buffer, so prefix-cache hits land on a 1,344-token grid instead of 2,688.
- **INT8 weights for the dense BF16 layers.** The linear-attention and attention projections, the shared-expert MLP, the per-layer-embedding key and value projections, the sparse-attention indexer projection, the LM head and the hyper-connection projections are stored as INT8 per output row, with BF16 activations, served by Triton GEMV and GEMM kernels tuned on the GB10. This reads fewer bytes, and it is the one group that changes the model's numerics slightly (see [Quality](#quality)).
- **A lighter drafter:** INT8 copies of its MLP and attention projections for decode, and a draft vocabulary pruned to 49,152 frequent tokens (`files/data/hot49152_mix.pt`, the same file as in the SGLang recipe). The target still verifies every token.
- **Their fused hyper-connection kernel on the GB10:** their image runs it only on other GPUs; here it also runs for prefill batches of 512 tokens or more, with a launch tuned on this GPU (same results bit for bit, faster prompt reading).
- **A scheduler** that schedules exactly like vLLM's async scheduler, plus the optional prefill pacing above.

How the changes reach the engine: this repository holds no copy of their image's files. `files/apply.py` runs as the container's entry point, checks every file it touches by sha256, applies our diffs and new modules, checks the results, and then starts `vllm serve`. [PATCHES.md](PATCHES.md#how-the-changes-are-applied) has the details.

## Quality

@@QUALITY@@

## Pinned versions

- **Image:** `myllmbox/qwen4-35b-a3b-vllm:v1`, pinned by digest `sha256:0ce8fa44f839e35f36d061eac777957f6a6a112efb13aace53304572237e6b34`: vLLM `f247de72b` with their patches, as published in their recipe at commit `a04ddda`.
- **Models:** `RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac` and `RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b2`. The sha256 of every file is in `assets.sha256`.
- **Engine files:** `files/manifest.json` holds the sha256 of every changed file before and after, so the files that run are byte for byte the ones measured (each with a one-line notice at the top).
- **Launch:** the launch in `run.sh` matches the measured one argument by argument. Container name and port differ.

Measured in December 2026 on one DGX Spark.

## Credits

- [Qwen](https://huggingface.co/Qwen) for Qwen4-35B-A3B.
- [RadixArk](https://huggingface.co/RadixArk) for the NVFP4 checkpoint and the DFlash2 drafter.
- [myllmbox](https://github.com/myllmbox/qwen4-35B-A3B-recipe) for the vLLM image and recipe this one starts from. Their image is pulled from Docker Hub; no file of it is copied here.
- [vLLM](https://github.com/vllm-project/vllm) for the engine. The image also bundles FlashInfer, Marlin and Triton kernels.
- [sparkDash](https://github.com/MiaAI-Lab/sparkDash) by Mia's AI Lab for the Decode bench and its prompts.

## License

Apache 2.0 for this repository. See [NOTICE](NOTICE) for the models, the image, vLLM and sparkDash. This project is not affiliated with Qwen, RadixArk, myllmbox, the vLLM project or sparkDash.
