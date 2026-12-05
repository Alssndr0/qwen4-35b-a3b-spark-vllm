# New file in github.com/Alssndr0/qwen4-35b-a3b-spark-vllm (Apache-2.0), loaded by vLLM as vllm/campaign_vp_hot.py; see PATCHES.md.
"""Campaign patch vp-drafthot-v1 (qwen4-35b-spark, DECISIONS VP5h): the DFlash2 drafter scores its candidates on a
hot-vocabulary copy of the head, as c5r does on SGLang (SGLANG_DFLASH_HOT_TOKENS=hot49152_mix.pt).

VP_DRAFT_HOT=<path to a sorted int64 tensor of target token ids> (torch.save). At drafter load (dflash/utils.py, right
after their MBX 63 NVFP4 head copy) the target head's BF16 rows at those ids are copied into a ParallelLMHead of that
many rows and quantized like their copy (MBX_DFLASH_DRAFT_HEAD: nvfp4 W4A16 / fp8; BF16 when unset). The patched
DFlash2Qwen3ForCausalLM.compute_candidates takes its top-k candidates from that head and maps the indices back to
target ids; the candidate selector, the draft sampler and the verification are unchanged, so the draft distribution
is the selector's over hot candidates only (class D: exact under rejection sampling, acceptance can move). The full
NVFP4 copy stays attached as dflash_model.lm_head (not read while drafting). Both new objects are kept out of the
module tree (no submodule registration), so weight loading, named_modules and the INT8 switches never see them.
"""
import os

import torch

from vllm.logger import init_logger

log = init_logger("vllm.campaign_vp_hot")


def attach_hot_head(dflash_model, target_lm_head, path: str, quant: str | None) -> None:
    from vllm.model_executor.layers.quantization.online.lm_head import _quantize_copy
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.utils.torch_utils import set_default_torch_dtype

    ids = torch.load(path, map_location="cpu", weights_only=True).to(torch.int64)
    assert ids.dim() == 1 and bool((ids[1:] > ids[:-1]).all()), "hot ids must be sorted and unique"
    w_full = target_lm_head.weight.data
    assert w_full.dtype in (torch.bfloat16, torch.float16), w_full.dtype
    assert int(ids.max()) < target_lm_head.org_vocab_size, (int(ids.max()), target_lm_head.org_vocab_size)
    assert not getattr(target_lm_head, "tp_size", 1) > 1, "hot head: single rank only"
    n, dim = int(ids.numel()), int(w_full.shape[1])
    dev = w_full.device
    ids_dev = ids.to(dev)
    with set_default_torch_dtype(w_full.dtype):
        sub = ParallelLMHead(n, dim, params_dtype=w_full.dtype, org_num_embeddings=n,
                             prefix=target_lm_head.prefix + ".vp_hot", disable_tp=True)
    sub.weight = torch.nn.Parameter(w_full.index_select(0, ids_dev).contiguous(), requires_grad=False)
    sub = sub.to(dev)
    head = _quantize_copy(sub, quant) if quant else sub
    if quant:
        del sub
    object.__setattr__(dflash_model, "_vp_hot_head", head)
    object.__setattr__(dflash_model, "_vp_hot_ids", ids_dev)
    torch.cuda.empty_cache()
    log.info("campaign_vp_hot: hot-vocab draft head %d of %d rows (%s), from %s, ids sum %d",
             n, target_lm_head.org_vocab_size, quant or "bf16", os.path.basename(path), int(ids.sum()))
