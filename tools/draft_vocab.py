#!/usr/bin/env python3
"""Build a draft vocabulary: the token ids the DFlash2 drafter may propose (VP_DRAFT_HOT, see PATCHES.md [VP5h]).

The drafter scores only the tokens on this list; a token outside it can never be drafted, so text the list does not
cover gets shorter drafts. The shipped list (files/data/hot49152_mix.pt) was picked for code. If your serve writes
other text (another language, a domain vocabulary, a drafter you fine-tuned on your own data), build a list from that
text with this tool, or switch the list off (DRAFT_VOCAB=off ./run.sh: full vocabulary, a slower draft head).

Run it through ../draft-vocab.sh (the recipe's image, no network). Inputs are files or folders:
  .jsonl / .json   chat logs or requests: only assistant turns are counted (content, reasoning, tool-call arguments);
                   records without roles: every string. Identical strings are counted once (logs repeat history).
  anything else    read as UTF-8 text (folders are walked; hidden folders, binary files and files over 4 MB skipped).
Every 10th record is held out: the coverage printed at the end (share of your tokens inside a list) is measured on it.

The new list = the tokenizer's special tokens, then your tokens seen at least --min-count times (most frequent first),
then the shipped list, then the lowest remaining ids, cut to --size. Written as a sorted int64 tensor (torch.save)."""
import argparse
import json
import os
import sys

import torch
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("inputs", nargs="+")
ap.add_argument("--tokenizer", required=True, help="folder with tokenizer.json (the target's tokenizer-compat)")
ap.add_argument("--base", required=True, help="the shipped list (files/data/hot49152_mix.pt)")
ap.add_argument("--out", required=True)
ap.add_argument("--size", type=int, default=49152)
ap.add_argument("--min-count", type=int, default=2)
ap.add_argument("--no-base", action="store_true", help="fill with the lowest ids instead of the shipped list")
a = ap.parse_args()
if a.size % 128:
    sys.exit("--size must be a multiple of 128 (49,152 is the size measured)")

tok = Tokenizer.from_file(os.path.join(a.tokenizer, "tokenizer.json"))
V = tok.get_vocab_size(with_added_tokens=True)
special = sorted(t["id"] for t in json.load(open(os.path.join(a.tokenizer, "tokenizer.json")))["added_tokens"])
base = torch.load(a.base, map_location="cpu", weights_only=True).to(torch.int64)


def assistant_texts(o):
    if isinstance(o, dict):
        if o.get("role") == "assistant" or "delta" in o:
            m = o.get("delta", o)
            for k in ("content", "reasoning_content", "reasoning"):
                yield from strings(m.get(k))
            for tc in m.get("tool_calls") or []:
                yield from strings((tc.get("function") or {}).get("arguments"))
        elif "role" not in o:
            for v in o.values():
                yield from assistant_texts(v)
    elif isinstance(o, list):
        for v in o:
            yield from assistant_texts(v)


def strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, list):
        for v in o:
            yield from (strings(v.get("text")) if isinstance(v, dict) else strings(v))
    elif isinstance(o, dict):
        yield from strings(o.get("text"))


def has_roles(o):
    if isinstance(o, dict):
        return "role" in o or any(has_roles(v) for v in o.values())
    if isinstance(o, list):
        return any(has_roles(v) for v in o)
    return False


def all_strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from all_strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from all_strings(v)


def records(path):
    """Yields one list of strings per record (a JSON line, a JSON file or a text file)."""
    if os.path.isdir(path):
        for root, dirs, files in os.walk(path):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for f in sorted(files):
                yield from records(os.path.join(root, f))
        return
    if os.path.getsize(path) > 4 << 20 and not path.endswith((".jsonl", ".json")):
        return
    raw = open(path, "rb").read()
    if b"\0" in raw[:4096]:
        return
    text = raw.decode("utf-8", errors="replace")
    if path.endswith((".jsonl", ".json")):
        lines = text.splitlines() if path.endswith(".jsonl") else [text]
        for line in lines:
            if not line.strip():
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                yield [line]
                continue
            yield list(assistant_texts(o)) if has_roles(o) else list(all_strings(o))
    else:
        yield [text]


seen = set()
train, held = torch.zeros(V, dtype=torch.int64), torch.zeros(V, dtype=torch.int64)
n_rec = 0
for p in a.inputs:
    for rec in records(p):
        texts = [t for t in rec if t and t.strip() and hash(t) not in seen]
        seen.update(hash(t) for t in texts)
        if not texts:
            continue
        ids = [i for e in tok.encode_batch(texts, add_special_tokens=False) for i in e.ids]
        c = torch.bincount(torch.tensor(ids, dtype=torch.int64), minlength=V)[:V]
        (held if n_rec % 10 == 9 else train).add_(c)
        n_rec += 1
if not n_rec or int(train.sum()) == 0:
    sys.exit("no text found in the inputs")

order = []
taken = torch.zeros(V, dtype=torch.bool)


def add(ids):
    for i in ids:
        if len(order) >= a.size:
            return
        if not taken[i]:
            taken[i] = True
            order.append(int(i))


add(special)
mine = torch.nonzero(train >= a.min_count).flatten()
add(mine[torch.argsort(train[mine], descending=True, stable=True)].tolist())
n_mine = len(order) - len(special)
if not a.no_base:
    add(base.tolist())
add(range(V))
new = torch.tensor(sorted(order), dtype=torch.int64)
torch.save(new, a.out)

def cover(lst, c):
    m = torch.zeros(V, dtype=torch.bool)
    m[lst] = True
    return 100.0 * float(c[m].sum()) / max(1, float(c.sum()))


ev = held if int(held.sum()) else train
print(f"records {n_rec} (every 10th held out), tokens {int(train.sum()):,} counted + {int(held.sum()):,} held out, "
      f"distinct {int((train > 0).sum()):,}")
print(f"list: {len(special)} special tokens, {n_mine:,} of yours (seen >= {a.min_count} times), "
      f"{a.size - len(special) - n_mine:,} filled {'by id' if a.no_base else 'from the shipped list, then by id'}")
print(f"coverage of your {'held-out ' if int(held.sum()) else ''}text: shipped list {cover(base, ev):.2f} %, "
      f"new list {cover(new, ev):.2f} %, full vocabulary 100 %")
print(f"wrote {a.size:,} ids")
