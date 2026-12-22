#!/usr/bin/env python3
"""Applies this recipe's engine changes inside the vLLM image, then starts the server.

  python3 /recipe/files/apply.py [--check] [vllm serve arguments...]

files/manifest.json lists every engine file this recipe changes, relative to the image's dist-packages directory:
  kind "edit": a file of the image, changed by the unified diff in files/edits/. Its sha256 must equal "in" before the
               diff is applied and "out" after, so the result is exactly the file that was measured.
  kind "new":  a module of this recipe, copied from files/modules/ and checked against "out".
A file that already has its "out" hash is left as it is (a restarted container). Any other hash stops the start with
an error, so a different image can never run with half-applied changes. --check verifies everything and changes
nothing. With serve arguments, it then replaces itself with `vllm serve ARGS`."""
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def apply_diff(src, diff, name):
    """Applies a unified diff strictly: every hunk's removed (and any context) lines must match at the stated line."""
    a = src.decode().splitlines(keepends=True)
    out, pos = [], 0
    lines = diff.decode().splitlines(keepends=True)
    i = 0
    while i < len(lines):
        ln = lines[i]
        if not ln.startswith("@@"):
            i += 1
            continue
        old = ln.split()[1][1:].split(",")
        hunk_len = int(old[1]) if len(old) > 1 else 1
        # an empty old range names the line after which to insert; otherwise its first line
        start = int(old[0]) if hunk_len == 0 else int(old[0]) - 1
        out.extend(a[pos:start])
        pos = start
        i += 1
        while i < len(lines) and not lines[i].startswith("@@"):
            h = lines[i]
            nxt_nonl = i + 1 < len(lines) and lines[i + 1].startswith("\\")
            body = h[1:]
            if nxt_nonl:
                body = body.rstrip("\n")
            if h[:1] in " -":
                if pos >= len(a) or a[pos] != body:
                    raise SystemExit(f"apply: {name}: the diff does not match the image at line {pos + 1}")
                if h[:1] == " ":
                    out.append(a[pos])
                pos += 1
            elif h[:1] == "+":
                out.append(body)
            i += 2 if nxt_nonl else 1
    out.extend(a[pos:])
    return "".join(out).encode()


def main():
    args = sys.argv[1:]
    check = bool(args) and args[0] == "--check"
    if check:
        args = args[1:]
    m = json.load(open(os.path.join(HERE, "files", "manifest.json")))
    base = m["base"]
    todo = []
    for f in m["files"]:
        path = os.path.join(base, f["path"])
        cur = sha(open(path, "rb").read()) if os.path.exists(path) else None
        if cur == f["out"]:
            continue
        if f["kind"] == "edit":
            if cur != f["in"]:
                raise SystemExit(f"apply: {f['path']} in this image is not the file this recipe was measured on "
                                 f"(sha256 {cur}); use the image named in run.sh")
            new = apply_diff(open(path, "rb").read(), open(os.path.join(HERE, f["diff"]), "rb").read(), f["path"])
        else:
            new = open(os.path.join(HERE, f["file"]), "rb").read()
        if sha(new) != f["out"]:
            raise SystemExit(f"apply: {f['path']}: the result does not match the measured file")
        todo.append((path, new))
    if check:
        print(f"apply: {len(m['files'])} engine files OK ({len(todo)} to write, {len(m['files']) - len(todo)} already in place)")
        return
    for path, new in todo:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".recipe-tmp"
        with open(tmp, "wb") as fh:
            fh.write(new)
        shutil.copymode(path, tmp) if os.path.exists(path) else None
        if path.endswith(".cuh"):  # Humming's kernel cache keys on its headers' times: a time from the content keeps the cache valid
            t = int(sha(new)[:7], 16)
            os.utime(tmp, (t, t))
        os.replace(tmp, path)
    print(f"apply: {len(todo)} engine files written, {len(m['files']) - len(todo)} already in place", flush=True)
    if args:
        os.execvp("vllm", ["vllm", "serve"] + args)


if __name__ == "__main__":
    main()
