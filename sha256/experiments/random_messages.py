#!/usr/bin/env python3
"""Random-message correctness test: messages of random bytes, hashed by the network with the LoopedWSP runner's own
forward (looped.forward_torch or looped.forward_numpy, unchanged) and compared with hashlib.

  python random_messages.py --net ../limbs/k8 --backend torch32 --lengths 0-1975 --reps 1 --out rm.jsonl
  python random_messages.py --summary rm.jsonl [more.jsonl ...]

Message (L, r) is the L bytes drawn by numpy.random.default_rng([seed, L, r]), so every message can be regenerated
from its length and repetition index alone. The messages are random bytes, not text: the network's tokenizer encodes
a str as UTF-8 and then makes one token per byte, so here the same tokens are made from the bytes directly
(`byte_tokens`). That this equals the tokenizer is checked at start-up on random UTF-8 texts of many lengths.

The messages run in an order shuffled with the seed, so a partial run covers the whole range of lengths. Each result
is appended as one JSON line at once, and a rerun with the same --out skips what is already there (resumable).
--budget-s ends a segment cleanly: no new message is started after that many seconds (random_messages_campaign.py
runs whole test plans in such segments).
Only the digest, a flag and the time are stored; a wrong message is stored in hex as well, to reproduce it.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "external", "LoopedWSP", "weights", "more_networks", "runner"))
import looped  # noqa: E402


def message(seed, L, r):
    return np.random.default_rng([seed, L, r]).integers(0, 256, L, dtype=np.uint8).tobytes()


def byte_tokens(b, ws):
    """The tokenizer's tokens for the UTF-8 bytes b: (byte, position, 0) per byte, then ws blank workspace tokens."""
    return [(x, i, 0) for i, x in enumerate(b)] + [(256, len(b) + j, 1 + j) for j in range(ws)]


def check_byte_tokens(tokenize, ws, rng):
    """byte_tokens(text.encode()) == tokenize(text) on random UTF-8 texts (1- to 4-byte characters)."""
    n = 0
    for L in [0, 1, 2, 3, 55, 56, 63, 64, 119, 120, 600, 1975]:
        for _ in range(3):
            chars = []
            while len("".join(chars).encode()) < L:
                c = chr(int(rng.choice([rng.integers(32, 127), rng.integers(0xA0, 0x800), rng.integers(0x800, 0xD800),
                                        rng.integers(0x10000, 0x110000)])))
                if len(("".join(chars) + c).encode()) <= L:
                    chars.append(c)
                elif len("".join(chars).encode()) < L:
                    chars.append("a")
            text = "".join(chars)
            assert [tuple(t) for t in tokenize(text)] == byte_tokens(text.encode(), ws), L
            n += 1
    return n


def parse_lengths(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def summary(paths):
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip() and not l.startswith('{"meta"')]
    for p in paths:
        meta = json.loads(open(p, encoding="utf-8").readline())["meta"]
        print(p, json.dumps({k: meta[k] for k in ("net", "backend", "device", "seed", "lengths", "reps")}))
    ok = sum(r["correct"] for r in rows)
    lens = sorted({r["L"] for r in rows})
    blocks = sorted({(r["L"] + 8) // 64 + 1 for r in rows})
    print(f"{ok}/{len(rows)} correct; {len(lens)} distinct lengths {lens[0] if lens else '-'}..{lens[-1] if lens else '-'};"
          f" blocks {blocks[0] if blocks else '-'}..{blocks[-1] if blocks else '-'}; total {sum(r['s'] for r in rows):.0f} s")
    for r in rows:
        if not r["correct"]:
            print("WRONG", json.dumps(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net")
    ap.add_argument("--backend", choices=["numpy", "numpy32", "torch32", "torch64"])
    ap.add_argument("--lengths", default="0-1975", help="e.g. 0-1975 or 0,55,56,1975")
    ap.add_argument("--reps", type=int, default=1, help="messages per length")
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, help="stop after this many new messages (timing)")
    ap.add_argument("--budget-s", type=float, help="start no new message after this many seconds (segmented runs)")
    ap.add_argument("--summary", nargs="+")
    a = ap.parse_args()
    if a.summary:
        return summary(a.summary)

    net = looped.load(a.net)
    tokenize = looped.load_tokenizer(a.net)
    ws = len(tokenize(""))
    n_checked = check_byte_tokens(tokenize, ws, np.random.default_rng(a.seed))

    device = "cpu"
    torch_version = None
    if a.backend.startswith("torch"):
        import torch
        torch_version = torch.__version__
        device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    jobs = [(L, r) for L in parse_lengths(a.lengths) for r in range(a.reps)]
    np.random.default_rng(a.seed).shuffle(jobs)
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            meta_old = json.loads(f.readline())["meta"]
            assert (meta_old["net"], meta_old["backend"], meta_old["seed"]) == (a.net, a.backend, a.seed), meta_old
            done = {(r["L"], r["r"]) for r in map(json.loads, f) if r}
    else:
        meta = {"net": a.net, "backend": a.backend, "device": device, "torch": torch_version, "numpy": np.__version__,
                "python": platform.python_version(), "seed": a.seed, "lengths": a.lengths, "reps": a.reps,
                "n_jobs": len(jobs), "tokenizer_check_texts": n_checked,
                "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(json.dumps({"meta": meta}) + "\n")

    todo = [j for j in jobs if j not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{a.net} {a.backend} on {device}: {len(done)} done, {len(todo)} to run "
          f"(tokenizer check: {n_checked} texts)", flush=True)
    n_ok = n_run = 0
    t_all = time.perf_counter()
    for L, r in todo:
        if a.budget_s is not None and time.perf_counter() - t_all > a.budget_s:
            print(f"budget of {a.budget_s:.0f} s reached: {n_run} run in this segment, "
                  f"{len(todo) - n_run} left; rerun the same command to continue", flush=True)
            break
        msg = message(a.seed, L, r)
        T = np.asarray(byte_tokens(msg, ws), dtype=np.int64)
        R = looped.loops(net["cfg"]["loops"], T.shape[0])
        t0 = time.perf_counter()
        if a.backend.startswith("torch"):
            logits = looped.forward_torch(net, T, R, a.backend)
        else:
            logits = looped.forward_numpy(net, T, R, np.float32 if a.backend == "numpy32" else np.float64)
        dt = time.perf_counter() - t0
        out = looped.emit(net, logits)                   # the network's whole response, as the runner prints it
        ok = out == hashlib.sha256(msg).hexdigest()
        row = {"L": L, "r": r, "R": R, "output": out, "correct": bool(ok), "s": round(dt, 3)}
        if not ok:
            row["message_hex"] = msg.hex()
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        n_run += 1
        n_ok += ok
        print(f"[{n_run}/{len(todo)}] L={L} r={r} R={R} {'ok' if ok else 'WRONG'} {dt:.1f}s "
              f"(total {time.perf_counter() - t_all:.0f}s, {n_ok}/{n_run} correct)", flush=True)


if __name__ == "__main__":
    main()
