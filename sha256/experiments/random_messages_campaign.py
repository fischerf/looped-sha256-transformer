#!/usr/bin/env python3
"""Run a plan of random-message tests (random_messages.py) in short segments with cooling pauses.

  python random_messages_campaign.py --plan xtx-float64                   segments until the plan is done
  python random_messages_campaign.py --plan xtx-float64 --segments 1      one segment, then exit
  python random_messages_campaign.py --plan xtx-float64 --status          progress of every test in the plan

A segment works through the plan's tests in order, resuming each one from its JSON-lines file, and stops starting
new messages when its budget is used up (the message in progress finishes: at most about a minute on the longest
messages). After each segment the GPU rests for --pause-s seconds. The plan's defaults: on the RX 7900 XTX 20-minute
segments and 1-minute pauses, because the card runs too hot otherwise (the user's instruction, 2026-11-28).
To stop after the current segment, create random_messages/STOP (it is removed at the next start); stopping by force
loses at most the message in progress. Run the same command again to continue.
Every segment appends one line to random_messages/segments_<plan>.txt and its console output to the test's log.

The plan sets the Python environment and the GPU for each test:
  xtx-float64  ROCm torch on the AMD RX 7900 XTX (HIP device 0), torch64: samples of 13 lengths for K = 8 and K = 8
               binary lookup, then the original over every length (the user's decision, 2026-11-28: the original
               over every length, K = 8 and K = 8 binary lookup in float64 only as samples)
  rtx-float32  CUDA torch on the NVIDIA RTX 3060 Laptop (CUDA device 0), torch32: the same 13 sample lengths for
               K = 8 and K = 8 binary lookup (the user's decision, 2026-11-28: float32 only as samples; the stopped
               sweep over every length, k8_torch32_all_lengths.jsonl with 18 messages, is kept as it is)
(the runner's torch32 backend does not finish on ROCm: a 3-byte message ran for 5 minutes without a result).
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "random_messages")
ROCM_PY = os.path.expanduser(os.path.join("~", ".venvs", "torch-rocm", "Scripts", "python.exe"))
ALL = "0-1975"                                          # every length, one message each
# Samples: block boundaries (55/56, 119/120 bytes), the middle, and the range where K = 8 fails in fused float32
# (correct up to 1,600 bytes, wrong from 1,694). The message for a length is the same in every test (same seed).
SAMPLES = "0,1,55,56,64,119,120,600,1000,1600,1694,1800,1975"

PLANS = {
    "xtx-float64": {"python": ROCM_PY, "env": {"HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"},
                    "budget_s": 1200, "pause_s": 60,
                    "tests": [("k8_torch64_samples", "../limbs/k8", "torch64", SAMPLES),
                              ("k8_bp_torch64_samples", "../limbs/k8_bp", "torch64", SAMPLES),
                              ("original_torch64_all_lengths", "..", "torch64", ALL)]},
    "rtx-float32": {"python": sys.executable, "env": {"CUDA_VISIBLE_DEVICES": "0"},
                    "budget_s": 6900, "pause_s": 0,
                    "tests": [("k8_torch32_samples", "../limbs/k8", "torch32", SAMPLES),
                              ("k8_bp_torch32_samples", "../limbs/k8_bp", "torch32", SAMPLES)]},
}


def n_jobs(spec):
    """Number of lengths in a --lengths spec such as 0-1975 or 0,55,56 (one message per length)."""
    n = 0
    for part in spec.split(","):
        a, _, b = part.partition("-")
        n += int(b or a) - int(a) + 1
    return n


def progress(name):
    path = os.path.join(OUT, name + ".jsonl")
    if not os.path.exists(path):
        return 0, 0
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()][1:]
    return len(rows), sum(r["correct"] for r in rows)


def segment(name_plan, plan, budget_s):
    """One segment; returns True when every test of the plan is complete."""
    env = dict(os.environ, PYTHONUNBUFFERED="1", **plan["env"])
    t0 = time.time()
    seg = {"plan": name_plan, "start": time.strftime("%Y-%m-%d %H:%M:%S"), "budget_s": budget_s, "tests": {}}
    for name, net, backend, lengths in plan["tests"]:
        before = progress(name)[0]
        if before >= n_jobs(lengths):
            continue
        left = budget_s - (time.time() - t0)
        if left <= 0:
            break
        with open(os.path.join(OUT, f"log_{name}.txt"), "a", encoding="utf-8") as log:
            log.write(f"=== segment {seg['start']} (plan {name_plan}, budget {left:.0f} s)\n")
            log.flush()
            rc = subprocess.call([plan["python"], os.path.join(HERE, "random_messages.py"), "--net", net,
                                  "--backend", backend, "--lengths", lengths,
                                  "--out", os.path.join("random_messages", name + ".jsonl"),
                                  "--budget-s", f"{left:.0f}"], cwd=HERE, env=env, stdout=log,
                                 stderr=subprocess.STDOUT)
        after, ok = progress(name)
        seg["tests"][name] = {"run": after - before, "total": after, "correct": ok, "exit": rc}
        if rc != 0:
            seg["error"] = f"{name} exited with {rc}"
            break
        if after < n_jobs(lengths):
            break
    seg["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    seg["seconds"] = round(time.time() - t0)
    with open(os.path.join(OUT, f"segments_{name_plan}.txt"), "a", encoding="utf-8") as f:
        f.write(json.dumps(seg) + "\n")
    print(json.dumps(seg), flush=True)
    if "error" in seg:
        raise SystemExit(seg["error"])
    return all(progress(name)[0] >= n_jobs(lengths) for name, _, _, lengths in plan["tests"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, choices=sorted(PLANS))
    ap.add_argument("--budget-s", type=float, help="seconds per segment (plan default)")
    ap.add_argument("--pause-s", type=float, help="cooling pause after each segment (plan default)")
    ap.add_argument("--segments", type=int, default=0, help="number of segments; 0 = until the plan is done")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    plan = PLANS[a.plan]
    if a.status:
        for name, net, backend, lengths in plan["tests"]:
            n, ok = progress(name)
            print(f"{name}: {n}/{n_jobs(lengths)} run, {ok} correct, {n - ok} wrong")
        return
    budget = a.budget_s if a.budget_s is not None else plan["budget_s"]
    pause = a.pause_s if a.pause_s is not None else plan["pause_s"]
    stop = os.path.join(OUT, "STOP")
    if os.path.exists(stop):
        os.remove(stop)
    k = 0
    while True:
        k += 1
        done = segment(a.plan, plan, budget)
        if done or (a.segments and k >= a.segments):
            break
        print(f"pause {pause:.0f} s ({time.strftime('%H:%M:%S')})", flush=True)
        t_end = time.time() + pause
        while time.time() < t_end and not os.path.exists(stop):
            time.sleep(5)
        if os.path.exists(stop):
            print("STOP found: ending", flush=True)
            break


if __name__ == "__main__":
    main()
