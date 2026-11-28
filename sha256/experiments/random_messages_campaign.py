#!/usr/bin/env python3
"""Run a plan of random-message tests (random_messages.py) in segments of at most about two hours.

  python random_messages_campaign.py --plan xtx-float64            one segment (default budget 6,900 s), then exit
  python random_messages_campaign.py --plan xtx-float64 --status   progress of every test in the plan

Each segment works through the plan's tests in order, resuming each one from its JSON-lines file, and stops starting
new messages when the budget is used up (the message in progress finishes, at most about a minute on the longest
messages). Run the same command again to continue. Stopping a segment by force loses at most the message in progress.
Every segment appends one line to random_messages/segments_<plan>.txt and its console output to the test's log.

The plan sets the Python environment and the GPU for each test:
  xtx-float64  ROCm torch on the AMD RX 7900 XTX (HIP device 0), torch64: original, K = 8, K = 8 binary lookup
  rtx-float32  CUDA torch on the NVIDIA RTX 3060 Laptop (CUDA device 0), torch32: K = 8, K = 8 binary lookup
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
N_LENGTHS = 1976                                        # every length 0..1975, one message each

PLANS = {
    "xtx-float64": {"python": ROCM_PY, "env": {"HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"},
                    "tests": [("original_torch64_all_lengths", "..", "torch64"),
                              ("k8_torch64_all_lengths", "../limbs/k8", "torch64"),
                              ("k8_bp_torch64_all_lengths", "../limbs/k8_bp", "torch64")]},
    "rtx-float32": {"python": sys.executable, "env": {"CUDA_VISIBLE_DEVICES": "0"},
                    "tests": [("k8_torch32_all_lengths", "../limbs/k8", "torch32"),
                              ("k8_bp_torch32_all_lengths", "../limbs/k8_bp", "torch32")]},
}


def progress(name):
    path = os.path.join(OUT, name + ".jsonl")
    if not os.path.exists(path):
        return 0, 0
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()][1:]
    return len(rows), sum(r["correct"] for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, choices=sorted(PLANS))
    ap.add_argument("--budget-s", type=float, default=6900.0)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    plan = PLANS[a.plan]
    if a.status:
        for name, net, backend in plan["tests"]:
            n, ok = progress(name)
            print(f"{name}: {n}/{N_LENGTHS} run, {ok} correct, {n - ok} wrong")
        return

    env = dict(os.environ, PYTHONUNBUFFERED="1", **plan["env"])
    t0 = time.time()
    seg = {"plan": a.plan, "start": time.strftime("%Y-%m-%d %H:%M:%S"), "budget_s": a.budget_s, "tests": {}}
    for name, net, backend in plan["tests"]:
        before = progress(name)[0]
        if before >= N_LENGTHS:
            continue
        left = a.budget_s - (time.time() - t0)
        if left <= 0:
            break
        with open(os.path.join(OUT, f"log_{name}.txt"), "a", encoding="utf-8") as log:
            log.write(f"=== segment {seg['start']} (plan {a.plan}, budget {left:.0f} s)\n")
            log.flush()
            rc = subprocess.call([plan["python"], os.path.join(HERE, "random_messages.py"), "--net", net,
                                  "--backend", backend, "--lengths", f"0-{N_LENGTHS - 1}",
                                  "--out", os.path.join("random_messages", name + ".jsonl"),
                                  "--budget-s", f"{left:.0f}"], cwd=HERE, env=env, stdout=log,
                                 stderr=subprocess.STDOUT)
        after, ok = progress(name)
        seg["tests"][name] = {"run": after - before, "total": after, "correct": ok, "exit": rc}
        if rc != 0 or after < N_LENGTHS:
            break
    seg["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    seg["seconds"] = round(time.time() - t0)
    with open(os.path.join(OUT, f"segments_{a.plan}.txt"), "a", encoding="utf-8") as f:
        f.write(json.dumps(seg) + "\n")
    print(json.dumps(seg))


if __name__ == "__main__":
    main()
