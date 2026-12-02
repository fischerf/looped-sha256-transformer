#!/usr/bin/env python3
"""Failure rates of the noise tests on a finer grid: half-decade levels, 10 seeds x 4 texts = 40 runs per level.

  python failure_rates.py --workers 8            # run or resume the whole plan (failure_rates/rates.jsonl)
  python failure_rates.py --only k4 k4_ts        # only these networks
  python failure_rates.py --summary              # table with 95 % Wilson intervals, and the check below

robustness.py reports, on a decade grid with 12 runs per level, the largest level at which every run is correct. That
resolves a tolerance to one decade at best. This script measures the fraction of correct runs instead, with the same
forward pass, the same noise and the same texts (robustness.job_A: activation noise; robustness.job_D: relative weight
noise on the nonzero weights). Seeds 0-2 at a decade level are exactly the 12 runs of robustness.py, so each such
level contains the earlier result; --summary checks this against results_<net>_n4.json.

Levels are 10 ** (h / 2) for integer h. For every network and noise type the script starts one decade below the
threshold of results_<net>_n4.json, goes up in half-decades until no run is correct, and goes down from the start
until every run is correct. A file failure_rates/STOP ends the run after the current level.
"""
import argparse
import json
import math
import multiprocessing
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "failure_rates")
OUT = os.path.join(OUT_DIR, "rates.jsonl")
TEXTS = ["abc", "", "Grüße aus München", "x" * 120]          # set R, as in robustness.py
KINDS = {"A": "A_activation_noise", "D": "D_weight_noise"}

# The cells whose one-decade gains rest on few runs come first, then the limb family, then the wide limbs.
PLAN = ([("k4", "D"), ("k4_ts", "D"), ("k1_ts", "A"), ("k1_ts_rq", "A"), ("k2", "A"), ("k2_ts", "A")]
        + [(f"k{k}{v}", kind) for k in (8, 4, 2, 1) for v in ("", "_ts", "_ts_rq") for kind in "AD"]
        + [("k16", "A"), ("k16", "D"), ("k32", "A"), ("original", "A")])


def net_dir(name):
    return os.path.join(HERE, "..") if name == "original" else os.path.join(HERE, "..", "limbs", name)


def decade_results(name, kind):
    """{exponent: fraction correct} of robustness.py for this network and noise type."""
    d = json.load(open(os.path.join(HERE, f"results_{name}_n4.json")))
    return {int(k[2:]): v for k, v in d[KINDS[kind]].items()}


def threshold(name, kind):
    """Exponent of the largest decade level at which robustness.py found every run correct (None: none)."""
    fr, e, best = decade_results(name, kind), -16, None
    while fr.get(e) == 1.0:
        best, e = e, e + 1
    return best


def wilson(k, n, z=1.959964):
    p = k / n
    c = p + z * z / (2 * n)
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - w) / (1 + z * z / n), (c + w) / (1 + z * z / n)


def load_rows():
    rows = {}
    if os.path.exists(OUT):
        for line in open(OUT, encoding="utf-8"):
            r = json.loads(line)
            if "net" in r and "h" in r:
                rows[(r["net"], r["kind"], r["h"])] = r
    return rows


def level_text(h):
    return f"{10.0 ** (h / 2):.2e}"


def summary():
    rows = load_rows()
    done = []
    for job in PLAN:
        if job not in done and any(k[:2] == job for k in rows):
            done.append(job)
    mismatches = 0
    for name, kind in done:
        fr = decade_results(name, kind)
        print(f"\n{name}  {KINDS[kind]}   (robustness.py: 12/12 up to "
              f"{'below the grid' if threshold(name, kind) is None else '1e%+d' % threshold(name, kind)})")
        for h in sorted(h for (n, k, h) in rows if (n, k) == (name, kind)):
            r = rows[(name, kind, h)]
            lo, hi = wilson(r["correct"], r["n"])
            line = f"  {level_text(h):>9s}  {r['correct']:2d}/{r['n']}  [{lo:.2f}, {hi:.2f}]"
            if h % 2 == 0 and h // 2 in fr:                    # the 12 runs of robustness.py are seeds 0-2 here
                old = round(fr[h // 2] * 12)
                new = sum(ok for _, s, ok in r["ok"] if s < 3)
                line += f"   seeds 0-2: {new}/12, robustness.py: {old}/12" + ("" if old == new else "   MISMATCH")
                mismatches += old != new
            print(line)
    print(f"\n{len(done)} of {len(dict.fromkeys(PLAN))} network / noise pairs have data; "
          f"{mismatches} mismatches with robustness.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--only", nargs="*", help="network names (default: the whole plan)")
    ap.add_argument("--max-levels", type=int, default=0, help="stop after this many new levels (0: no limit; for tests)")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary()

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"                                    # inherited by the workers before they load numpy
    import numpy as np
    import robustness as rb

    os.makedirs(OUT_DIR, exist_ok=True)
    rows = load_rows()
    out = open(OUT, "a", encoding="utf-8")
    out.write(json.dumps({"meta": {"texts": TEXTS, "seeds": a.seeds, "workers": a.workers, "numpy": np.__version__,
                                   "python": platform.python_version(),
                                   "started": time.strftime("%Y-%m-%d %H:%M:%S")}}, ensure_ascii=False) + "\n")
    out.flush()
    new_levels, stop = 0, os.path.join(OUT_DIR, "STOP")
    n_runs = len(TEXTS) * a.seeds

    def measure(pool, name, kind, h):
        """The row of level h: from the file, or measured now. None: the run was stopped."""
        nonlocal new_levels
        if (name, kind, h) in rows and rows[(name, kind, h)]["n"] == n_runs:
            return rows[(name, kind, h)]
        if os.path.exists(stop) or (a.max_levels and new_levels >= a.max_levels):
            return None
        lvl, t0 = 10.0 ** (h / 2), time.time()
        jobs = [(ti, s) for ti in range(len(TEXTS)) for s in range(a.seeds)]
        if kind == "A":
            oks = pool.starmap(rb.job_A, [(TEXTS[ti], s, lvl) for ti, s in jobs])
        else:
            oks = pool.starmap(rb.job_D, [(s, lvl, TEXTS[ti]) for ti, s in jobs])
        r = {"net": name, "kind": kind, "h": h, "level": lvl, "n": n_runs, "correct": int(sum(oks)),
             "ok": [[ti, s, bool(ok)] for (ti, s), ok in zip(jobs, oks)], "seconds": round(time.time() - t0, 1)}
        rows[(name, kind, h)] = r
        out.write(json.dumps(r) + "\n")
        out.flush()
        new_levels += 1
        print(f"{time.strftime('%H:%M:%S')}  {name:9s} {kind}  {level_text(h):>9s}  {r['correct']:2d}/{n_runs}  "
              f"{r['seconds']:7.1f} s", flush=True)
        return r

    for name, kind in dict.fromkeys(PLAN):
        if a.only and name not in a.only:
            continue
        t = threshold(name, kind)
        if t is None:
            print(f"{name} {kind}: no level of robustness.py is fully correct; skipped", flush=True)
            continue
        pool = multiprocessing.get_context("spawn").Pool(a.workers, initializer=rb._init_worker,
                                                         initargs=(net_dir(name),))
        h0 = 2 * t - 2
        h, r = h0, measure(pool, name, kind, h0)
        while r is not None and r["correct"] > 0 and h < -2:   # up, until no run is correct
            h += 1
            r = measure(pool, name, kind, h)
        h, low = h0, rows.get((name, kind, h0))
        while r is not None and low is not None and low["correct"] < n_runs and h > -34:   # down, until all are
            h -= 1
            low = measure(pool, name, kind, h)
        pool.close()
        pool.join()
        if r is None or low is None:
            print("stopped", flush=True)
            break
    else:
        print("plan complete", flush=True)
    out.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
