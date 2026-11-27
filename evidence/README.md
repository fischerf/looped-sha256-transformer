# Evidence

Everything needed to check the results behind the paper [`../paper/main.tex`](../paper/main.tex): code, weights,
raw measurements, environment, test protocols and history. All measurements so far come from one machine: an Intel
Core i7-11800H, an NVIDIA RTX 3060 Laptop GPU, and an AMD Radeon RX 7900 XTX connected over Thunderbolt 3, running
Windows 11.

| Evidence | Content | Where |
|---|---|---|
| Source code | Builders of every network, the runner, tests, benchmarks, experiments | [`../sha256/`](../sha256/): `build.py`, `limbs/build_limbs.py`, `check.py`, `bench.py`, `batch/`, `experiments/`. Runner: `weights/more_networks/runner/` of Looped Weight-Space Programming, in the submodule [`../external/LoopedWSP`](../external/LoopedWSP), pinned to upstream commit `2752cd9` |
| Weights | The exact parameters of every network, as written by the builders; the ONNX exports in [`../onnx/models/`](../onnx/models/) | `../sha256/weights.npz` (original) and `../sha256/limbs/k*/weights.npz` (K = 32 … 1, and the variants `k<K>_ts`, `k<K>_bp`, `k<K>_ts_bp`), each with `network.json` and `tokenizer.py`. The limb networks also have `dims.json`, which names every residual dimension. Checksums are in [`SHA256SUMS`](SHA256SUMS). |
| Benchmark data | Measured values and raw outputs | [`raw/batch/`](raw/batch/): batch benchmark JSON (1,024 × 600 B, the larger batches, and the transformer's sub-batch calibration). [`raw/console/`](raw/console/): console output of the single-hash benchmarks, the batch run, the original robustness run, and the 600-byte and padding tests. [`../sha256/experiments/results*.json`](../sha256/experiments/): robustness experiments A–E for the original and K = 32, 16, 8. |
| Environment | Python, PyTorch, CUDA, ROCm, compilers, hardware, drivers | [`environment/`](environment/): `python312_cuda_torch.txt` (torch 2.8 + CUDA 12.6) and `venv_rocm_torch.txt` (torch 2.9.1 + ROCm 7.2.1). Each has the OS, CPU, GPUs and drivers, `pip freeze`, the torch build and devices, hipcc, gcc and OpenSSL. Also the ROCm install log. Re-create with [`capture_environment.py`](capture_environment.py). |
| Tests | Comparison against hashlib | [`tests/`](tests/): dated protocols of every correctness test (the 26-text suite, 251 padding lengths, the fixed point, the round-by-round trace, float32 localisation, the limb networks in float64 and float32). Re-run with [`run_tests.py`](run_tests.py). |
| Development history | Changes and experiments | This public repository starts from a single commit (2026-11-27). The work was done in a private repository whose history is not published; the dated protocols and logs name commit hashes of that history (the initial commit `042a215`, later rewritten to `8e2db66` with the same code, after a git-host account name that `pip freeze` had written into `environment/python312_cuda_torch.txt` was removed). The logs in [`raw/console/`](raw/console/), the environment records and the K = 1 partial log predate a restart of that private repository on 2026-11-26: they show the runner under its old path `weights/more_networks/runner/`. The test suite was rerun after the restart, through the submodule, with results identical to the run before it (only start times and durations differ). Every file listed in [`SHA256SUMS`](SHA256SUMS) (weights, results, protocols, environment records) is byte-identical to the private repository's. |
| Technical description | Architecture and how it works | [`../sha256/README.md`](../sha256/README.md) (the original network, precision, speed), [`../sha256/limbs/README.md`](../sha256/limbs/README.md) (the limb family), [`../sha256/batch/README.md`](../sha256/batch/README.md) (the batch benchmark), [`../paper/`](../paper/) (the paper, its literature notes and the publishing checklist) |

Not included, but reproducible:
- The compiled benchmark programs (`sha256_hip.exe`, `sha256_cpu.exe`), which `batch/bench_batch.py` builds from source.
- The generated message files, which come from fixed seeds.
- The 629 MB message file of the largest batch.

All outputs were checked: none of them contains user names or local home paths.

## Which file backs which claim

Paper sections are named by title. Paths are relative to the repository root; the experiment scripts and their
outputs are in `sha256/experiments/`, the networks in `sha256/` and `sha256/limbs/`.

| Claim (paper section) | Status | Backed by |
|---|---|---|
| Exact SHA-256 in float64 on 4 runtimes and 2 GPU vendors, original network (The construction) | measured | `evidence/tests/`, `evidence/raw/` |
| Original fails silently in float32, first error at round 0 (The straightforward construction) | measured | `evidence/tests/*localize_float32.txt` |
| Robustness A, B, B2, D, E of the original and K = 32 … 1 (The limb dial) | measured, 4 texts × 3 seeds | `results_<net>_n4.json`, `log_k2_n4.txt`, `log_k1_n4.txt`, `log_k1_n4_interrupted.txt`; earlier runs on 1 text: `results*.json` |
| K = 8 exact in float32, including fused GPU attention, up to 674 bytes (The limb dial) | measured: 12 texts with numpy (7 short, 5 of 60 to 674 bytes), 3 texts with fused GPU attention | `evidence/tests/*limbs*` (numpy; the 5 longer texts were rerun on 2026-11-27 with seeded messages), `sha256/limbs/README.md` (GPU) |
| Original: one weight changed by one rounding step can break the digest: 54 of 100 step-unit weights, 10 of 150 block weights, 0 of 50 embedding entries (The straightforward construction) | measured, 300 weights × 2 texts | `single_weight_probe.py`, `single_weight_probe_original.json`, `log_single_weight_probe.txt` |
| K = 16 in float32 depends on the backend: `numpy32` 0/4 and 0/4, torch on the CPU 4/4 and 3/4; the cause is where the scores are scaled by 1/√dk (The limb dial) | measured, 3 variants × 2 sets of 4 texts; K = 32 and K = 8 as controls | `float32_backends.py`, `float32_backends.json`, `log_float32_backends.txt` |
| ONNX export: K = 8 correct in float64 and float32, original float64 wrong on 8 of 119 messages with default threading and right with 1 thread (The limb dial) | measured with ONNX Runtime 1.32.0 (119 messages up to 1,975 bytes; failures repeated; 1 thread: 117 messages) and a runtime matrix in ONNX Runtime 1.24.1 and 1.32.0 (17 messages × 4 optimization levels × 2 thread settings); onnxruntime-node 1.31.1 (same matrix, plus default options: the original 0/17 at "all", "extended" and with default options; cause: a fused query product, `fusion_probe.py`) | `onnx/models/` (K = 8), `onnx/research_only/` (the original, renamed after the runs; graph byte-identical), `onnx/results/` (`sha256_*.json`, `fragile_original_*.json`, `log_*.txt`, `runtime_matrix_*.json`, `log_fusion_probe.txt`) |
| Noise tolerance saturates (The limb dial) | measured; the cause of the weight-noise plateau not analysed | `results_<net>_n4.json` |
| Precision ladder float64 / float32 / float16 / bfloat16 (Why 16-bit formats fail) | measured, 4 texts per cell | `precision_ladder.json` |
| Causes of the 16-bit failure: position lookup, step units (Why 16-bit formats fail) | measured, 4 texts per K | `precision_probe.py`, `precision_probe_*.json`, `log_precision_probe_complement.txt`, `log_precision_probe_head12_only.txt` (only the fetch head in float64: float16 0/4, bfloat16 3/4, for K = 8 and K = 1) |
| Binary position lookup: K ≤ 4 exact in float16, K = 1 in bfloat16, as predicted (A binary position lookup) | measured, 4 short texts per cell; K = 1 in bfloat16 also on 600 bytes; 1,975 bytes and K = 4 in float16 on long messages not run | `limbs/k*_bp/`, `precision_ladder.json`, `log_precision_ladder_bp.txt`, `log_precision_ladder_bp_long.txt` |
| Cause of the first noise plateau: one-sided clear of the sum and carry dimensions (Why the noise tolerance saturates) | measured (K = 1, 4 texts × 3 seeds; residue for K = 8, 2, 1); the faster-than-linear growth is not explained | `noise_probe.py`, `log_noise_probe_k1.txt`, `noise_probe_k1_1e-06.json`, `residue_probe.py`, `log_residue_probe.txt` |
| Two-sided clear: correct, leftovers stay at σ, one decade more tolerance (A two-sided clear) | measured, 4 texts × 3 seeds | `limbs/k*_ts/`, `results_k<K>_ts_n4.json`, `log_k<K>_ts_n4.txt`, `log_residue_probe_ts.txt` |
| Cause of the second plateau: constant indicators and phase counter (The second plateau) | measured (K = 2 two-sided, σ = 10⁻⁵, 4 texts × 3 seeds) | `log_noise_probe_k2_ts.txt`, `log_noise_probe_k2_ts_detail.txt`, `noise_probe_k2_ts_1e-05*.json` |
| Audit of the 14 LoopedWSP networks: 13 robust, clrs_mst_prim fails in float32 (An audit of other written networks) | measured, 1 input per network | `audit/results.json`, `audit/log_*.txt`, `audit/verify_fragile_2026-11-26.txt`; float32 repeated with the runner's own `numpy32` for the six networks in its format: `audit/verify_float32_runner.py`, `audit/verify_float32_runner_2026-11-27.txt` |
| Speed and batch throughput (Why speed is not the point) | measured | `evidence/raw/batch/`, `evidence/raw/console/`, `sha256/README.md` |
| Interpretability benchmark L0–L3 (Uses) | networks and answer keys built; no method evaluated | `benchmark/` |
| Related work and the novelty claim (Related work); the parameter comparison with Draguns et al.'s model (over 20 billion parameters, per the companion blog post; ours 1,250,802 weight entries) | literature checked against primary sources on 2026-11-26/27 (the blog post on 2026-11-27) | `paper/references.bib`, `paper/literature_notes.md`, `paper/literature_survey_2026-11-27.txt` |
| Re-quantisation, smaller gate, tensor cores, analytic tolerance, random-message tests, training experiments (Future work) | proposed | — |
