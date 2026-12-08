# SHA-256 as a hand-written looped transformer

A looped transformer that computes SHA-256 of a text bit-exactly, with every weight set by a formula in
[`build.py`](build.py), and no training. It is written in the format of the networks of
[Looped Weight-Space Programming](https://github.com/mbzuai-oryx/LoopedWSP), and it runs on their unchanged generic
runner, which this repository includes as the submodule [`external/LoopedWSP`](../external/LoopedWSP)
(`weights/more_networks/runner/looped.py`; run `git submodule update --init` after cloning).

```bash
python build.py                                   # writes network.json, weights.npz, tokenizer.py
python -I ../external/LoopedWSP/weights/more_networks/runner/looped.py . example_input.txt
python check.py                                   # 26 texts against hashlib (block boundaries, UTF-8, random)
python check.py --trace "abc"                     # a..h of the bit lanes against a reference after every loop
python check.py --fixed-point                     # identical readout at R, 2R and 4R loops
python check.py --padding                         # the padded message the network builds, 251 lengths up to 1,975 B
python bench.py                                   # speed of one hash: CPU, GPU, hashlib, pure Python
python batch/bench_batch.py                       # throughput: 1,024 messages; conventional SHA-256 on GPU and CPU
```

Needs Python 3 and numpy. Use the float64 backends (`numpy`, `torch64`); see "Precision" below.

## At a glance

| | |
|---|---|
| Architecture | one shared block of 4 layers (attention + ReLU MLP, no norm), d_model 353 |
| Heads per layer | 15, 1, 0, 4 |
| MLP widths | 251, 159, 17, 32 |
| Weights | 1,250,802 entries, 22,079 nonzero |
| Loops | R = 64 · ⌈n / 64⌉ = 64 · (number of blocks + 1), n = bytes + 73 |
| One loop | one SHA-256 compression round |
| Input | any UTF-8 text up to 1,975 bytes (the position table holds 2,048 positions); the streaming variant [`limbs/k8_st`](limbs/README.md#streaming-variant---stream-folder-k8_st) hashes longer messages in chunks, one call per chunk |
| Output | the 64 hex digits, written by 64 workspace tokens |
| Tested | 26 of 26 texts from 0 to 207 bytes, plus 5 benchmark texts up to 600 bytes (10 blocks), identical to `hashlib.sha256`; the padded message for 251 lengths up to the maximum; one random message for every length from 0 to 1,975 bytes in float64 (runner's `torch64`, RX 7900 XTX), 1,976 of 1,976 correct (`experiments/random_messages/original_torch64_all_lengths.jsonl`) |

## Tokens

`tokenizer.py` writes one token per UTF-8 byte (fields: byte, position, slot 0), then the same 73 blank workspace
tokens for every text (byte 256, position, slot 1 + j). The network writes into them:

| Workspace token j | Role |
|---|---|
| 0 | the padding byte 0x80. Its position is L, the length of the message, so its position bits are L. |
| 1 … 71 | zero padding and the 8 length bytes (big-endian 8L), which these tokens compute themselves |
| ≥ 9 | an "end" flag: a block whose first byte would land here does not exist |
| 9 … 72 | the 64 output slots, one hex digit each |
| 41 … 72 | the 32 **bit lanes**: lane i holds bit i of every 32-bit word |

A token can have several roles because each role uses its own residual dimensions. 73 = 9 + 64 makes the generic
loop rule give exactly one spare block: ⌈(L + 73) / 64⌉ = ⌈(L + 9) / 64⌉ + 1.

## One loop = one round

The 32 lanes work in parallel like SIMD lanes. Each lane holds bit i of a..h, H0..H7, the last 15 message-schedule
words, the precomputed next word, a one-hot round counter (64 dims), a byte pointer and a "done" bit.

**Layer 0: gather the operands.**
- 12 attention heads rotate words across the lanes. Lane i reads lane (i + r) mod 32 through keys
  (cos θ, sin θ), θ = 2πi/32, and queries rotated by 2πr/32. This gives ROTR 6/11/25 of e (Σ1), ROTR 2/13/22 of a
  (Σ0), and ROTR 7/18 plus SHR 3 of W[t−14] (σ0), and ROTR 17/19 plus SHR 10 of W[t−1] (σ1). SHR reads a masked
  copy of the word that is zero in the low lanes, so the shifted-in bits are zero.
- One head fetches the message byte at position ptr + (3 − i div 8): score −β(p − target)², with pos and pos² in
  the key.
- One head reads the end flag at position ptr.
- One head reads L from workspace token 0.
- The MLP computes Σ0, Σ1, σ0, σ1 (parity of three bits: s − 2·relu(s−1) + 2·relu(s−2)), Ch and Maj. It selects
  W[t] (the message bit in rounds 0–15, otherwise the precomputed word) and K[t] (an AND of the round one-hot with
  the lane's 64 constant bits). It also advances the round counter and the pointer, sets "done", and writes the
  length bytes.

**Layer 1: all additions mod 2³² at once.** One causal head, in which lane i weighs lanes j ≤ i by 2^j (score
β + j·ln 2). For every sum, it hands lane i the value S_i / (2^(i+1) − 1), where S_i = Σ_{j≤i} count_j · 2^j is the
sum of the low i + 1 bits of all operands. Bit i of the sum is ⌊S_i / 2^i⌋ mod 2 = Σ_k (−1)^(k+1) [S_i ≥ k·2^i].
The MLP builds this from steps that output exactly 0 or 1 within ±0.25 of an integer, so rounding errors never
accumulate. Nine sums are done this way, so no carry ever propagates from loop to loop:

| Sum | Operands |
|---|---|
| a′ | h + Σ1 + Ch + K[t] + W[t] + Σ0 + Maj (+ H0 in round 63) |
| e′ | d + h + Σ1 + Ch + K[t] + W[t] (+ H4) |
| b′ … h′ | a … g (+ H1 … H7 in round 63) |
| W[t+1] | σ1(W[t−1]) + W[t−6] + σ0(W[t−14]) + W[t−15] |

Because H joins the sums in round 63, the registers of the last round already hold the new H, which is the next
block's initial a..h. The same MLP commits the round: a..h, the schedule window and the masked copies.

**Layer 2:** in round 63 of a real block, H ← a..h.

**Layer 3:** each output slot reads the 4 bits of its hex digit from 4 lanes (4 heads), and the MLP selects its
word H_k. The linear readout writes "" everywhere except the 64 slots.

**Stopping.** At round 0 of each block, the end flag at position 64b says whether the block exists. Once it does
not, "done" stays set and H no longer changes, so any R ≥ 64 · blocks gives the same answer.

## Precision

The carry sums reach 8 · 2³² ≈ 2³⁵ and are compared at a resolution of 1. That needs float64. The `numpy32` and
`torch32` backends produce wrong digits. In float64 the bits stay exactly 0 or 1 across all loops
(`check.py --trace` prints the largest deviation, which is 0).

float64 alone is not a guarantee. Each step of the bit extraction is a pair of ReLU units whose pre-activations reach
about 10¹⁰–10¹¹. Their difference is exactly 0 or 1 only when the two are summed next to each other, so the exactness
also depends on the order in which a matrix product sums its terms. On numpy, torch CPU, CUDA and ROCm the result was
exact. However, the same network with its MLP units merely permuted gives wrong digests, and so does any relative
change of the weights from 10⁻¹⁶ up. One rounding step in one weight can be enough: with a single weight moved to
its float64 neighbour, 54 of 100 weights of the step units give a wrong digest
([`experiments/single_weight_probe.py`](experiments/single_weight_probe.py)). The network also tolerates additive noise of only about 10⁻¹⁴ per layer.
[`experiments/`](experiments/) has these measurements. [`limbs/`](limbs/) has a redesign that splits the additions
into limbs of K bits. At K = 8 it tolerates about 10⁶ times more activation noise, it passes every tested reordering of
the summation, it survives a dense change of basis, and it is exact in float32 (with fused GPU attention only up to 1,665
bytes; the binary-lookup variant `limbs/k8_bp` lifts that limit).
The paper, [`../paper/main.tex`](../paper/main.tex), reports all results and discusses what this is useful for.

## Speed

All measurements ran on one machine: an Intel Core i7-11800H CPU (8 cores, 16 threads), an NVIDIA RTX 3060 Laptop GPU
(6 GB, torch 2.8 with CUDA 12.6) and an AMD Radeon RX 7900 XTX (24 GB, torch 2.9.1 with ROCm 7.2.1 for Windows, in
its own venv). Every hash in every table was checked against hashlib and was correct.

### One hash at a time (latency)

`python bench.py`. The table shows the wall time per hash with the network already loaded. Each transformer backend
ran once per length, and each GPU was warmed up first. float32 is not in the table because it does not work (see the
note below the table).

| | 3 B | 55 B | 119 B | 247 B | 600 B | 1,200 B | 1,975 B (max) |
|---|---:|---:|---:|---:|---:|---:|---:|
| loops R (transformer) | 128 | 128 | 192 | 320 | 704 | 1,280 | 2,048 |
| **Conventional SHA-256** | | | | | | | |
| hashlib (C, OpenSSL) | 0.69 µs | 0.68 µs | 0.71 µs | 0.78 µs | 0.99 µs | 1.36 µs | 1.77 µs |
| SHA-256 in pure Python | 163 µs | 168 µs | 336 µs | 677 µs | 1.7 ms | 3.1 ms | 5.1 ms |
| **Transformer** | | | | | | | |
| transformer, numpy CPU float64 | 0.44 s | 0.82 s | 3.46 s | 10.7 s | 89.2 s | – | – |
| transformer, torch CPU float64 | 0.73 s | 0.90 s | 1.50 s | 3.96 s | 23.7 s | 137 s | 616 s |
| transformer, RTX 3060 Laptop float64 | 0.70 s | 0.70 s | 1.12 s | 1.73 s | 8.73 s | 43.2 s | 137 s |
| transformer, **RX 7900 XTX float64** | 0.54 s | 0.54 s | 0.79 s | 1.26 s | 2.64 s | 8.64 s | 33.3 s |
| factor RX 7900 XTX / hashlib | ×8e5 | ×8e5 | ×1e6 | ×2e6 | ×3e6 | ×6e6 | ×2e7 |
| counted FLOPs per hash | 8.2e9 | 1.4e10 | 3.2e10 | 9.4e10 | 4.9e11 | 2.0e12 | 6.2e12 |

- The transformer is a million to a hundred million times slower than hashlib. Even on the fastest GPU it is still
  thousands of times slower than SHA-256 written in plain Python. That is expected: every loop runs attention over
  all n tokens, so the cost grows as O(n² · R) = O(n³), while SHA-256 itself is linear and runs a few dozen integer
  operations per round.
- For short texts the GPUs gain little. 128 loops of about a hundred small GPU operations each are bound by the cost of launching them.
- For long texts the GPUs pull ahead, and the gap grows with the length. At 1,975 bytes the RX 7900 XTX is 18× faster
  than torch on the CPU, and 4× faster than the RTX 3060 Laptop, whose float64 units are much weaker. It reaches
  about 190 GFLOP/s, counted densely, against about 45 for the RTX 3060 Laptop and 10 for the CPU.
- Note on float32 (`--backend torch32` or `numpy32`): not in the table, because the network needs float64 (see
  "Precision"). On the RTX 3060 Laptop every float32 hash was wrong, at every length. On the RX 7900 XTX the
  runner's float32 path did not produce a result within 7 minutes and was stopped.
- Longer data. The position table ends at 2,048 tokens. With a larger one the same design would work, but the O(n³)
  cost decides. By the runner's FLOP count, 10 KB would need 4e14 FLOPs (about 40 minutes on the RX 7900 XTX at the
  rate above), 100 KB 3e17 (weeks), and 1 MB 3e20 (decades). The runner refuses anything above 5e15 FLOPs, about
  23 KB. The cubic cost is not inherent to SHA-256. It comes from running all n tokens through every loop, although
  only the 73 workspace tokens do any work. A design that kept only the current block in the context would be linear
  in the length.

### Batches (throughput)

A GPU is built for many independent tasks at once. [`batch/bench_batch.py`](batch/) therefore hashes a batch of
**1,024 messages of 600 bytes** each (10 blocks per message) and gives the CPU just as many independent hashes for
its cores. All GPU work ran on the RX 7900 XTX. The methods fall into two groups:

**Conventional SHA-256.** The ordinary algorithm, the way hashlib computes it, with no neural network involved.
- *hashlib*: Python's standard library, on the CPU.
- *OpenSSL*: the C library behind hashlib, run directly with 1, 8 or 16 CPU threads (OpenMP). It uses the CPU's SHA
  instructions.
- *Conventional SHA-256 on the GPU*: the same ordinary algorithm, written as a GPU program in HIP, which is AMD's
  counterpart to CUDA ([`batch/sha256_hip.hip`](batch/sha256_hip.hip)). Think of it as hashlib for the GPU. It is
  optimised in the style of hashcat: one GPU thread per message, the rounds fully unrolled, and the state in
  registers.

**Transformer.** The looped transformer of this folder: the same generic forward as the runner, with a batch
dimension added, in float64.

**Conventional SHA-256, 1,024 messages of 600 bytes:**

| Method | Batch time | Hashes/s | Latency p50 | Latency p95 | Batch time, with transfer | Hashes/s, with transfer |
|---|---:|---:|---:|---:|---:|---:|
| Conventional SHA-256 on the GPU (HIP), RX 7900 XTX | 137 µs | 7,463,557 | 137 µs | 188 µs | 641 µs | 1,596,508 |
| OpenSSL, CPU, 16 threads | 306 µs | 3,342,037 | 131 µs | 256 µs | – | – |
| OpenSSL, CPU, 8 threads | 340 µs | 3,011,765 | 157 µs | 301 µs | – | – |
| OpenSSL, CPU, 1 thread | 684 µs | 1,498,171 | 369 µs | 793 µs | – | – |
| hashlib, CPU, 16 Python processes | 1.37 ms | 747,064 | 359 µs | 1.44 ms | – | – |
| hashlib, CPU, 1 Python process | 1.07 ms | 952,780 | 566 µs | 1.14 ms | – | – |

**Transformer, the same 1,024 messages:**

| Method | Batch time | Hashes/s | Latency p50 | Latency p95 | Batch time, with transfer | Hashes/s, with transfer |
|---|---:|---:|---:|---:|---:|---:|
| Transformer, RX 7900 XTX, float64 | 1,524 s | 0.67 | 952 s | 1,524 s | 1,524 s | 0.67 |
| *for comparison: hashlib, CPU, 1 Python process* | *1.07 ms* | *952,780* | *566 µs* | *1.14 ms* | – | – |

How the numbers were taken:
- *Batch time* is the median over the repeated runs. The GPU program and OpenSSL ran 1,000 times, hashlib 300 times,
  and the transformer once.
- *Latency* is the time from the start of the batch until a hash's digest is available. On the CPU, hashes finish one
  after another. In one GPU launch, they all finish together. The transformer ran in 4 sub-batches of 256, which were
  done after 380, 762, 1,143 and 1,524 s.
- *With transfer* adds copying the messages to the GPU and the digests back. The CPU has nothing to transfer.

**Conventional SHA-256 only, larger batches** up to 1,048,576 messages (629 MB), with
`python batch/bench_batch.py --scaling-only`. The transformer is left out: at 1.5 s per hash, 65,536 messages would
take it more than a day. Hashes/s:

| Batch size | GPU (HIP), data already in VRAM | GPU (HIP), with transfer | OpenSSL, CPU, 16 threads | hashlib, CPU, 1 process |
|---:|---:|---:|---:|---:|
| 1,024 | 7,293,447 | 1,505,218 | 3,103,030 | 1,016,327 |
| 8,192 | 59,190,751 | 3,325,755 | 3,503,550 | 917,414 |
| 65,536 | 207,786,937 | 3,865,724 | 4,152,710 | 990,865 |
| 262,144 | 400,403,238 | 4,076,414 | 4,076,566 | 907,508 |
| 1,048,576 | **640,469,094** | 4,135,819 | 4,079,967 | 1,031,015 |

Every digest was correct at every size. This is a separate run from the tables above. At small batches the numbers
vary by up to about 30 % between runs (for example, OpenSSL with 16 threads at 1,024 messages: 3.1 and 3.3 million).

What the batches show about the transformer:
- **It is about 1.4 million times slower than hashlib, even with a batch.** hashlib in one Python process hashes about
  950,000 of these messages per second. The batched transformer on the RX 7900 XTX does 0.67, which is 1.5 s per
  hash. Batching helps it only 1.8× over a single hash (2.64 s), because its attention is limited by memory bandwidth,
  not by arithmetic. More data in VRAM does not help it: 1,048,576 messages would take it about 18 days.

What they show about conventional SHA-256, GPU against CPU:
- **1,024 messages are too few for the GPU.** The GPU program takes about 137 µs whether it hashes 32 or 8,192
  messages: that is the launch and the synchronisation, not the computation.
- **With the data already in VRAM, the GPU wins by far.** At 1,048,576 messages it reaches 640 million hashes/s
  (384 GB/s of message data). That is about 620× hashlib and 157× OpenSSL on all CPU cores.
- **With transfer, the link decides.** In this machine the RX 7900 XTX is connected over Thunderbolt 3, which moves
  about 2.5 GB/s from host to GPU. That caps the GPU at about 4.1 million hashes/s for 600-byte messages. This is 4×
  hashlib, but no more than OpenSSL on all 16 threads. At 1,024 messages the CPU is even faster, because each
  transfer also has a fixed cost. A card in a PCIe 4.0 x16 slot would have roughly ten times the bandwidth; we did
  not measure that.
- **For the CPU, 1,024 hashes is a small batch too.** 16 threads are only 2.2× faster than one, because starting and
  joining the threads costs about as much as the work. In Python, a pool of 16 processes is even slower than one
  process: the messages between the processes cost more than the hashing.

More detail, and how to run it: [`batch/README.md`](batch/README.md).

## What it is not

It computes SHA-256 forward. It does not invert it: the network is piecewise linear with a zero gradient almost
everywhere, and a preimage is as hard to find through it as through any other implementation of SHA-256.
