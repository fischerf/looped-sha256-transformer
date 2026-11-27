# Batch SHA-256: throughput instead of latency

The speed table in [`../README.md`](../README.md) times one hash at a time. A GPU is built for many independent tasks
at once, so this benchmark hashes a batch of **1,024 messages of 600 bytes each** (10 SHA-256 blocks per message),
and gives the CPU just as many independent hashes to spread over its cores.

## The two groups of methods

**Conventional SHA-256.** The ordinary algorithm, the way hashlib computes it, with no neural network involved.

| Method | What runs |
|---|---|
| hashlib, CPU | Python's standard library: one process, and a pool of 16 processes that already hold the messages |
| OpenSSL, CPU | `SHA256` from OpenSSL, the C library behind hashlib, run directly with 1, 8 or 16 threads (one message per OpenMP iteration). It uses the CPU's SHA instructions. ([`sha256_cpu.c`](sha256_cpu.c)) |
| Conventional SHA-256 on the GPU (HIP) | the same ordinary algorithm, written as a GPU program in HIP, AMD's counterpart to CUDA. Think of it as hashlib for the GPU. It is optimised in the style of hashcat: one GPU thread per message, the 64 rounds fully unrolled, the state in registers, and the padding done on the GPU. ([`sha256_hip.hip`](sha256_hip.hip)) |

**Transformer.**

| Method | What runs |
|---|---|
| Transformer, GPU | the looped transformer in float64, with the same generic forward as `runner/looped.py` (torch64 path) plus a batch dimension ([`transformer_batch.py`](transformer_batch.py)) |

All GPU work ran on an **AMD Radeon RX 7900 XTX** with ROCm 7.2.1 for Windows (torch 2.9.1, hipcc), because the
transformer needs float64 and this card is much faster at float64 than the RTX 3060 Laptop. The card is connected
over Thunderbolt 3. The CPU is an Intel Core i7-11800H (8 cores, 16 threads). Every digest of every method was
checked against `hashlib.sha256`.

## Results: 1,024 messages of 600 bytes

**Conventional SHA-256:**

| Method | Batch time | Hashes/s | Latency p50 | Latency p95 | Batch time, with transfer | Hashes/s, with transfer | Latency p50, with transfer | Latency p95, with transfer | Correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Conventional SHA-256 on the GPU (HIP), RX 7900 XTX | 137 µs | 7,463,557 | 137 µs | 188 µs | 641 µs | 1,596,508 | 641 µs | 842 µs | 1024 / 1024 |
| OpenSSL, CPU, 16 threads | 306 µs | 3,342,037 | 131 µs | 256 µs | – | – | – | – | 1024 / 1024 |
| OpenSSL, CPU, 8 threads | 340 µs | 3,011,765 | 157 µs | 301 µs | – | – | – | – | 1024 / 1024 |
| OpenSSL, CPU, 1 thread | 684 µs | 1,498,171 | 369 µs | 793 µs | – | – | – | – | 1024 / 1024 |
| hashlib, CPU, 16 Python processes | 1.37 ms | 747,064 | 359 µs | 1.44 ms | – | – | – | – | 1024 / 1024 |
| hashlib, CPU, 1 Python process | 1.07 ms | 952,780 | 566 µs | 1.14 ms | – | – | – | – | 1024 / 1024 |

**Transformer:**

| Method | Batch time | Hashes/s | Latency p50 | Latency p95 | Batch time, with transfer | Hashes/s, with transfer | Latency p50, with transfer | Latency p95, with transfer | Correct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transformer, RX 7900 XTX, float64 | 1,524 s | 0.67 | 952 s | 1,524 s | 1,524 s | 0.67 | 952 s | 1,524 s | 1024 / 1024 |
| *for comparison: hashlib, CPU, 1 Python process* | *1.07 ms* | *952,780* | *566 µs* | *1.14 ms* | – | – | – | – | |

For the CPU methods there is nothing to transfer: the messages are already in host memory. The 16-process pool's
time includes sending the work to the processes and getting the digests back.

**What the columns mean.**
- *Batch time*: wall time for all 1,024 hashes, as the median over the repeated runs. The GPU program and OpenSSL ran
  1,000 times each, and hashlib 300 times. The transformer ran once, which took 25 minutes.
- *Hashes/s*: 1,024 divided by the batch time.
- *Latency*: for each hash, the time from the start of the batch until its digest is available. p50 and p95 are
  taken over all hashes of all runs.
  - On the CPU, hashes finish one after another, so latency is spread across the batch.
  - In one GPU launch, all hashes finish together, so the latency is the batch time. Its p50 and p95 come from the
    spread over the repeated runs.
  - The transformer ran in 4 sub-batches of 256 messages each, finishing after 380 s, 762 s, 1,143 s and 1,524 s. Its
    p50 lies between the second and third of these.
- *With transfer*: the messages are copied from pinned host memory to the GPU, the GPU computes, and the digests are
  copied back. For the transformer, this means the token ids (0.08 s) and the written symbols (4 ms). Tokenizing on
  the CPU took another 0.16 s, which is not counted here.

## Conventional SHA-256 only: larger batches

`python bench_batch.py --scaling-only --big-dir <folder>`, up to 1,048,576 messages (629 MB). The transformer is left
out: at 1.5 s per hash, 65,536 messages would take it more than a day. Hashes/s:

| Batch size | GPU (HIP), data already in VRAM | GPU (HIP), with transfer | OpenSSL, CPU, 16 threads | hashlib, CPU, 1 process |
|---:|---:|---:|---:|---:|
| 1,024 | 7,293,447 | 1,505,218 | 3,103,030 | 1,016,327 |
| 8,192 | 59,190,751 | 3,325,755 | 3,503,550 | 917,414 |
| 65,536 | 207,786,937 | 3,865,724 | 4,152,710 | 990,865 |
| 262,144 | 400,403,238 | 4,076,414 | 4,076,566 | 907,508 |
| 1,048,576 | **640,469,094** | 4,135,819 | 4,079,967 | 1,031,015 |

Every digest was correct at every size. This is a separate run from the tables above. At small batches the numbers
vary by up to about 30 % between runs.

## What it shows

**The transformer against hashlib.**
- **It is about 1.4 million times slower than hashlib, even with a batch.** hashlib in one Python process hashes about
  950,000 of these messages per second. The batched transformer does 0.67, which is 1.5 s per hash.
- **Batching helps it only 1.8× over a single hash** (2.64 s), because its attention is limited by memory bandwidth
  rather than by arithmetic.
- **More data in VRAM does not help it.** 1,048,576 messages would take it about 18 days.

**Conventional SHA-256, GPU against CPU.**
- **1,024 messages are too few for the GPU.** The GPU program takes about 137 µs whether it hashes 32 or 8,192
  messages: that is the launch and the synchronisation, not the computation. Without transfer it is still 2.2× faster
  than 16 CPU threads.
- **With the data already in VRAM, the GPU wins by far.** At 1,048,576 messages it reaches 640 million hashes/s
  (384 GB/s of message data). That is about 620× hashlib and 157× OpenSSL on all CPU cores.
- **With transfer, the link decides.** Thunderbolt 3 moves about 2.5 GB/s from host to GPU. That caps the GPU at about
  4.1 million hashes/s for 600-byte messages. This is 4× hashlib, but no more than OpenSSL on all 16 threads. At 1,024
  messages the CPU is even faster (0.31 ms against 0.64 ms), because each transfer also has a fixed cost. A card in a
  PCIe 4.0 x16 slot would have roughly ten times the bandwidth; we did not measure that.
- **On the CPU, 1,024 hashes is a small batch too.** 16 threads are only 2.2× faster than one, because starting and
  joining the threads costs about as much as the work. In Python, the 16-process pool is even slower than one
  process: the messages between the processes cost more than the hashing.

We did not run hashcat. It is a password cracker: its optimised SHA-256 GPU code hashes short candidate passwords
that it generates itself, not a given list of 600-byte messages. The GPU program here follows the same rules: no
memory traffic inside the rounds, and everything unrolled.

## Run it

Use the Python that has the ROCm torch. The GPU program is written in HIP, so on an NVIDIA GPU it would have to be
built as CUDA. `hipcc` comes with AMD's ROCm SDK wheels, and gcc with OpenSSL and OpenMP comes from MSYS2
(`C:\msys64\ucrt64`).

```bash
python bench_batch.py                      # builds both programs into out/, runs everything, prints the tables
python bench_batch.py --skip-transformer   # only conventional SHA-256: GPU program, OpenSSL, hashlib (about a minute)
python bench_batch.py --reuse-transformer  # keep out/transformer.json from an earlier run
python bench_batch.py --scaling-only --big-dir C:/Temp/sha_big   # larger batches only; needs 629 MB free there
```
