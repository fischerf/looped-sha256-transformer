# SHA-256 with the additions split into limbs

The original network ([`../build.py`](../build.py)) adds 32-bit words in a single step. Lane j is weighted 2^j, so the
sums reach 2³⁵ and the bit extraction uses step units whose pre-activations reach about 10¹¹. Those units cancel
exactly only when they are summed next to each other. That makes the network exact in float64 on the runtimes we
tried, but extremely fragile:
- it breaks under activation noise of about 10⁻¹³ per layer;
- it breaks when any weight is perturbed by 10⁻¹⁶ relative;
- it breaks when the MLP units are merely reordered.

[`build_limbs.py`](build_limbs.py) builds the same algorithm with every 32-bit addition split into **M = 32 / K limbs
of K bits**, with an explicit carry between limbs:

- **Carry tokens.** A carry token sits in front of each limb's K lanes.
- **The sum head.** Inside a limb, it weighs the carry token 1 and lane r by 2^r. Lane r of the limb therefore
  receives `(S_r + carry_in) / 2^(r+1)`: the denominator is a power of two, and bit r of the sum is
  `floor(2 · av) mod 2`. The thresholds are the same multiples of ½ in every lane, so there are no per-lane constants.
- **The carry ripple.** The top lane of each limb computes its carry-out, `floor(av)`, which is 0–7. A carry head
  copies it to the next limb's carry token. The carry ripples through M passes of sum head and MLP.
- **Gating.** Every unit that writes a lane quantity is gated, so all other tokens hold exact zeros, and no large
  values ever have to cancel.
- **Smaller steps.** The step slope is 2^(K+1), not about 2³³.

Everything else is as in the original: rotations by attention, the message fetch, the padding, the round counter,
the H update and the output. The tokenizer is the same, and the same generic runner runs it.

```bash
python build_limbs.py --bits 32 16 8 4 2 1             # writes k32/ ... k1/ (dims.json: every dimension's name)
python build_limbs.py --bits 8 4 2 1 --two-sided        # variant: two-sided clear       -> k8_ts/ ...
python build_limbs.py --bits 8 4 2 1 --bin-pos          # variant: binary position lookup -> k8_bp/ ... (both: k8_ts_bp/)
python -I ../../external/LoopedWSP/weights/more_networks/runner/looped.py k8 ../example_input.txt
python ../experiments/robustness.py --net ../limbs/k8 --out results_k8.json
```

## Results

All results are from [`../experiments/robustness.py`](../experiments/robustness.py) on the text `abc`, unless a row
says otherwise. A, D and E are counted as correct runs out of 3 seeds.

| | Original | K = 32 | K = 16 | K = 8 |
|---|---:|---:|---:|---:|
| Layers per loop | 4 | 4 | 6 | 10 |
| Nonzero weights | 22,079 | 22,342 | 22,982 | 24,286 |
| Correct on 7 test texts, float64 (incl. 0 B, UTF-8, 55/56 B, 119 B) | 7 / 7 | 7 / 7 | 7 / 7 | 7 / 7 |
| **A** Largest activation noise σ per layer with 3 / 3 correct | 10⁻¹⁴ | 10⁻¹⁵ | **10⁻⁹** | **10⁻⁷** |
| **B2** MLP units reordered, exact signed permutations (4 texts × 3 seeds) | wrong | **correct** | **correct** | **correct** |
| **B** Dense obfuscation: random rotation of the residual basis and of every head, permuted and rescaled units, weights 100 % nonzero (4 texts × 3 seeds) | wrong | wrong | wrong | **correct** |
| **C** One ±1 fault in a lane's state during the hash: digest changed | 36 / 46 | 33 / 46 | 32 / 46 | 29 / 42 |
| **D** Largest relative weight noise with 3 / 3 correct | < 10⁻¹⁶ | < 10⁻¹⁶ | 10⁻¹⁵ | **10⁻¹⁰** |
| **E** float32, runner's `numpy32` backend (4 texts) | wrong | wrong | wrong | **correct** |
| float32, longer texts (60, 65, 131, 269, 674 B; numpy32; protocol `evidence/tests/*limbs_k8_float32_longer_texts.txt`) | – | – | – | **5 / 5 correct** |
| float32 on the GPU, runner's `torch32` (fused attention), RTX 3060 Laptop, 3 / 119 / 600 B | wrong | – | – | **3 / 3 correct** |
| the same, random messages (`experiments/random_messages/`): 0–1,600 B / 1,694–1,975 B | – | – | – | 32 / 32 correct / **0 / 13 correct** |
| float64, runner's `torch64`, RX 7900 XTX, random messages at 13 lengths of 0–1,975 B (`k8_torch64_samples.jsonl`) | – | – | – | 13 / 13 correct |
| Time per hash of 600 B, RTX 3060 Laptop: float64 / float32 | 8.7 s / wrong | – | – | 17.6 s / **6.1 s** |

What this shows:
- **The limb width K is a working dial for numerical headroom.** Going from 32 to 8 bits raises the tolerated
  activation noise by about seven orders of magnitude, and the tolerated weight noise by at least six. The price is
  depth: 10 layers instead of 4.
- **Order robustness.** With gating and power-of-two denominators, the exactness no longer depends on the order in
  which a matrix product sums its terms, even at K = 32 (B2).
- **Dense obfuscation.** At K = 8 the network survives a dense random change of basis. Every weight matrix becomes
  fully dense, the computation stays bit-exact, and the ground truth is still known.
- **float32.** K = 8 is exact in float32, including the GPU's fused float32 attention kernel, where it is 2.9×
  faster than float64, but with that kernel only up to 1,600 bytes: from 1,694 bytes on every random message tested
  is wrong. The cause is the message-fetch head of layer 0 (quadratic position lookup, scores up to 2.5·10⁸, gap 60;
  `experiments/fused_float32_probe.py`). `k8_bp` (binary lookup) is correct there (21 of 21 messages of 0–1,975 B, 9 of them from 1,694 B on).
- **Fault detection.** A fault in a lane's state changes the digest in about 70–78 % of cases for every variant.
  - Faults in the registers a–h were caught every time (19 of 19 across the variants).
  - Most of the misses fall on round-counter, length-byte or pointer dimensions that the computation ignores at that
    moment.
  - A few hit message-schedule words that were no longer needed (in the window, 15 of 18 faults were caught).

Limits:
- one short text for A–D;
- 3 seeds per noise level;
- the obfuscation and float32 rows were tested on 4–5 texts;
- one machine.

## Later results (details in the paper, [`../../paper/main.tex`](../../paper/main.tex))

- **The whole family on a larger sample** (4 texts × 3 seeds, `../experiments/results_<net>_n4.json`): K = 4, 2
  and 1 are exact under B, B2 and E as well. The noise tolerance levels off: activation noise at 10⁻⁷ from K = 4,
  weight noise at 10⁻⁶ from K = 2.
- **Why it levels off.** The one-sided clear removes only positive leftovers, so negative noise piles up in the sum
  and carry dimensions. The variant `--two-sided` (folders `k<K>_ts/`) fixes this and gains about one decade. After
  that, constant indicator dimensions and the phase counter, which are never re-quantised, set the limit.
- **16 bits.** The original family fails in float16 and bfloat16 for every K: the quadratic position lookup and the
  step units of the sums are too sharp. The variant `--bin-pos` (folders `k<K>_bp/`, `k<K>_ts_bp/`) replaces the
  lookup by a binary one. Then K = 4 and 2 are exact in float16, and K = 1 in float16 and bfloat16 (4 short texts;
  K = 1 in bfloat16 also on 600 bytes). K = 8 still fails 16 bits.
