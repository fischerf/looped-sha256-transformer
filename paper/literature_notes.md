# Literature notes

The reading notes behind the related-work section of [`main.tex`](main.tex): what each work does, what it does not
say, and verbatim quotations where they matter. The bibliography, with full author lists, venues and the source each
entry was checked against, is [`references.bib`](references.bib). The novelty survey of 2026-11-27 is recorded in
[`literature_survey_2026-11-27.txt`](literature_survey_2026-11-27.txt), the second search of 2026-11-28 (precision
and constructed looped transformers) in [`literature_survey_2026-11-28.txt`](literature_survey_2026-11-28.txt), the
third (repeated before publication, with Hugging Face, GitHub and OpenReview) in
[`literature_survey_2026-11-30.txt`](literature_survey_2026-11-30.txt).

Moved here from the former `sha256/PAPER_DRAFT.md` (Sections 7 and 9) on 2026-11-27. Everything below was checked
against the primary sources on 2026-11-26 and 2026-11-27, unless it says otherwise. Quote only what was seen verbatim.

## Programs as transformers

- Takehi, Teoh, Zhang and Khattab (2026), *Sparks of Weight-Space Programming: LLMs can natively read & write neural
  network weights*, blog post, MIT CSAIL, 2026-11-02, <https://rikiyat.github.io/blog/weight-space-programming/>.
- Elsayed, Heakl, Shaker, Khan, Khan and Claude Opus 5.5 (2026), *Looped Weight-Space Programming: LLM-Written
  Transformers for Long Algorithmic Reasoning*: the work this repository builds on. Its runner is the submodule
  `external/LoopedWSP`.
- Weiss, Goldberg and Yahav (ICML 2021), *Thinking Like Transformers* (RASP).
- Lindner et al. (NeurIPS 2023), *Tracr: Compiled Transformers as a Laboratory for Interpretability*.
- Yang and Chiang (COLM 2024), *Counting Like Transformers*, <https://arxiv.org/abs/2404.04393>. Sec. 2.2: the
  transformers RASP compiles into "use average-hard attention, which are not known to be exactly simulated by soft
  attention transformers"; Tracr compiles a restricted subset of RASP into standard transformers, its element-wise
  operations "only approximately".
- Giannou et al. (ICML 2023), *Looped Transformers as Programmable Computers*, <https://arxiv.org/abs/2301.13196>.
  - Earlier Turing-completeness constructions "typically require high/infinite precision".
  - Their own looped construction uses softmax. They argue the error "can be made arbitrarily small by increasing
    the temperature", and remove it with an explicit ReLU error-correction step for ±1 bits (Step 6, "Error
    Correction"). That is the re-quantisation we built for our second noise plateau (`--requant`, measured on
    2026-11-30): cite them for it.
  - Positions, the program counter and data pointers are ±1 binary vectors ("the binary representation of the column
    index"), following Wei, Chen and Ma (NeurIPS 2022, arXiv 2107.13163). Our binary position lookup (`--bin-pos`)
    uses the same codes: cite them for it. Our contributions there are the measurements and the counter without an
    adder.
  - A looped transformer that emulates a general-purpose instruction set could in principle run SHA-256 as a
    program. As far as we know, nobody has done that.
- ALTA (Shaw et al., TMLR 2025, arXiv 2410.18077): a language and compiler that maps programs with loops to Universal
  Transformers. No SHA-256, no hash functions. It notes that a prior parity construction needs "numerical precision
  that scales with the maximum input length".
- Loom (Turkcan, arXiv 2604.08816, April 2026): an *executable* looped transformer with analytically derived weights,
  running C programs compiled to a 22-opcode instruction set in 8 layers.
  - 8-bit words by default (N = 8); a correction step for "accumulated floating-point drift".
  - Repository `mkturkcan/Loom` (checked through the GitHub API): the demo programs are sorting, Fibonacci, Collatz,
    GCD, primes, the Game of Life and Sudoku. No SHA-256 and nothing cryptographic.
  - So executable looped transformer computers exist. Never claim "the first looped transformer that runs a real
    program"; the claim is about SHA-256 and the measured precision.
- Mehta et al. (arXiv 2611.18114, November 2026): hand-written weight-space-programming transformers and brain
  encoding models. For a multiplication network they note "float64 is required (float32 breaks)". So other works
  mention needing float64. Roy and Karmakar (below) bound and measure the rounding error of a written block for a
  real-valued update; none of those we read measures whether a discrete program stays bit-exact across number formats
  and runtime kernels, its noise tolerance or its order dependence.
- AdderBoard (<https://github.com/anadim/AdderBoard>, maintained by Dimitris Papailiopoulos): a leaderboard for the
  smallest transformer that adds two 10-digit numbers, with a category "Hand-coded — weights set analytically". Some
  hand-coded entries list float64 among their tricks.

## Precision of constructed and looped transformers (read in full on 2026-11-28)

Found by the second search (2026-11-28, [`literature_survey_2026-11-28.txt`](literature_survey_2026-11-28.txt)).
All three were read in full from the arXiv PDFs (pdftotext); the quotations below were seen verbatim. Line breaks of
the PDF text are not marked; exponents that the text extraction flattened are restored (10^5, not "105").

- Back de Luca and Fountoulakis (arXiv 2402.01107v3, 2024; 55 pages; no venue named in the paper, none checked; no
  code link), *Simulation of Graph Algorithms with Looped Transformers*.
  - Written looped transformers (the same network hT applied in every loop, Algorithm 1: "while X[0,term] is false
    do / X = hT (X, Ã)") with an extra attention head over the adjacency matrix, for BFS, DFS, Dijkstra and
    Kosaraju's SCC (Thm. 6.1–6.4; 17, 17, 15 and 22 layers), plus a multitask model.
  - Proofs use hardmax; the experiments use softmax with rounding layers adapted from Giannou et al. (Appendix B.1).
  - Empirical validation (Appendix B.3, Table 1): 100 % for all four algorithms on the CLRS splits "Train (1000)",
    "Validation (32)", "Test (32)" (16-node train/validation graphs, 64-node test graphs). Nothing is trained; "Train"
    is the CLRS split name. Constants: "an angular increment δ set at 10^−2, a maximum value Ω of 10^5, and a
    temperature parameter T at 10^−7".
  - "In algorithmic tasks, simulations exhibit a very low tolerance for computational errors." They "adopt a more
    conservative approach in setting parameters for δ̂ and ε" (no value of ε is given).
  - The less-than function is "ε−1 ϕ (X[:, D] − X[:, C]) − ε−1 ϕ (X[:, D] − X[:, C] − ε)", a difference of two ReLUs
    scaled by 1/ε: the paired step unit our networks use. The conditional selection
    "if-else(c1 , c0 , γ) ≈ ϕ (c0 − γ Ω) + ϕ (c1 − (1 − γ) Ω)" does not cancel large outputs: the unselected branch is
    pushed below zero by Ω and cut off by the ReLU ("any element larger than Ω breaks the simulation").
  - Their "limit to simulation … due to finite precision" (abstract) is a capacity bound: Dijkstra "up to O(δ̂ −1 )
    nodes and graph diameter of O(Ωε)", BFS, DFS and SCC up to "min(O(δ̂ −1 ), O(Ω))" nodes. There is no
    floating-point error analysis, no number format is named, and no precision, noise, reordering or runtime test is
    run.
  - Appendix B.4 (training, not inference): "once Ω exceeds 50, the condition number of the Hessian rises above
    10^16"; training from the construction plus noise of magnitude 10^−7 "failed to converge".
- Saunshi, Dikkala, Li, Kumar and Reddi (ICLR 2025, arXiv 2502.17416v1; 27 pages), *Reasoning with Latent Thoughts: On
  the Power of Looped Transformers*.
  - All experimental models are trained; a "k-layer transformer looped L times", written (k ⊗ L), "nearly matches
    the performance of a kL-layer non-looped model".
  - Table 1, addition of n three-digit numbers: (1 ⊗ 12) reaches 99.9 / 100.0 / 99.9 / 99.6 % for n = 8 / 16 / 24 / 32.
    These are best-of-three runs: "we run 3 different random seeds and pick the run with the maximum average accuracy".
    Training mixture n ∈ {2, 4, 8, 16, 32}.
  - Theory: "a constant-precision looped transformer" for group composition (Thm. 5.1); p-hop with "O(log n) bits of
    precision" (Cor. 5.3, from Sanford et al.). The model of precision follows Li et al. (ICLR 2024, not read):
    fixed-point numbers F_s, and "correct rounding is performed after every binary operation in the forward pass".
    No construction is implemented or executed; no number format or hardware is named.
  - Their constructions also switch units off with large constants ("subtracting … by a constant which is larger than
    the maximum pre-activation in the hidden layer"), and positions are signed binary codes sbin_s(i), close to our
    `--bin-pos`.
- Roy and Karmakar (arXiv 2610.10395v1, 2026-10-07; 32 pages; code URL in footnote 1), *Executing Causal Structure
  Learning with Linear-Attention Transformers*.
  - A written block executes one update of a continuous causal-discovery solver (Poly-prox): "unnormalized linear
    heads … without softmax or layer normalization", feedforward sublayers with a ReLU and a bilinear term. "The
    weights are the same for every p ≤ pmax and every input". Stacked identical copies run successive updates
    ("Stacking L blocks then reproduces the first L iterations"; the copies "can also share one parameter template");
    they do not call their construction looped.
  - Thm. 5.5 bounds the rounding error under an arithmetic model: "Fix the selector weights and layer schedule of
    Appendix B, the matrix-product kernels, accumulation order and casts."
  - Measured (F.1): maximum relative discrepancy 3.0 · 10^−15 in W against an independent reference. F.2: 135 cases in
    float16/32/64, "Evaluation is serial, unfused and left-to-right"; maximum W errors 7.03 · 10^−4, 1.68 · 10^−7 and
    2.14 · 10^−16. "The uniform range test passes 129/135 cases" refers to the bounds, not to the outputs.
  - "Neither sampled containment nor this serial arithmetic certificate supplies a uniform guarantee for an
    unspecified kernel." Quoted in the paper.
  - Not tested: weight or activation noise on the transformer, reordering, basis changes, GPU or fused kernels, several
    runtimes. bfloat16 appears only in one figure of their arithmetic replay (Fig. 7). Their "perturbation" tests
    perturb start states.
  - Close to our findings, not cited for them: Lemma E.1, a residual overwrite loses relative accuracy in binary32
    ("fl(y − x) = −1 and fl(x − 1) = 0"); F.1, a scratch-reset defect contaminated later blocks (errors up to 0.101 in
    the multiplier) until scratch was cleared explicitly.
- Zhou and Lu (arXiv 2610.25998, 2026-10-19), *Internalizing Chain-of-thought into Looped Transformers*: abstract only;
  constant-bit-size looped transformers in theory ("under the finite-precision kernel specified in this paper"). Not
  cited.

## Cryptographic functions in transformers (prior art for SHA-256)

This repository is *not* the first SHA-256 transformer, but, as far as we have found, it is the first looped one that
has been built and run.

- **Draguns et al. (NeurIPS 2024)**, *Unelicitable Backdoors in Language Models via Cryptographic Transformer
  Circuits*, <https://arxiv.org/abs/2406.02619>. SHA-256 written into a transformer as the trigger of a backdoor, with
  the transformer language Stravinsky (they report Tracr as numerically unstable for this). Their experiments use a
  weakened hash with 2 instead of 64 rounds. They add Gaussian weight noise to hide the trigger circuit ("the maximum
  amount that ensures that the circuit still computes the correct activation function") and list weight noise as a
  possible defence.
  - Read in full on 2026-11-26 (arXiv PDF: main text, Appendix A.1 and Algorithm 1, Table 1, Appendix C).
  - **Construction (A.1).**
    - It is implemented "manually", building on the register abstraction of Newhouse (2023), *HandCrafted.ipynb*.
    - The input is treated as bit tokens {0, 1}: "the hard part is actually implementing the binary→binary hash
      operation".
    - The operations are rightshift, rightrotate, and, xor and add. Addition (Algorithm 1) always runs "32
      iterations of the shift-carry addition step".
    - Stravinsky is a DSL compiled to PyTorch; Table 1 lists its 10 instructions.
  - **What the paper does not say:** padding or multiple blocks; the dtype or precision; any test of the full hash
    against a reference, or how many inputs were checked; the noise level of Sec. 5.3 (no number is given).
  - **Statements relevant to us** (verbatim):
    - Sec. 6.2 lists "adding noise to the model weights, to destroy the backdoor circuits" as a mitigation, and as a
      counter "robustness to noise by employing error correction circuits, byzantine fault tolerant mechanisms or
      fine-tuning for robustness".
    - Appendix C says weight scanning is "feasible since our designs did not focus on obfuscation".
    - Our limb dial (designable noise tolerance) and experiment B (dense obfuscation) speak directly to both.
- **Their code**, <https://github.com/ag8/sha-transformer> (commit `42bab5f`, 2024-07-08), read on 2026-11-26:
  - The Stravinsky program covers the 64 rounds of a single 512-bit block. The message is padded outside the network,
    and the only input in the repository is "hello world".
  - It compiles to a plain, unrolled sequence of about 6,360 operations (no weight sharing, no loop).
  - Each bit is one token, and registers are residual dimensions.
  - Attention is softmax with position-selection constants of 10¹⁰, the MLPs use ReLU, and the matrices are sparse.
  - Tensors are created with `.float()`, so the default dtype is float32.
  - Addition is a fixed ripple of 32 shift-carry steps (XOR for the sum bit, AND for the carry), the analogue of our
    K = 1.
  - The repository has no test against `hashlib`. The committed `compiled_transformer.py` does not parse (its last
    line is incomplete), so we did not run it.
  - A related blog post (<https://andrew.gr/stories/sha/>) reports one match with `hashlib` ("hello world").
  - **The blog post, read in full on 2026-11-27** (Andrew Gritsevskiy, "Implementing an SHA transformer by hand";
    cited as `gritsevskiy_sha_blog`). Verbatim:
    - "the final model uses over 20 billion parameters. That's larger than GPT-3 curie, a model that can speak
      english!" and "everything is done in full precision and with dense matrices, although neither of these things
      are good or useful". The exact dtype is not stated. Our original network has 1,250,802 weight entries (22,079
      nonzero), about 16,000 times fewer.
    - One comparison with `hashlib`, for 'hello world'; the post claims "A transformer that calculates SHA-256,
      correctly, 100% of the time" but shows no other input.
    - Padding: early on, as a plan, "we'll leave the length calculation and padding to length 512 to Tracr". The
      author then moves to hand-built PyTorch layers and a template compiler and does not say how the final model
      pads; in their code the message is padded outside the network (above). So do not write that padding was
      delegated to Tracr.
    - Every variable is 512 bits long; multiple blocks are not discussed. Their compiler has "no support for loops";
      each operation gets its own layers (unrolled). The compiled code is "an even more cursed 26000-line python
      file". The name Stravinsky does not appear on the page (the program file is `sha256_full.strav`).
    - No publication date is stated; the notebook cells carry execution timestamps of 2024-04-14, before the arXiv
      paper (2024-06). Do not cite that timestamp as a date.
  - A reviewer's summary (2026-11-27) said the padding was "delegated to Tracr preprocessing" and that the model
    "has over 20 billion parameters"; the second is right, the first overstates a plan (see above).
- **Domunco, Draguns, Torr, Robinson and Schroeder de Witt (2026)**, *Exploring the Cryptographic Limits of
  Transformer Networks*, <https://arxiv.org/abs/2606.29389>, preprint.
  - Keccak, Merkle–Damgård constructions and Merkle trees are mapped to threshold circuits and then to transformers,
    with depth and width bounds. There are two mappings: one without attention, and one called "tokens-as-gates".
  - **Weight sharing, in theory.** In tokens-as-gates they write: "We use the same attention matrices for all
    attention sublayers" (Sec. 5.2).
    - Shared FFN weights are not stated explicitly. But the FFN "compares this sum directly against the integer
      threshold θ stored in x_i[T+2]", the same operation for every gate, and "the t-th block computes the correct
      value of every gate at circuit layer t". So in effect it describes one repeated block: a looped transformer in
      theory. One token per gate (T = G, the number of gates). The words looped, recurrent or weight-tied do not
      appear.
  - Hard attention is assumed: "This is an idealising assumption, since a standard softmax sublayer cannot produce
    these exact {0,1} weights" (Sec. 5.2).
  - No transformer is run on inputs. The mappings "have not been verified empirically by training", and explicit
    transformers are named as future work (Sec. 7).
  - SHA-256 does not appear anywhere; SHA-3 is named once, as future scale. Their Merkle–Damgård experiment uses "a
    toy Keccak function" as the compression function (Sec. 4.2). The "verified scaling laws" are depth and width
    formulas checked against compiled circuits (tables in Appendices B–D), not runs of a transformer.
  - References (all 16 read): Draguns et al. 2024 is cited as [6]. There is no looped transformer work (Giannou et
    al., Universal Transformers, LoopedWSP). Their compiler is Reifier (Draguns, <https://github.com/contramont/reifier>).
  - Read in full on 2026-11-26 (Sections 1–7, Appendix E, reference list; Appendices A–D, the Keccak definitions and
    the formula tables, only by their headings and one table).
- **Newhouse (2023)**, *HandCrafted.ipynb* (<https://github.com/newhouseb/handcrafted>): the register abstraction for
  hand-written transformers that Draguns et al. build on (their Appendix A.1). The repository was checked (GitHub
  API: Ben Newhouse, "Hand Crafted Transformers", created 2023-05-01, last push 2023-06-27; it holds only
  `HandCrafted.ipynb` and `figure1.png`, no README).
  - Notebook read on 2026-12-08 (the copy on GitHub, fetched through the API, 55 cells; a local copy differed only
    in whitespace and the Colab badge). "TL;DR: I explain a transformer as a kind of "virtual machine" and then
    choose weights to make one execute long-form addition the way humans do."
  - The register abstraction is there: a `Register(name, size)` class, and `EmbeddedState(tokens, registers)` lays
    named registers side by side in the residual stream ("The columns are registers"). Attention "instructions"
    (`FindAndStore`, `GetRelativeToken`, positions as 2-d rotations) and MLP "instructions" (`Clear`,
    `SingleDigitAdd` as a key-value lookup over all digit/carry combinations, `DiffPos`, `IsZero`, `CopyOnMatch`,
    `StepPosition`) build a four-digit adder that emits the sum digits in reverse order.
  - Its `Clear` "scales up the register(s) in question to avoid the nonlinearities around 0", passes them through
    the activation and subtracts them again, an idea close to our `clear`. No precision or robustness measurement;
    PyTorch with default float32 tensors. The paper's sentence ("builds on the register abstraction of Newhouse") stands.
- **Qwencoin** (Hugging Face account "staccs", collection dated 2026-11-13; <https://huggingface.co/staccs/qwencoin>;
  cited as `qwencoin2026`). Found on 2026-11-30, outside arXiv. A cryptocurrency project (a fork of Bitcoin
  Inquisition and ord) without a paper; lineage: qwenputer (<https://github.com/divagr18/qwenputer>, not read).
  Read: the collection page, the model card of `staccs/Qwen3.5-0.8B-qwencoin`, and `README.md`, `RESULTS.md`,
  `tools/results-notes.md`, `tools/probe_backend.py`, `hashformer/spec.py` and `hashformer/circuit.py` of the project.
  Nothing was run.
  - Compiled, not trained: five additional layers (Gated DeltaNet, i.e. linear attention with a recurrent state, and
    SwiGLU) merged into Qwen3.5-0.8B/2B/4B; weights are "a coefficient of the circuit times a power of two". The
    stand-alone circuit `qwensha` has 328M parameters.
  - SHA-256 runs as an autoregressive trace: one token per forward pass (a 16-bit half-word, a byte or a control
    token), about 457 tokens per block (457 positions for `abc`, 898 for 70 bytes), re-discretised by the argmax at
    every step ("State changes only through tokens"). Repetition is in time, not in depth.
  - Self-reported results (bfloat16, the transformers library's CPU kernels, one AMD Ryzen AI MAX+ 395): teacher-forced
    0 wrong positions on traces of 3, 70 and 121 bytes (up to 3 blocks); free-running only on `abc`; a logit margin
    ("runner-up at most 0.889" of the winner). In the chat the tool input is limited to 32 bytes of hex; the 0.8B
    model copies the digest into its answer with errors (stated on its own card).
  - `tools/probe_backend.py` checks, on the user's own machine, every (device, dtype) of cpu/mps/cuda × bfloat16/
    float32 (teacher-forced on two traces, free-running on `abc`, matmul timing, and whether a bfloat16 matmul equals
    the float32 product rounded once). No results of it are published in `RESULTS.md` or `logs/`; their limitations
    say verbatim: "GPU kernels. Exactness is verified on transformers' reference CPU kernels only."
  - For us: it is executed, compiled, multi-block SHA-256, earlier than our repository, but not looped in depth.
    Define "looped" as repetition in depth within one forward pass, without intermediate tokens. Its per-token
    argmax is a re-quantisation of the whole state, consistent with its exactness in bfloat16. Our claim about
    measurement becomes "none reports", since Qwencoin has a probe but reports only CPU bfloat16.

## Found by the third search (2026-11-30)

Found by the repeated and extended novelty survey of 2026-11-30
([`literature_survey_2026-11-30.txt`](literature_survey_2026-11-30.txt)), which for the first time searched Hugging
Face, GitHub and OpenReview systematically. Nothing found here was run. Several of these works exist only as
model cards, READMEs, a technical report on GitHub or an OpenReview abstract; each note says what was read.

### Precision of written and compiled programs (bear on our claim about measurement)

- **Anonymous (2026), *Precision Audits for Compiled Transformers with Source-Level Ground Truth*,** ICLR 2027
  submission, OpenReview `NWZLYFkVkl` (created 2026-09-19). **Abstract only:** the API's `notes?id=` and the PDF
  return HTTP 403 without a login.
  - Question, verbatim: "does reduced-precision execution still compute the intended program?" Compiler: CRAFT
    ("an LU-triangular-solve compiler"); "a certified-exact lookup oracle reveals that low precision can preserve
    finite outputs and hard attention while fetching the wrong source value".
  - Results, verbatim: "Across 142 executing programs and 359,202 emitted rows, no row fails above 17 tested
    arithmetic bits. Full bf16 breaks 105/142 programs; protecting the address path at every tested width of 18
    bits or above restores selector correctness while leaving value error. The arithmetic-only sufficient rule is
    approximately 2log2P+4.4 bits"; "Binary codes and direct gather delimit this representation-specific effect.
    Native Apple-GPU fp32-address/bf16-value runs also restore selectors on three frontier programs."
  - For us: the closest work to our 16-bit analysis. Its "address path" is our position lookup (L0 heads 12/13),
    its bit rule parallels our measured demand of the quadratic lookup, and its binary codes parallel our
    `--bin-pos`. It predates our 16-bit work (2026-11-26) by two months. Cite it, anonymously and as abstract-only;
    our differences: a cryptographic function, noise and order tests, the limb dial, the measured fused-kernel
    length boundary.
- **Spec2Weights** (Bhattacharjee, Farazi, Uddin, Sabrina and Haider; arXiv 2611.34711v1, 2026-11-25; 20 pages).
  Abstract read; full text searched, Tables 3–4, Sec. 5.2 and the limitations read in context. Missed on 2026-11-27
  because its abstract does not say "weight-space programming".
  - LLM-written MLPs, CNNs, RNNs and GNNs. Verbatim: "We ask when such a network can be proved exact in the float32
    arithmetic it actually runs in. A float-safety lemma makes exhaustive float32 enumeration a proof for any
    summation order".
  - Table 3, verbatim: certificates "need IEEE binary32 (or wider) with round-to-nearest in every multiply and add.
    Settings that break this: TF32 matrix units, float16 or bfloat16 autocast, fast-math reassociation into lower
    precision, and Winograd or FFT convolution."
  - Table 4 measures predicted failure points in 16 bits: shortest path "fp16 / bf16 wrong from hop 1"; maze from
    T = 684 (float16) and T = 88 (bfloat16).
  - Limitations, verbatim: "We certify no transformer". No noise tests. Weight-tied recurrences are covered; the
    Luhn checksum appears only as a target for learning theory.
- **Verified LoopedWSP** (GitHub `MKTDAN/verified-loopedwsp`, created 2026-11-27; README read, Lean not built).
  - A Lean 4 proof that LoopedWSP's maze network solves every maze up to 128 × 128 "in exact real arithmetic and in
    float64".
  - Verbatim: "The float64 theorems hold for every float64 run of the published network, in any summation order,
    under three stated assumptions that Lean does not check". The mechanism: "softmax leakage enters only as values
    below 2^-115, half-integer biases absorb them and clean-up neurons erase them, so every loop ends on exact
    integers".
  - It independently confirms our audit verdict for maze (exact under reordering). It names "Huang (2026)" (Lean
    proofs on finite domains), which was not found on arXiv.
- **McCabe (2026), *Executable KV Cartridges*** (technical report, Index[n] Corporation, November 2026; GitHub
  `idxn-io/executable-kv-cartridges`; predecessor `idxn-io/llvm2weights`, March 2026: C → LLVM IR → transformer
  weights). Read: both READMEs, and from the report's PDF the introduction, related work, Sec. 6.4 with Table 9,
  the limitations and the references.
  - Compiled C programs run grafted onto a frozen looped MoE model (Inkling 2 Mini), "6 layers per instruction".
    The four compute programs are toys: `lcg_hash` is "h ← (17h + 29) mod 251".
  - Sec. 6.4, "Honest Numerical Precision Sweep": "we test our compiled console across six precision regimes".
    Table 9: FP32 and BF16 pass; MXFP8 passes only up to 16 ("sum(6) = 21 rounds to 20"); NVFP4 fails; a
    bit-sliced E2M1 ALU is bit-exact on 4-bit AND, XOR and ADD4.
  - Registers are exact only up to 256 (BF16) or 2^24 (FP32). Verbatim future work: "arbitrary 32-bit integers
    requires ... two-limb BF16 or bit-sliced E2M 1 register encodings". No noise, reordering or kernel comparison.
- **Qwenputer** (Divyansh Agrawal; Hugging Face `divagr1925/Qwen3.5-4B-Qwenputer`, created 2026-10-19, DOI
  10.57967/hf/11140; GitHub `divagr18/qwenputer`). Model cards and README read. Qwencoin names it as its lineage.
  - A RV32IM CPU compiled into 11 extra layers (Gated DeltaNet + SwiGLU) of Qwen3.5-4B. Verbatim: "Each generated
    trace token is one write to the computer's memory. A few tokens make one instruction", so the machine is
    autoregressive, not looped.
  - "every value stays exact in bf16". The CUDA example sets
    `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False  # keep matmuls exact`.
  - The Filesystem variant keeps its state between calls: "Save the state at the end of a conversation and the
    files are still there in the next one" (relevant to our streaming variant; nothing to claim there anyway).
  - Third-party reports, README only:
    - `toastmanAu/ckb-neuralvm-poc` (ROCm, RX 7900 XTX), verbatim: "The circuit is exact only if GEMMs accumulate
      in fp32. Upstream enforces that with `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction =
      False`, which has no effect on ROCm, so bf16 GEMMs flip bits the circuit depends on."
    - `Wenbobobo/qwenputer-research` (RX 7900 XT): an fp32 chip fixes long sequences, bf16 3/12 against fp32 0/12
      lock divergences (README in Chinese, numbers as written).
    - `Cbphcr/qwenputer-mac`: bit-exact on MLX/Metal (171,496 teacher-forced steps).
    - `n7olkachev/qwenputer-pybridge`: MicroPython inside the model, with "hashlib.sha256" among the frozen
      modules. No SHA-256 run is reported.
- **Gupta and Majhi (2026), *Backward-Stable Matrix Inversion Inside a Transformer*,** CAISc 2026, OpenReview
  `FLlNwqAvd1`. **Abstract only.** CRAFT-compiled weights run an LU solve "at float64 machine precision";
  "magnitude pruning is bit-identical at 90% sparsity while int16 quantisation is catastrophic". It is real-valued
  rather than a discrete program.
- **hullnes** (GitHub `panozzaj/hullnes`, README): an NES CPU in a small transformer built with Percepta's
  construction. Verbatim: "the attention scores reach about 2^51 and need exact float64 arithmetic". It notes the
  need for float64 but does not measure it.

### Executed SHA-256 outside transformers or outside looping (bear on C1)

- **ANE-Hash** (Hugging Face `pkhairkh/ANE-sha256d`, created 2025-08-27; license "Copyright (c) 2025 NUBS GmbH").
  Read: the card, `model.py` and `test.py` (not run).
  - Double SHA-256 as a Core ML program for the Apple Neural Engine, "entirely in fp16". Words are bit-sliced
    {0, 1}: AND = `mul`, XOR = `abs(a-b)`, rotations and shifts are 1×1 convolutions with 0/1 weights, and the
    adders are carry-save plus prefix adders.
  - Python loops build an unrolled graph. The host pads the message and compresses every block but the last
    ("midstate"). `test.py` compares 6 NIST-style strings with `hashlib`; no results are published.
  - Not a transformer (no attention), not looped. It is exact in float16 for the same reason as our K = 1: only 0
    and 1 occur.
- **Percepta (2026), "Can LLMs be computers?"** (blog, 2026-03-11, byline "Christos Tzamos together with others at
  Percepta").
  - Sources: the body, from a browser print to PDF that the user supplied on 2026-12-01 (10 pages, pdftotext; the two
    "Technical Note" boxes are collapsed in that print and were not read); and the strings of the page's interactive
    figures, read from its JavaScript bundle on 2026-11-30.
  - Body, verbatim: "we implemented a WebAssembly interpreter inside the transformer weights"; "producing an
    execution trace token by token"; "each instruction maps to only a handful of tokens (at most 5)"; "restrict
    lookup heads to head dimension 2", answered in log time by a convex-hull structure (the HullKVCache); "For
    simplicity, our construction uses hard-max attention"; the model is "a completely standard PyTorch transformer"
    with d_model = 36, 18 heads, 7 layers. Demos: Hungarian algorithm, Sudoku. Future work: "arbitrary programs can
    be compiled directly into the transformer weights".
  - The body says nothing about SHA-256, hashing, cryptography, number formats or precision. A diagram in the figure
    data has a category "crypto"; no hash program was seen.
  - Figure strings, verbatim: lookups via "parabolic key encoding"; "raw_sum = top_byte + second_byte + carry_in"
    with the carry from "stepglu(1, raw_sum − 256)"; demo timings labelled "fp64Seconds".
  - For C1: autoregressive, hard-max, no SHA-256. For C4: an earlier written transformer with a quadratic
    ("parabolic") position lookup and byte-wise addition with a carry gate, that is, 8-bit limbs.
- Qwencoin's public source is now also on GitHub (`staccDOTsol/qwencoin-core`, created 2026-11-28; README read);
  nothing new on kernels.

### Related, not cited

- Modular Neural Computer (Leon, arXiv 2603.13323, read in full): analytically specified MLP modules with external
  memory (minimum, sorting, A*); no transformer, no precision measurement.
- WEBench (arXiv 2611.37841, full text searched): LLM-written GRUs that count for a million steps, with gates
  "driven so hard that, in double-precision arithmetic, they are exactly 0 or 1"; continuous tolerance.
- Anonymous, *Exact Parsing with Looped Transformers* (ICLR 2027 submission, abstract only): theory with
  averaging-hard attention, "logarithmic precision".
- Fedorov, *Can a Transformer Run Hartree-Fock?* (ML4Molecules 2026, abstract only): a compiled recurrent
  continuous-state solver.
- `AndisDraguns/rasp-lab` (2024): handcrafted RASP/Tracr transformers for 3-SAT and integer-factoring verification
  (one-line README).
- `anadim/subleq-transformer` (hand-coded one-instruction computer), `tatra-labs/alu-graft` ("fp32 only", readout
  weights about 10¹⁴), `pluto2060/neural-referee` (finds the first wrong step and sublayer of a compiled computer,
  like our `localize.py`).
- The GitHub repository `joshpelaez2000-blip/transformer-crypto-benchmark` claims in its description a "Pipeline of
  47 neural networks computes SHA-256, verified against hashlib". Its README and file tree contain no such
  pipeline; what is there is LLM prompting and a trained XOR model. Do not cite.

## Certification from examples (read on 2026-12-03)

- Back de Luca and Fountoulakis (arXiv 2605.22964v2, 2026-11-10; cs.LG; arXiv comment "NeurIPS 2026. 31 pages, 2
  figures"; proceedings not checked), *Certification from Examples is Hard for Circuits and Transformers under
  Minimal Overparametrization*. Sections 1–6 read from the arXiv PDF (pdftotext); appendices not read.
  - Question: the smallest set of labeled input–output examples that certifies that a hypothesis equals the target
    within a class (teaching-set notion). Disjoint-disagreement principle (Prop. 4.1): 2^t "deceivers" that each
    differ from the target on a different "trigger block" force a certificate of at least 2^t examples.
  - Threshold circuits (Thm. 4.1): depth d ≥ 2, one extra gate gives cert ≥ 2^t for every target. Transformers
    (Thm. 4.2): log-precision transformers with averaging hard attention (AHAT); "one extra attention head and six
    auxiliary residual coordinates already makes certification hard", without more layers. Approximate certification
    (Prop. 4.2): polynomially many allowed mistakes still need exponential certificates.
  - Experiments: binary-addition recognition. 150 trained encoder-only transformers per n ∈ {8, 10, 12}; 1, 10 and 44
    of them have held-out errors after passing training and validation checks; at n = 10 uniform sampling "requires
    3,010,601 examples to reach a 95% probability of detecting all ten".
  - Ways out they name: active certification with a trusted verifier, and "access to intermediate computations".
  - For us: the formal reason why our tests (over 3,000 messages) cannot prove correctness; the deceiver (an extra
    head that detects a block of inputs and overrides the output) has the structure of a backdoor trigger as in
    Draguns et al.; our networks are written, so a proof can use the construction (the margin argument in Future
    work). They do not study numerical precision (fixed log precision is assumed). Cited in Limitations and Future
    work (`backdeluca2026certification`). Not a competitor for the novelty claim: they construct no network for a
    concrete algorithm beyond a two-gate addition recognizer.

## Found by the fourth search (2026-12-08)

Log: `literature_survey_2026-12-08.txt` (107 arXiv queries, 53 Hugging Face, 38 GitHub, 14 OpenReview; 11 new
weight-space-programming papers searched in full text). No claim broken; C2 made precise ("random" noise).
- **Marosi (2026)**, *Compiling Deterministic and Continuous Programs into Pretrained Transformer Weights*,
  arXiv:2612.04520v1 (2026-12-02, cs.CL; cited as `marosi2026compiling`). Abstract, Sec. 5.2 ("Post-Deployment
  Quantization Survival Contrast"), Fig. 3 caption and Table A2 read; the rest searched. Compiles "stateful
  deterministic and continuous programs exclusively inside calibration-cold experts" of MoE models (raycaster, 4-qubit
  simulator, trainer, game engine). Reports program accuracy after simulated BF16, FP8, INT8 and INT4-g128 weight
  quantisation (e.g. Qwen3.6 MoE 143/144 in BF16, 22/144 in INT4-g128) and after fine-tuning. Deterministic
  perturbations only: no random noise, change of basis, reordering, looping or hash function.
- **Qwencoin circuit inspector** (HF space `staccs/qwencoin-circuit-inspector`, last modified 2026-12-07; data file
  `circuit-telemetry.json`, generated 2026-12-02; cited as `qwencoininspector2026`). Per-format verdicts for the
  proof-of-work circuit, computed from weight sizes: MXFP4, MXFP8, BF16, "FP16 / TF32" "UNSAFE (FAIL)"; FP32 "EXACT
  (55.55x HEADROOM)", "Every partial sum |S_k| <= 302,002 < 2^24 in ANY SIMD/BLAS reduction order (with TF32
  disabled)"; INT32 exact. Bounds for circuit files, not GPU-kernel runs of the model (Qwencoin's README still: "GPU
  kernels. Exactness is verified on transformers' reference CPU kernels only.").
- Not cited (as recorded in the survey log): `ChetasLua/qwen4-computer` (2026-12-05, a RISC-V computer compiled into Qwen4, autoregressive, no
  SHA-256; README read); `Percepta-Core/transformer-vm` (the code behind the cited post, no SHA-256);
  `pkhairkh/ANE-SHA256D-TROPICAL` (float16 SHA-256d for Apple's Neural Engine, not a transformer).

## Novelty survey (2026-11-30)

The survey of 2026-11-27 was repeated before publication and extended to Hugging Face, GitHub and OpenReview
([`literature_survey_2026-11-30.txt`](literature_survey_2026-11-30.txt)). The arXiv API was queried with the
queries of 2026-11-27 and 2026-11-28 (174 → 179 hits; the newest listings are submissions of 2026-11-27) and with 29
new and 18 follow-up queries. Hugging Face was searched by model, dataset, space, collection and paper (45 queries),
GitHub by repository name, description and topic (22 + 8 queries, forks of 4 repositories), and OpenReview with 10
queries. Semantic Scholar refused every query (HTTP 429).
- **C1 holds.** No looped transformer that computes SHA-256 was found. New executed SHA-256 implementations are a
  float16 Core ML graph (ANE-Hash, unrolled, no attention) and SHA-256 reachable as a MicroPython program inside
  the autoregressive Qwenputer. No run of the latter is reported.
- **C2, as worded, does not hold.** Format, kernel and summation-order dependence of written or compiled discrete
  programs is now reported:
  - the anonymous *Precision Audits* submission (bf16, address path, binary codes);
  - McCabe (FP32 to NVFP4);
  - Spec2Weights (float32 for any summation order; float16/bfloat16 failure points; no transformer);
  - Verified LoopedWSP (float64, any summation order);
  - Qwenputer READMEs (ROCm bf16 GEMMs).

  What none of them reports: tolerance to activation or weight noise, robustness to a dense change of basis, a
  network that breaks when its MLP units are reordered, and a construction parameter that trades depth for
  headroom. Proposed new wording: see the chat report of 2026-11-30 (pending the user's approval).
- **C3:** nothing to claim, nothing contradicts. The nearest are the Qwenputer Filesystem, whose state persists
  between conversations, and KV cartridges swapped between calls.
- **C4:** additionally credit Percepta (parabolic lookup, byte-wise add with carry gate) and the *Precision Audits*
  submission (bit rule for the address path, binary codes). Giannou et al. stay the source for ±1 codes and ReLU
  error correction. No new arXiv work on binary position codes or error-correction steps in constructions was
  found.
- Most of the relevant new work is not on arXiv. Repeat the Hugging Face, GitHub and OpenReview part before
  publishing, and read the two OpenReview PDFs once they are public.

## Novelty survey (2026-11-27)

arXiv searches for "weight-space programming" (title and abstract), SHA-256 or hash functions together with
transformers, cryptographic hand-written transformers, and compiled looped transformers: 77 unique papers.
- All 47 weight-space-programming papers (nearly all from November 2026) were downloaded and searched in full text
  for SHA, hash, cryptograph, looped and precision terms; every hit was read in context. None builds SHA-256 or
  another cryptographic function: SHA-256 appears only as bookkeeping (checksums of checkpoints, splitting test cases),
  and one paper cites Draguns et al.
- The 30 other hits for SHA-256 or cryptography with transformers are off-topic (blockchain, watermarking, malware
  detection, quantum cryptography and the like).
- Relevant finds: Loom, ALTA and Mehta et al. (above).
- Repeat the search before publishing: the field produced about 45 papers in one month.

Second search (2026-11-28, [`literature_survey_2026-11-28.txt`](literature_survey_2026-11-28.txt)): 16 arXiv
abstract queries on bit-exactness, precision, float32/float64, hand-coded or analytic weights, exact execution,
compiled and constructed looped transformers, SHA-256 with transformers, and weight-space programming (44 hits, none
newer than the survey of 2026-11-27); plus a keyword scan of the list `clutch-61/awesome-loop-transformers` (278
papers; created 2026-11-02, one push, 0 stars when checked). Relevant finds: de Luca and Fountoulakis, Saunshi et al.,
Roy and Karmakar (all read in full, above), Zhou and Lu (abstract). No cryptographic construction. Abstracts only: a
full-text search was not done.

## The claim, and how to word it

> To our knowledge, this is the first looped (weight-shared) transformer that has been built and run to compute
> SHA-256 bit-exactly. One block of 4 layers is applied 64 times per message block; the network does its own padding
> and chains up to 31 blocks, and every digest is checked against `hashlib`. Draguns et al. (2024) wrote SHA-256 into
> an unrolled transformer for a single pre-padded block. Domunco et al. (2026) share attention matrices across layers
> in a theoretical mapping of hash constructions (in effect one repeated block), with hard attention and no executed
> model.

- Do not drop "to our knowledge", "built and run", or the comparison. "Arbitrarily long messages" is wrong: the limit
  is 1,975 bytes (31 blocks; the 32 is blocks + 1, as in R = 64 · 32 loops).
- Other works mention needing float64 (Mehta et al., AdderBoard); say that none *measures* the precision, not that
  none reports it. Since 2026-11-30, for kernels and formats: Qwencoin has a probe script but publishes only CPU
  bfloat16, so the paper says none *reports* exactness across kernels, noise tolerance or order dependence.
- "Looped" means repetition in depth within one forward pass, without intermediate tokens; autoregressive decoding
  (Qwencoin) also reuses weights but re-discretises the state into a token at every step.
- Credit Giannou et al. (and Wei et al.) for the binary position codes and for the error-correction step.

## Testing ML hardware and software: reassessed

The first version of the draft called this "the strongest practical use". The literature does not support that. The
sources were checked on 2026-11-27 (titles and authors through the arXiv API or the original pages; the statements we
attribute to them against their text). OpenDCDiag and the batch-invariant kernels were not checked.

| Claimed use | Established practice | Assessment |
|---|---|---|
| Silent data corruption (SDC) on fleets | Known-answer and fleet screening: Google's mercurial-core screening (Hochschild et al. 2021); Meta's Fleetscanner and Ripple (Dixit et al. 2022) and its 2025 report, whose "deterministic training" check runs "a known effective model for a few training iterations"; Intel OpenDCDiag (not checked); NVIDIA DCGM diagnostics; deterministic comparisons of LLM training on healthy and SDC-affected nodes (Ma et al. 2025). ByteDance reports (SDCHunter, AEGIS, both OSDI '26) that SDCs are "highly data-dependent and unit-specific": synthetic tests "miss more than 60% of defective GPUs", so detection runs on the real training workload, with replay (SDCHunter) or online detection (AEGIS). | **Dominated.** The bottleneck is *triggering* a fault, not *seeing* one. A single synthetic fp64 workload is exactly the kind of test shown to miss faults. Bitwise comparison of any deterministic output already makes a missed error negligible, so the 2⁻²⁵⁶ figure answers the wrong question. |
| Detecting precision downgrades (TF32, bf16 accumulation, fused kernels) | Targeted test vectors that pin down rounding, accumulation order and extra bits of matrix units (Fasi, Higham, Mikaitis and Pranesh 2021); accurate tensor-core models (Khattak and Mikaitis 2025); FPRev, which reveals floating-point accumulation orders (Xie et al., USENIX ATC '25); documented TF32 defaults. | **Dominated.** These tools name the specific property in a few dot products. A pass/fail network mixes up precision, ordering and faults. |
| Differential testing of compilers and runtimes | Fuzzers such as NNSmith, NeuRI, WhiteFox and TorchProbe. They cover thousands of operator combinations, with tolerances or equivalence-preserving mutations. | **Dominated.** The original network's order sensitivity is a disqualifier: legitimate reorderings would look like bugs. The K = 8 variant removes that objection, but it is still one fixed graph. |
| Determinism audits | `torch.use_deterministic_algorithms`, bitwise-alignment tools in production (OpGuard), batch-invariant kernels. | **Dominated.** Hashing your own model's outputs across runs is cheaper, and it tests the kernels you actually ship. |

What remains:
- A self-contained, vendor-neutral smoke test of whether a transformer stack computes exactly at a stated precision,
  with a reference that needs no golden device: the same script and answer on CPU, CUDA and ROCm. It complements the
  tools above and does not replace them.
- A teaching tool for silent wrong answers, non-associativity, the avalanche effect and localising the first
  divergence.

A stronger testing claim would need all of: an order-robust network in the target format; runs on bf16 and fp32
tensor-core paths with randomised messages; a direct comparison with targeted test vectors and golden random-GEMM tests.

## Further sources (checked on 2026-11-27, not cited in the paper)

| Topic | Source |
|---|---|
| Silent data corruption | Meta (2025), *How Meta keeps its AI hardware reliable*, <https://engineering.fb.com/2025/07/22/data-infrastructure/how-meta-keeps-its-ai-hardware-reliable/>; OpGuard, OSDI '26, <https://www.usenix.org/conference/osdi26/presentation/zhou-ziming>; Gemini 1.0, arXiv 2312.11805; Llama 3, arXiv 2407.21783 |
| Numerics of matrix units | Khattak and Mikaitis (2025), *Accurate Models of NVIDIA Tensor Cores*, arXiv 2512.07004 |
| Compiler testing | NeuRI, arXiv 2302.02261; WhiteFox (OOPSLA 2024), arXiv 2310.15991; TorchProbe, arXiv 2310.20078 |
| Algorithm-based fault tolerance | ATTNChecker, arXiv 2410.11720; GEMM with online fault tolerance (ICS 2023), arXiv 2305.01024 |
| Long reasoning | Shojaee et al. (NeurIPS 2025), *The Illusion of Thinking*, arXiv 2506.06941 |
