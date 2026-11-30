# Literature notes

The reading notes behind the related-work section of [`main.tex`](main.tex): what each work does, what it does not
say, and verbatim quotations where they matter. The bibliography, with full author lists, venues and the source each
entry was checked against, is [`references.bib`](references.bib). The novelty survey of 2026-11-27 is recorded in
[`literature_survey_2026-11-27.txt`](literature_survey_2026-11-27.txt), the second search of 2026-11-28 (precision
and constructed looped transformers) in [`literature_survey_2026-11-28.txt`](literature_survey_2026-11-28.txt).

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
  API: Ben Newhouse, "Hand Crafted Transformers", 2023); the notebook itself was not read.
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
