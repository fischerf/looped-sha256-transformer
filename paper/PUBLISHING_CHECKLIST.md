# Before publishing the paper

A checklist of what is still open before `paper/main.tex` goes to arXiv. Tick items off here, and commit each change.
Started 2026-11-27.

## 0. Before anything is published (GitHub public, Hugging Face, arXiv)

- [ ] **Talk to the employer.** The work is a private hobby project, unrelated to the author's job; confirm that the
  employment contract claims no rights to it (in Germany: § 69b UrhG for software; the employee-inventions act,
  ArbnErfG, including the duty to notify of free inventions, § 18). Publishing on arXiv, GitHub or Hugging Face is a
  disclosure: in Europe a later patent on anything disclosed is no longer possible (no grace period).
- [ ] **Choose the licenses** afterwards. Since 2026-11-27 the repository grants none ("All rights reserved", `NOTICE`;
  `LICENSE` removed). To decide: the code and the ONNX models (Apache-2.0 includes a patent grant; MIT does not),
  and the arXiv license of the paper (irrevocable per version; "arXiv.org perpetual, non-exclusive license" keeps
  every option open, a later version can switch to CC BY). Then update `NOTICE`, README, `CITATION.cff` (`license`),
  the docs/html footer, `AUTHOR` in `onnx/export_onnx.py` (re-export the models) and `package.json`.
- [ ] Keep the GitHub repository private until both are settled.

## 1. Author details (the author decides; nothing is added without explicit approval)

- [x] Author name: Florian Fischer (in `main.tex` since 2026-11-27).
- [ ] **Affiliation:** an institution, or "Independent Researcher", with city and country.
- [ ] **Contact e-mail** for the corresponding author: which address (personal, or a dedicated project address)?
- [ ] **ORCID iD** (recommended; free at <https://orcid.org>): makes the author identity unambiguous and verifiable.
- [x] Copyright holder in `NOTICE`: Florian Fischer (since 2026-11-27). `CITATION.cff` names the author; add the
  repository URL (`repository-code`), a version and a release date when the repository is public.

## 2. Statements the paper must contain

- [x] **Use of AI tools.** arXiv requires authors to report significant use of generative AI, does not allow AI tools
  as authors, and holds the named authors fully responsible for all content, including errors and wrong references
  (policy checked on info.arxiv.org on 2026-11-27). In `main.tex` since 2026-11-27, in the author's wording:
  > **Use of AI tools.** The networks, experiments, analysis scripts and much of the text were developed with AI, used
  > as a coding and writing assistant under the author's direction. Every number in this paper is produced by scripts
  > in the accompanying repository and can be rerun; the references were checked against their primary sources.
- [x] **Code availability:** <https://github.com/fischerf/looped-sha256-transformer>, with the submodule
  `external/LoopedWSP` (pin `2752cd9`), in the "Reproducibility" paragraph and a footnote on page 1 (2026-11-27).
  The repository is still private: make it public before submitting.
- [x] **Acknowledgements:** the LoopedWSP authors (network format and runner, MIT) and Draguns et al. (NeurIPS 2024;
  the earlier SHA-256 transformer, for the inspiration), in `main.tex` and `README.md` (2026-11-27).
- [x] **Broader impact** (2026-11-27): no attack on SHA-256; the dual use with respect to the backdoor of Draguns et al.
  (weight noise and weight scanning as defences) named, with the measured limits; in `main.tex` and `README.md`.
- [ ] Funding and competing interests: optional on arXiv; decide whether to state "none".

## 3. arXiv logistics

- [ ] **Endorsement:** arXiv has an endorsement system; a first submission to a category such as cs.LG may need an
  endorsement by an author already active there. Only the existence of the rule was checked, not its details:
  check it in the arXiv account before submitting.
- [ ] Choose the primary category (likely cs.LG; cross-lists perhaps cs.CR, cs.NE) and the arXiv license.
- [ ] Upload `main.tex`, `references.bib` and the generated `build/main.bbl`; build once from a clean folder first
  (`paper\build.ps1 -Clean`).
- [ ] Remove "Working draft" from the title footnote, and the "Draft of" date.

## 4. Content checks

- [ ] **Repeat the novelty survey** right before submitting (last one: 2026-11-27, `literature_survey_2026-11-27.txt`).
  The field produced about 45 papers on weight-space programming in November 2026 alone.
- [ ] **Streaming variant (Section "Streaming: one call per chunk", added 2026-11-28):** the paper claims no novelty
  for it, only the measurements. Before claiming any, search in full text for written or compiled transformers that
  process input in chunks with a state passed between calls, and compare with learned segment recurrence
  (e.g. Transformer-XL, Recurrent Memory Transformer; not yet checked against the primary sources). An arXiv
  abstract search on 2026-11-28 found no written transformer that hashes in chunks.
- [ ] Read Newhouse's `HandCrafted.ipynb` itself (only the repository was checked), or drop the detail it supports.
- [ ] Every number in the paper agrees with the README, the claim-to-file table in `evidence/README.md` and the raw
  results; no `\pending`.
- [ ] Every new reference checked against its primary source, with the source named above its entry in
  `references.bib`.
- [ ] Final privacy check of the repository and its history (no home paths, account names or other personal data
  beyond what the author approved), then `python evidence/make_checksums.py --verify`.

## 5. Experiments that would strengthen the paper (optional, decide before submitting)

- [ ] 16 bits on long messages: K = 1 (binary lookup) in bfloat16 on 1,975 bytes, and K = 4 in float16 on 600 and
  1,975 bytes (hours on the CPU; so far only K = 1 in bfloat16 on 600 bytes).
- [ ] Re-quantising the constant indicators and the phase counter (the error-correction step of Giannou et al.) and
  measuring the noise tolerance again.
- [ ] Random-message correctness tests (thousands of messages) and per-round tests from random internal states.
  Done 2026-11-28 (`sha256/experiments/random_messages.py`): K = 8 with fused float32 GPU attention fails from
  1,694 bytes (paper, Section 6; 45 random messages). In float64 on the RX 7900 XTX (the user's
  decision, 2026-11-28): the original over every length, 1,976 / 1,976 correct (`random_messages_campaign.py
  --plan xtx-float64`); K = 8 and `k8_bp` only as a sample of 13 lengths, 13 / 13 correct each. In fused float32 on the
  RTX 3060 also only samples (the user's decision): the same 13 lengths, `k8` 10 / 13 (wrong from 1,694 bytes), `k8_bp`
  13 / 13. Still to do: per-round tests from random internal states. Decide whether `k8_bp` should replace `k8` in `onnx/models/`, and test the float32 ONNX file on GPU
  execution providers.
- [ ] Larger samples for the noise thresholds (more texts and seeds).
