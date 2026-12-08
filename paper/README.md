# The paper

`main.tex` is the paper, in plain LaTeX (`article`, natbib, TikZ and pgfplots), so that it can be submitted to arXiv
as source. It is the single source for the results and is extended step by step as results come in. (It replaced
the earlier working draft `sha256/PAPER_DRAFT.md` on 2026-11-27; that file is in the git history.)

| File | Content |
|---|---|
| `main.tex`, `references.bib` | The paper and its checked bibliography |
| [`literature_notes.md`](literature_notes.md) | Reading notes on the related work, verbatim quotations, the wording of the novelty claim, the reassessment of the testing use |
| [`literature_survey_2026-11-27.txt`](literature_survey_2026-11-27.txt) | The arXiv novelty survey: every paper searched, with hit counts |
| [`literature_survey_2026-11-28.txt`](literature_survey_2026-11-28.txt) | The second arXiv search (precision, bit-exactness, constructed looped transformers): every query and hit |
| [`literature_survey_2026-11-30.txt`](literature_survey_2026-11-30.txt) | The third search (arXiv, Hugging Face, GitHub, OpenReview) |
| [`literature_survey_2026-12-08.txt`](literature_survey_2026-12-08.txt) | The fourth search, right before submission: every query and hit, verdict per claim |
| [`../evidence/README.md`](../evidence/README.md) | The file behind every claim of the paper |

Placeholders for running experiments are marked with `\pending{...}` and render in orange.

Rules: every number in the paper is measured and has its source in the repository; anything proposed says so. Every
entry in `references.bib` was checked against its primary source on 2026-11-27; a comment above each entry names
the source. Check every new entry the same way before adding it.

## Build

The paper is built in a WSL instance with TeX Live (Ubuntu 24.04, `texlive-latex-extra`, `texlive-science`,
`texlive-pictures`, `latexmk`, `biber`, `poppler-utils`), installed at `E:\WSL\Ubuntu-wsp-exactness`:

On Windows, double-click `build.cmd`, or run in PowerShell:

```powershell
.\paper\build.ps1            # build in WSL, then open paper\build\main.pdf
.\paper\build.ps1 -NoOpen    # build only
.\paper\build.ps1 -Clean     # full rebuild
```

The script finds the folder's WSL path itself, writes the full log to `paper/build.log`, and prints the last lines
of it if the build fails. Directly in WSL or Git Bash:

```bash
wsl -d Ubuntu-wsp-exactness -- sh -c 'cd /mnt/<drive>/<path to the repository>/paper && sh build.sh'   # -> paper/build/main.pdf
```

From Git Bash, keep the `sh -c '…'` form: Git Bash rewrites a bare `/mnt/...` argument into a Windows path.

Any TeX Live with `latexmk` works the same way: `cd paper && latexmk`. The build output in `build/` is not committed.

For arXiv, upload `main.tex`, `references.bib` and the generated `build/main.bbl`.
