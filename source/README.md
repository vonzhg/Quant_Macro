# Lecture Sources

The LaTeX/LyX sources, figures, and lab notebooks behind the decks published in
[`../slides/`](../slides/) and [`../labs/`](../labs/). Everything here is *source*: the site ships
compiled PDFs, and this tree is what they are compiled from.

Folder names are historical and do not line up with the topic numbers on the site, so the mapping
matters:

| Folder | Site topic | Deck published as |
|---|---|---|
| `1-2_intro/` | 1 · AI for Economics Research | `Lec_2026_1_AI_v3.pdf` (built from `Economics_AI_v3`) |
| | 2 · Introduction to Quantitative Macro | `Lec_2026_2_quant_macro.pdf` |
| `3-python/` | 3 · Programming Basics | `Lec_2026_3_Python_PyTorch.pdf` |
| | 3A · AI Coding for Dynamic Equilibrium Models | `Lec_2026_3A_AI_Coding.pdf` |
| `4-computation_basics/` | 4 · Numerical Methods | `Lec_2026_4_computation_basics.pdf` |
| `5-machine_learning/` | 5 · Introduction to Machine Learning | `Lec_2026_5_Machine_learning.pdf` |
| `6-macro_model_ML/` | 6 · Solving Macro Models with ML | `Lec_2026_6_ML_Macro.pdf` |
| `7-8_dynamic_models/` | 7 · Numerical Solution Methods | `Lec_2026_7_Dynamic_models.pdf` |
| | 8 · Advanced Methods & Accuracy | `Lec_2026_8_Advanced_methods_accuarcy.pdf` |
| | 9 · Perturbation & Projection | `Lec_2026_9_Pert_Proj.pdf` |
| `10-MPI/` | 10 · High-Performance & Parallel Computing | `Lec_2026_10_HPC.pdf` (from `Lec6_HPC`) |
| `11_HA_model/` | 11 · Heterogeneous Agents with ML | `Lec_2026_11_ML_HA_models.pdf` |
| `12-OLG/` | 12 · Heterogeneous-Agent OLG | `Lec_2026_12_OLG.pdf` (from `Lecture_14_OLG`) |
| `13_Asset_Pricing/` | *retired* — asset pricing with ML | — |
| `14_RL/` | *retired* → sister course, Lecture 5 | — |
| `15-MFG/` | *retired* — mean field games | — |
| `16_LLM/` | *retired* → sister course, Lectures 7–8 | — |

The four retired topics are described on [`../archive/retired-topics.html`](../archive/); their
sources are kept here so the decks can be rebuilt if they ever return to the syllabus.

`Notebooks/` holds the lab notebooks — the published subset is mirrored into `../labs/` — plus
helper scripts, the `my-macro-project.zip` Claude Code starter, and `old/` for superseded versions.
`Refinement_2026/Feng_slides_feedback.txt` is the slide-review feedback that drove the 2026 revision.

Each folder carries several generations of a deck (`Economics_AI_v1/v2/v3`, `Lec1_AI`,
`AI_economics_v2`, …). The table above names the one actually published; the rest are kept for
reference. When in doubt, a PDF's internal `CreationDate` is the reliable signal of which build is
newest — file modification times in this tree were flattened by an earlier sync and cannot be trusted.

## Building a deck

All 2026 decks are Beamer with the Metropolis theme, sharing a common preamble:
`\documentclass[10pt,english,aspectratio=169]{beamer}`, colors `RedTitle` (0,0,200), `LightGray`
(230,230,230), `VeryLightGray` (245,245,245), `\date{Spring 2026}`, and a
`\insertframenumber / \inserttotalframenumber` footer.

```bash
cd 7-8_dynamic_models
pdflatex Lec_2026_9_Pert_Proj.tex
pdflatex Lec_2026_9_Pert_Proj.tex     # second pass resolves refs and the frame counter
```

Where a deck uses BibTeX, run `pdflatex` → `bibtex` → `pdflatex` twice. Build artifacts
(`.aux .log .nav .snm .toc .out .vrb .synctex.gz`) are git-ignored and never committed.

Some figures have filenames with spaces (`Screen Shot 2022-06-13 at 12.48.12 PM.png`) or a
misleading extension — `1-2_intro/pic/neoclastruct.jpg`, `1-2_intro/pic/quant.jpg` and
`5-machine_learning/opt_growth.jpg` are actually PNGs, and `3-python/ai.jpg` is a WebP. The `.tex`
files reference them exactly as named, so **do not rename them** without updating the
`\includegraphics` calls.

See [`CLAUDE.md`](CLAUDE.md) and [`AGENTS.md`](AGENTS.md) for authoring conventions.

## Provenance and known gaps

This tree was transferred from the instructor's Mac, verified, and repaired on 2026-07-29. Every
PDF, PNG, notebook and archive passes an integrity check — PDF `%%EOF`, PNG `IEND`, parseable
notebook JSON — with two exceptions, both faults in the original rather than in the copy:

- **`Notebooks/Lab5C_LLM_TextAsData.ipynb`** — malformed JSON, breaks at character 37 912. Not
  published on the site; its subject (LLMs and text as data) is covered by the sister course.
- **Two saved readings are lost** — see `Refinement_2026/readings/README.md`.

Third-party material is deliberately kept out of this public repository: the saved readings, and the
Aruoba–Fernández-Villaverde–Rubio-Ramírez (2006) article that `Notebooks/AI-assisted example/` is
benchmarked against. Both are cited in place rather than redistributed.
