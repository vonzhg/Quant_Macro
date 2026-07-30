# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

The lecture source tree for **"Quantitative Macroeconomics with AI and Machine Learning"** — the
twelve-topic course published at <https://vonzhg.github.io/Quant_Macro/>. It targets economics PhD
students who know dynamic programming and macro theory but are new to ML/DL, and it runs from
classical computational methods through machine learning for heterogeneous-agent models.

This folder is `source/` inside the site repo. The compiled decks the site serves live one level up
in `../slides/`; `../labs/` mirrors the published subset of `Notebooks/`. See `README.md` here for
the folder → topic → published-filename mapping, which is the thing you will need most often.

**Scope boundary.** Language models, RAG, and agentic AI are *not* this course — they belong to the
sister course, **AI for Economic Research** (<https://vonzhg.github.io/AI-ECON-2026/>). The sources
for those retired topics (`14_RL/`, `16_LLM/`) are still here for reference, and a 2026 revision of
that material was developed separately in `AI-ML-2026/FullCourse_10Lecs/`, which is what the sister
site publishes. Do not pull those decks into this site — cross-link instead.

## Repository Structure

- **`1-2_intro/`, `3-python/`, `4-computation_basics/`, `5-machine_learning/`, `6-macro_model_ML/`, `7-8_dynamic_models/`, `10-MPI/`, `11_HA_model/`, `12-OLG/`** — Sources for the twelve published topics. Folder numbering is historical and does **not** match topic numbers; use the table in `README.md`.
- **`13_Asset_Pricing/`, `14_RL/`, `15-MFG/`, `16_LLM/`** — Retired topics (formerly 13–16). Kept so the decks can be rebuilt if they return to the syllabus.
- **`Notebooks/`** — Jupyter notebooks for the labs, plus helper scripts (`launch_jupyterlab.sh`), the `my-macro-project.zip` starter, and `old/` for superseded versions.
- **`Refinement_2026/`** — `Feng_slides_feedback.txt`, the slide-review notes behind the 2026 revision.

Each folder holds several generations of a deck; only the build named in `README.md` is published.
Prefer a PDF's internal `CreationDate` over its file mtime when deciding which build is newest — the
mtimes in this tree were flattened by an earlier sync.

## LaTeX Build

All slides use Beamer with the Metropolis theme. To compile any deck, work in its own folder:

```bash
cd 7-8_dynamic_models
pdflatex Lec_2026_9_Pert_Proj.tex
pdflatex Lec_2026_9_Pert_Proj.tex
```

Some lectures (Lec07) use BibTeX — run `pdflatex` → `bibtex` → `pdflatex` × 2 if references don't resolve.

## Beamer Template Conventions

All 2026 slides share a common preamble (canonical source: `Lec01–08`):

- `\documentclass[10pt,english,aspectratio=169]{beamer}` with Metropolis theme
- Colors: `RedTitle` (0,0,200), `LightGray` (230,230,230), `VeryLightGray` (245,245,245)
- Footer: `\insertframenumber / \inserttotalframenumber`
- Every lecture opens: Title frame → Lecture Agenda frame → `\section{}` structure
- `\date{Spring 2026}` in all files
- Course title: `\title[AI \& ML for Quant Macro]{AI and Machine Learning for Quantitative Macroeconomics}`
- Use `listings` + `xcolor` for colored code blocks

One caveat carried over from the 2026 revision: the AI-coding deck (`3-python/Lec_2026_3A_AI_Coding`)
was authored with a divergent preamble — different color names, missing packages — so check its
preamble against the list above before editing it rather than assuming it matches the others.

## Key Design Decisions

- **Audience framing**: Explain ML/RL concepts through the lens of dynamic programming and macro theory that students already know (e.g., RL ↔ Bellman equation, actor-critic ↔ policy/value function iteration).
- **Content overlap is intentional**: Bellman equation introduced in Lec01 and applied progressively in Lec04/05/06; actor-critic previewed in Lec04 before full theory in Lec05; embeddings in Lec07 (linguistic) vs Lec08 (retrieval).
- **Slide density**: More slides is better — instructor can skip, but cannot stretch thin content. Targets: 1hr ≈ 20–25 slides, 2hr ≈ 30–40+ slides.
- **Feedback applied to Lec09**: Agenda slide first, 5-pillar workflow visible throughout, key-bindings in appendix, consistent comparison headers, colored code listings. See `Refinement_2026/Feng_slides_feedback.txt`.

## Notebooks

Labs use Python with PyTorch, CPU-only. Notebook → published topic pairings:

| Notebook | Topic |
|---|---|
| `Lab1_Generic_vs_Specification_Prompting` | 1 · AI for Economics Research |
| `Lab2A_Intro_Computation` | 2 · Introduction to Quantitative Macro |
| `Lab3_Programming_Basics` | 3 · Programming Basics |
| `my-macro-project.zip` | 3A · AI Coding (Claude Code starter) |
| `Lab4_Numerical_Methods` | 4 · Numerical Methods |
| `Lab5A_MachineLearning_Basics`, `Lab5B_fomc_minutes_10y_model` | 5 · Machine Learning |
| `Lab6A_Dynamic_Models` (VFI), `Lab6B_Dynamic_Models` (neural nets) | 6 · Solving Macro Models with ML |
| `Lab7_Numerical_Methods` | 7 · Numerical Solution Methods |
| `Lab8_Advanced_Methods` | 8 · Advanced Methods & Accuracy |
| `Lab11A_KS1998_Pytorch` | 11 · Heterogeneous Agents with ML |
| `Lab12_OLG` | 12 · Heterogeneous-Agent OLG |

Topics 9 and 10 have no notebook yet. `Lab13_Asset_pricing` is not published — it belonged to
retired Topic 13. `Lab5C_LLM_TextAsData` is not published either: its JSON is malformed, and its
subject moved to the sister course.

Classical numerical methods — VFI, time iteration, EGM, perturbation, projection, HPC — are the
core of *this* course, and every topic here was also taught on camera. The recordings are on
Bilibili and are linked from `../recordings.html`; the 2026 University of Miami season is
<https://space.bilibili.com/2142649036/lists/7180709>.
