# Quantitative Macroeconomics with AI and Machine Learning

Course site by **Zhigang Feng** — twelve topics on how structural macroeconomic models are actually
solved and analyzed on a computer: computation and programming foundations, including Python from
scratch; numerical methods for dynamic models — dynamic programming, perturbation, projection, and
accuracy assessment; high-performance and parallel computing; machine learning for macroeconomics;
and heterogeneous-agent and life-cycle models. The organizing premise is that as AI takes over more
of the implementation, the economist's edge moves to **designing algorithms and validating
results** — the Research Architect.

🔗 **Live site:** https://vonzhg.github.io/Quant_Macro/
📺 **Recordings:** https://space.bilibili.com/2142649036/lists/7180709?type=season — nine lectures, ≈9½ hours, free

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vonzhg/Quant_Macro?quickstart=1)

**Prerequisites and where to go next.** The course assumes intermediate macroeconomics; no
programming background is needed — [Topic 3, Programming Basics for
Economists](https://vonzhg.github.io/Quant_Macro/syllabus.html#topic-3), teaches Python from
scratch. The AI frontier that builds on this — reinforcement learning in depth, language models as
economic measurement, and agentic research pipelines — is the companion course, [**AI for Economic
Research: Dynamic Models, Language, and Agents**](https://vonzhg.github.io/AI-ECON-2026/). The two
are designed as one sequence: classical methods → machine learning → agentic AI research.

> **Unlisted, not secret.** Every page carries `noindex, nofollow` and `robots.txt` disallows
> crawlers, so the site does not appear in search results — but this repository is public, so anyone
> with the link can read it. Treat the slide PDFs accordingly.

## Sister course

This is the **foundation** half of a pair. The AI frontier — reinforcement learning in depth,
language models as economic measurement, retrieval-augmented generation, and agentic research
pipelines — is [**AI for Economic Research: Dynamic Models, Language, and
Agents**](https://vonzhg.github.io/AI-ECON-2026/).

```
Classical Methods  →  ML & Deep Learning  →  Agentic AI Research
└──────────── this site ────────────┘     └──── sister site ────┘
```

The two cite each other from their ecosystem blocks and share a stylesheet, so they read as one
system. Four topics that used to close this syllabus (asset pricing with ML, RL, mean field games,
LLMs) moved on — see [`archive/retired-topics.html`](archive/retired-topics.html).

## For learners

- **Everything** — syllabus, slides, labs, recordings — is linked from the
  [course home page](https://vonzhg.github.io/Quant_Macro/).
- **Slides** are free PDF downloads, no password. Each page carries a copyright watermark; please
  don't redistribute or repost them without permission.
- **Labs** run in **GitHub Codespaces** (click the badge — any GitHub account works, on your own
  free monthly quota) or **locally**:

  ```bash
  git clone --filter=blob:none https://github.com/vonzhg/Quant_Macro.git
  cd Quant_Macro
  python -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt   # CPU PyTorch — small wheel
  jupyter lab
  ```

  `--filter=blob:none` skips the LaTeX sources, which are most of the repo's size. Every notebook is
  CPU-only and runs offline once its data is bundled. No API keys, no GPU.

## Structure

```
index.html               Course home (topics, quick links, recordings callout)
syllabus.html            Full syllabus — twelve topics, conceptual content + hands-on sessions
recordings.html          The Bilibili series, mapped topic by topic
slides/                  13 watermarked decks, 1,033 slides (built by tools/build_slides.py)
labs/                    12 Jupyter notebooks + the Claude Code starter project
archive/
  retired-topics.html    Former Topics 13–16 and where each went
  single-page-2026.html  The February 2026 single-page site, kept as a record
source/                  LaTeX/LyX sources, figures, and notebook originals
tools/
  build_slides.py        Build slides/ from source/ masters, stamping the watermark
  watermark.tex          The copyright overlay (shared with the sister site)
  check_site.py          Pre-push checks — links, anchors, watermarks, numeric claims
assets/style.css         Shared stylesheet (byte-identical to the sister site's)
.devcontainer/           Codespaces environment (Python 3.11 + PyTorch + Jupyter)
```

Licensing is split: the notebooks and site code fall under the repository `LICENSE`, while the slide
PDFs are **© Zhigang Feng** and shared for personal study only.

## For the instructor — maintain & extend

### Publish

Pages is served from `main` at `/ (root)` (**Settings → Pages**). Push to `main` and the site
refreshes within about a minute. Nothing to build — `.nojekyll` means files are served verbatim.

Before pushing, run the checks:

```bash
python3 tools/check_site.py
```

It exits non-zero on failure and verifies every relative link and `#anchor`, that every deck page
carries the watermark, that every notebook parses, that each page declares `noindex`, and that
numbers quoted in prose still match what is on disk.

### Update a deck

Edit the LaTeX master under `source/`, rebuild it, then rebuild the published copy:

```bash
cd source/7-8_dynamic_models && pdflatex Lec_2026_9_Pert_Proj.tex && pdflatex Lec_2026_9_Pert_Proj.tex
cd ../.. && python3 tools/build_slides.py 9
```

`build_slides.py` holds the topic → master → published-filename mapping and stamps the watermark on
every page. If the slide count changed, update it in `slides/index.html` and `syllabus.html` —
`check_site.py` will tell you if you forget.

### Add a lab

Put the notebook in `labs/`, add a `res-row` to `labs/index.html` keyed by topic, and mention it in
the matching topic of `syllabus.html`. Topics 9 and 10 are the two still marked *in preparation*.

### Retire or restore a topic

Retiring: move its section out of `syllabus.html` into `archive/retired-topics.html` with a note on
where it went, drop its deck row from `slides/index.html`, and leave the sources in `source/`.
Restoring reverses that — the sources for all four retired topics are still there.

*Deployment options, the watermark recipe, and other private notes live in the git-ignored
`DEPLOY_NOTES.local.md`.*
