#!/usr/bin/env zsh
# ─────────────────────────────────────────────
#  Launch JupyterLab for AI/ML Lecture Notes
# ─────────────────────────────────────────────

NOTEBOOKS_DIR="/Users/zfeng/Library/CloudStorage/OneDrive-Personal/Teachings/AI_ML/Lecture_notes_2026/Notebooks"

# Load pyenv so the right Python/Jupyter is found
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init --path)"
eval "$(pyenv init -)"

echo "──────────────────────────────────────────"
echo "  Starting JupyterLab"
echo "  Notebooks: $NOTEBOOKS_DIR"
echo "  URL:       http://localhost:8888/lab"
echo "──────────────────────────────────────────"

jupyter lab --notebook-dir="$NOTEBOOKS_DIR"
