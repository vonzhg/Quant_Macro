#!/usr/bin/env zsh
# ─────────────────────────────────────────────────────────────
#  Launch a RISE Slideshow from the AI/ML Notebooks folder
#
#  Usage:
#    ./launch_rise_slideshow.sh                  # pick from menu
#    ./launch_rise_slideshow.sh Lab3_foo.ipynb   # open directly
# ─────────────────────────────────────────────────────────────

NOTEBOOKS_DIR="/Users/zfeng/Library/CloudStorage/OneDrive-Personal/Teachings/AI_ML/Lecture_notes_2026/Notebooks"

# Load pyenv so the right Python/Jupyter is found
export PYENV_ROOT="$HOME/.pyenv"
export PATH="$PYENV_ROOT/bin:$PATH"
eval "$(pyenv init --path)"
eval "$(pyenv init -)"

# ── Check RISE is installed ───────────────────────────────────
if ! pip show jupyterlab-rise &>/dev/null; then
    echo "RISE not found. Installing..."
    pip install jupyterlab-rise
fi

cd "$NOTEBOOKS_DIR" || { echo "Cannot cd to $NOTEBOOKS_DIR"; exit 1; }

# ── Select notebook ───────────────────────────────────────────
if [[ -n "$1" ]]; then
    NOTEBOOK="$1"
    if [[ ! -f "$NOTEBOOK" ]]; then
        echo "Error: '$NOTEBOOK' not found in $NOTEBOOKS_DIR"
        exit 1
    fi
else
    echo ""
    echo "  Available notebooks:"
    echo "  ─────────────────────────────────────────"
    NOTEBOOKS=( *.ipynb )
    local COUNT=${#NOTEBOOKS[@]}
    for i in {1..$COUNT}; do
        printf "  [%2d]  %s\n" "$i" "${NOTEBOOKS[$i]}"
    done
    echo "  ─────────────────────────────────────────"
    echo ""
    printf "  Enter number (1-%d): " "$COUNT"
    read CHOICE

    if ! [[ "$CHOICE" =~ ^[0-9]+$ ]] || (( CHOICE < 1 || CHOICE > COUNT )); then
        echo "Invalid selection. Exiting."
        exit 1
    fi
    NOTEBOOK="${NOTEBOOKS[$CHOICE]}"
fi

echo ""
echo "──────────────────────────────────────────────────"
echo "  RISE Slideshow"
echo "  Notebook: $NOTEBOOK"
echo "  URL:      http://localhost:8888/lab"
echo ""
echo "  In JupyterLab → open the notebook → click the"
echo "  presentation icon (▶ bar chart) or press Alt+R"
echo "──────────────────────────────────────────────────"
echo ""

# Open JupyterLab pointing straight at the chosen notebook
jupyter lab "$NOTEBOOK"
