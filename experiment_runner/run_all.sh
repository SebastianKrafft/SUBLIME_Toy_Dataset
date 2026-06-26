#!/usr/bin/env bash
# run_all.sh — patches SUBLIME, runs all presets, collects metrics, plots.
# Flags: --dry-run  --validate  --epochs N  --ntrials N  --gpu N
# Run from repo root containing csbm_control/ and SUBLIME/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CTRL_DIR="$REPO_ROOT/csbm_control"
RUNNER_DIR="$CTRL_DIR/experiment_runner"
SUBLIME_DIR="$REPO_ROOT/SUBLIME"
DATA_DIR="$CTRL_DIR/data"
RESULTS_DIR="$REPO_ROOT/results"

EPOCHS=1000
NTRIALS=3
GPU=0
DRY=""
VALIDATE=0

# --- argument parsing -------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)   DRY="--dry-run" ;;
        --validate)  VALIDATE=1 ;;
        --epochs)    EPOCHS="$2"; shift ;;
        --ntrials)   NTRIALS="$2"; shift ;;
        --gpu)       GPU="$2"; shift ;;
        *)           echo "Unknown argument: $1"; exit 1 ;;
    esac
    shift
done

echo "repo=$REPO_ROOT  epochs=$EPOCHS  ntrials=$NTRIALS  gpu=$GPU"
[[ -n "$DRY" ]]      && echo "DRY-RUN"
[[ $VALIDATE -eq 1 ]] && echo "VALIDATE enabled"

if [[ ! -d "$SUBLIME_DIR" ]]; then
    echo "ERROR: SUBLIME/ not found. Clone it first: git clone --depth 1 https://github.com/TrustAGI-Lab/SUBLIME.git"
    exit 1
fi

echo "[1/4] Patching SUBLIME …"
python3 "$RUNNER_DIR/setup_sublime.py" --sublime_dir "$SUBLIME_DIR"

if [[ $VALIDATE -eq 1 ]]; then
    echo "[2/4] Running pipeline validation …"
    python3 "$RUNNER_DIR/validate_pipeline.py" \
        --ctrl_data "$DATA_DIR" \
        --out "$REPO_ROOT/results_synthetic"
else
    echo "[2/4] Skipping validation (pass --validate to run it)"
fi

echo "[3/4] Running SUBLIME …"
python3 "$RUNNER_DIR/run_suite.py" \
    --data_dir    "$DATA_DIR" \
    --sublime_dir "$SUBLIME_DIR" \
    --results_dir "$RESULTS_DIR" \
    --epochs  "$EPOCHS" \
    --ntrials "$NTRIALS" \
    --gpu     "$GPU" \
    $DRY

if [[ -n "$DRY" ]]; then
    echo "[4/4] Skipping collect + plot (dry-run mode)"
else
    echo "[4/4] Collecting metrics …"
    python3 "$RUNNER_DIR/collect_results.py" \
        --results_dir "$RESULTS_DIR" \
        --data_dir    "$DATA_DIR" \
        --out         "$RESULTS_DIR/metrics_summary.json"

    python3 "$RUNNER_DIR/plot_results.py" \
        --summary "$RESULTS_DIR/metrics_summary.json" \
        --out_dir "$RESULTS_DIR/figures"

    echo "Done.  Figures: $RESULTS_DIR/figures/"
fi
