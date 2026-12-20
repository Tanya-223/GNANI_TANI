#!/bin/zsh
# Runs the full back-half of the pipeline (Stages 4-7 + report) on ALL segments.
# TTA failure is non-fatal (arbitration handles a missing TTA file).
set -e
cd /Users/I584430/gnani
export PATH="/opt/homebrew/bin:$PATH"
. .venv/bin/activate

echo "===== Stage 4+5: quality signals + LLM-judge (all segments) ====="
python -I src/05_quality.py output/manifests/02_segments.jsonl \
    output/manifests/04_gnani.jsonl output/manifests/05_quality.jsonl

echo "===== Stage 4: TTA self-consistency (uncertain subset, cap 800) ====="
python -I src/06_tta.py output/manifests/05_quality.jsonl \
    output/manifests/02_segments.jsonl output/manifests/06_tta.jsonl 800 || \
    echo "!! TTA step failed/partial — continuing (non-fatal)."

echo "===== Stage 6: arbitration + tiers ====="
python -I src/07_arbitrate.py output/manifests/05_quality.jsonl \
    output/manifests/06_tta.jsonl output/manifests/07_decisions.jsonl

echo "===== Stage 7: assemble final dataset ====="
python -I src/08_assemble.py

echo "===== Metrics report ====="
python -I src/09_report.py

echo "===== BACK-HALF COMPLETE ====="
