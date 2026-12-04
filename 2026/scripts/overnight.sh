#!/bin/bash
# One-seed grid on the laptop GPU. Resumable: finished experiments are skipped.
#   nohup caffeinate -is bash scripts/overnight.sh > runs/overnight.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=../venv/bin/python
TAB=${TAB:-grid_seed42}; DEMOS=${DEMOS:-survivors}; TITLE=${TITLE:-One-seed grid}
run() { $PY scripts/run_grid.py --tab "$TAB" --demos "$DEMOS" --title "$TITLE" "$@" >> "runs/$TAB/runner.log" 2>&1; }
mkdir -p "runs/$TAB"
echo "$(date) phase A: autoregressive models and clinician-policy options"
run --kinds ar,clin
echo "$(date) phase B: reward models and stage 2, five runners in parallel"
run --names '^s2_ref_' &
run --names '^s2_ar_' &
for m in maxent gcl iqlearn; do run --names "^s[12]_${m}(_|\$)" & done
wait
echo "$(date) phase C: model sizing sweep"
run --kinds sizing --names '_d0.1$' &
run --kinds sizing --names '_d0.3$' &
wait
echo "$(date) finished"
