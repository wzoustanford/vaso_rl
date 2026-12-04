#!/bin/bash
# Revamped grid, then its conservative-penalty tab, on the laptop GPU (user, 2026-12-04). Resumable: finished
# experiments are skipped.        nohup caffeinate -is bash scripts/overnight_v2.sh > runs/overnight_v2.log 2>&1 &
# Pages: http://127.0.0.1:8792 (this grid only) and http://127.0.0.1:8790 (every tab).
cd "$(dirname "$0")/.." || exit 1
PY=../venv/bin/python
GRID=grid_v2_seed42; CQL=cql_v2_seed42
grid() { $PY scripts/run_grid.py --tab $GRID --plan grid_v2 --title "Revamped grid" --names "$1" >> runs/$GRID/runner.log 2>&1; }
cql() { $PY scripts/run_grid.py --tab $CQL --plan cql_v2 --title "Revamped grid: conservative penalty" --names "$1" >> runs/$CQL/runner.log 2>&1; }
mkdir -p runs/$GRID

echo "$(date) phase A: clinician model first (every WIS estimate needs it), then imitation and reward models (width 4) in parallel"
grid '^clin_transformer_val$'
for n in '^s1_ar$' '^s1_ar_all$' '^s1_maxent$' '^s1_gcl$' '^s1_iqlearn$'; do grid "$n" & done
wait

echo "$(date) phase B: stage-2 Q-learning, nine runners"
grid '^s2_ref_' &
for m in ar maxent gcl iqlearn; do
  grid "^s2_${m}_(aux|lam0.25|finetune)\$" &          # aux first: the fine-tuned arm starts from it
  grid "^s2_${m}_lam(0.5|1|2|4)\$" &
done
wait
$PY scripts/run_grid.py --tab $GRID --plan grid_v2 --title "Revamped grid" --table-only >> runs/$GRID/runner.log 2>&1   # every run, lambda chosen
$PY scripts/record_results.py $GRID >> runs/$GRID/runner.log 2>&1
echo "$(date) grid finished: $(ls runs/$GRID/*/result.json | wc -l) results, $(ls runs/$GRID/*/error.txt 2>/dev/null | wc -l) failed"

echo "$(date) phase C: conservative penalty on every stage-2 reward of the main table"
mkdir -p runs/$CQL
for d in runs/$GRID/clin_transformer_val runs/$GRID/s1_* runs/$GRID/s2_*; do
  [ -e "runs/$CQL/$(basename $d)" ] || ln -s "$PWD/$d" "runs/$CQL/$(basename $d)"
done
$PY scripts/run_grid.py --tab $CQL --plan cql_v2 --title "Revamped grid: conservative penalty" --plan-only >> runs/$CQL/runner.log 2>&1
for base in $($PY -c "import json; print(' '.join(sorted({e['name'] for e in json.load(open('runs/$CQL/tab.json'))['experiments'] if e.get('alpha') == 0})))"); do
  cql "^${base}_cql" &
done
wait
$PY scripts/run_grid.py --tab $CQL --plan cql_v2 --title "Revamped grid: conservative penalty" --table-only >> runs/$CQL/runner.log 2>&1
$PY scripts/record_results.py $CQL >> runs/$CQL/runner.log 2>&1
echo "$(date) penalty tab finished: $(ls runs/$CQL/*_cql*/result.json 2>/dev/null | wc -l) results"
