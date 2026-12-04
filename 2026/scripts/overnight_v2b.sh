#!/bin/bash
# Repair of overnight_v2.sh (2026-12-04). Two of its nine phase-B runners crashed at start-up reading tab.json while
# another runner was rewriting it (s2_ar_lam0.5-4 and s2_maxent_lam0.5-4 never ran), and the penalty tab took each
# method's lambda as chosen under any clinician model. Both are fixed in run_grid.py. This script
#   1. starts the penalty runs on GCL lambda 1 and IQ-Learn lambda 4 (their lambda runs are all done),
#   2. runs the eight missing lambda runs, rebuilds the grid's table,
#   3. starts the penalty runs on the lambda then chosen for AR and MaxEnt,
#   4. waits for every penalty run (also the seven started by overnight_v2.sh), rebuilds the penalty tab's table.
# Resumable.     nohup caffeinate -is bash scripts/overnight_v2b.sh > runs/overnight_v2b.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=../venv/bin/python
GRID=grid_v2_seed42; CQL=cql_v2_seed42
grid() { $PY scripts/run_grid.py --tab $GRID --plan grid_v2 --title "Revamped grid" "$@" >> runs/$GRID/runner.log 2>&1; }
cql() { $PY scripts/run_grid.py --tab $CQL --plan cql_v2 --title "Revamped grid: conservative penalty" "$@" >> runs/$CQL/runner.log 2>&1; }
link() { for d in runs/$GRID/s2_*; do [ -e "runs/$CQL/$(basename $d)" ] || ln -s "$PWD/$d" "runs/$CQL/$(basename $d)"; done; }

echo "$(date) penalty runs on GCL lambda 1 and IQ-Learn lambda 4; the eight missing lambda runs"
cql --names '^s2_gcl_lam1_cql' &
cql --names '^s2_iqlearn_lam4_cql' &
for m in ar maxent; do for l in 0.5 1 2 4; do grid --names "^s2_${m}_lam${l}\$" & sleep 5; done; done
while pgrep -f -- "--tab $GRID .*--names \^s2_(ar|maxent)_lam" > /dev/null; do sleep 60; done
grid --table-only
$PY scripts/record_results.py $GRID >> runs/$GRID/runner.log 2>&1
echo "$(date) grid complete: $(ls runs/$GRID/*/result.json | wc -l) results, $(ls runs/$GRID/*/error.txt 2>/dev/null | wc -l) failed"

link
cql --plan-only
bases=$($PY -c "import json; print(' '.join(e['name'] for e in json.load(open('runs/$CQL/tab.json'))['experiments'] if e.get('alpha') == 0 and e['name'].startswith(('s2_ar_lam', 's2_maxent_lam'))))")
echo "$(date) penalty runs on the chosen AR and MaxEnt lambdas: $bases"
for b in $bases; do cql --names "^${b}_cql" & sleep 5; done
while pgrep -f -- "--tab $CQL .*--names" > /dev/null; do sleep 120; done
cql --table-only
$PY scripts/record_results.py $CQL >> runs/$CQL/runner.log 2>&1
echo "$(date) penalty tab complete: $(ls runs/$CQL/*_cql*/result.json 2>/dev/null | wc -l) of 44 results, $(ls runs/$CQL/*/error.txt 2>/dev/null | wc -l) failed"
