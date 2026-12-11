#!/bin/bash
# Phase 26, further stages (a separate file: p26_runs.sh must not be edited while it runs). Same conventions.
#   scripts/p26_more.sh hires | rule | tocu
cd "$(dirname "$0")/.." || exit 1
export PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe; else PY=.venv/bin/python; fi
LG=results/p26/logs
CA="--compact noassist,shortid,telegraph"
S=gemini-3.8-flash; L=gemini-2.5-flash-lite
mkdir -p $LG results/p26/dev results/p26/test
run() {   # run <split: dev|test> <log name> <reader> <extra args...>
  local split=$1 name=$2 reader=$3; shift 3
  $PY scripts/p25_run.py --bench memlens --split 32k --qids_file results/memlens_$split.json --reader $reader $CA \
      --workers ${P26_WORKERS:-8} --outdir results/p26/$split "$@" > $LG/${name}_$split.log 2>&1
  grep '^{' $LG/${name}_$split.log >> $LG/summary.jsonl
}
case $1 in
  hires)    # probe: the strong reader reads the few opened rounds at high image resolution (development questions)
    run dev hires_s $S --snippet 600 --cond "toc38:40|read:high"
    echo "DONE $(date +%H:%M)" > $LG/STATUS_hires ;;
  rule)     # a per-round length rule whose index differs from the 600-character index (development questions)
    R=${P26_RULE:-g:0.8:0.1:600}
    for sp in ${P26_SPLITS:-dev test}; do
      run $sp rule_l $L --vis_rule $R --cond "toc38:40|read:medium"
      run $sp rule_s $S --vis_rule $R --cond "toc38:40|read+toc:low" --cond "toc38:40|read:low"
    done
    echo "DONE $(date +%H:%M)" > $LG/STATUS_rule ;;
  tocu)     # long lines, index to the reader, plus the 40 most similar rounds (strong reader)
    for sp in ${P26_SPLITS:-dev}; do
      run $sp tocu_s $S --snippet 600 --cond "tocu38:40:40|read+toc:low"
    done
    echo "DONE $(date +%H:%M)" > $LG/STATUS_tocu ;;
  oracle)   # ceiling of each reader: only the annotated evidence rounds (development + test)
    for sp in dev test; do
      run $sp oracle_l $L --cond "oracle|read:medium"
      run $sp oracle_s $S --cond "oracle|read:low"
    done
    echo "DONE $(date +%H:%M)" > $LG/STATUS_oracle ;;
  *) echo "usage: $0 hires|rule|tocu|oracle"; exit 1 ;;
esac
