#!/bin/bash
# Phase 26: one index rule for both readers; what the reader gets besides the opened rounds. MemLens-32k, Gemini judge
# (scripts/p25_run.py), development (233) and test (466) questions. Selections are shared with phase 25 (cached).
#   scripts/p26_runs.sh toc | union | rule | selfnotes | hires      (re-running is free: every call is cached)
# ONE API process at a time. The key is read from the environment (GEMINI_API_KEY); nothing is written to disk.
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
  toc)      # long lines; the reader also receives the index (short ids, opened rounds name their index line)
    for sp in dev test; do
      run $sp toc_l $L --snippet 600 --cond "toc38:40|read+toc:medium"
      run $sp toc_s $S --snippet 600 --cond "toc38:40|read+toc:low"
    done
    echo "DONE $(date +%H:%M)" > $LG/STATUS_toc ;;
  union)    # long-line selection U the 40 most similar rounds, strong reader, test (dev is in results/p25/dev)
    run test union_s $S --snippet 600 --cond "tocu38:40:40|read:low"
    echo "DONE $(date +%H:%M)" > $LG/STATUS_union ;;
  rule)     # a smooth per-round length rule instead of 600 characters for every line (development questions)
    R=${P26_RULE:-lin:600}
    run dev rule_l $L --vis_rule $R --cond "toc38:40|read:medium"
    run dev rule_s $S --vis_rule $R --cond "toc38:40|read:low"
    echo "DONE $(date +%H:%M)" > $LG/STATUS_rule ;;
  *) echo "usage: $0 toc|union|rule"; exit 1 ;;
esac
