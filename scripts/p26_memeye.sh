#!/bin/bash
# Phase 26: does the per-round length rule change MemEye? Only two histories have messages longer than 200 characters
# (Card_Playlog_Test: 26 of 30 lines change; Cartoon_Entertainment_Companion: 4 of 299); the other six histories keep an
# identical index, so their calls and results are unchanged by construction. Base index vs soft gate, both readers,
# standard reading (the strong reader also receives the index). MemEye judge = mm.judge on gemini-3.8-flash (as in the paper).
cd "$(dirname "$0")/.." || exit 1
export PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe; else PY=.venv/bin/python; fi
LG=results/p26/logs; O=results/p26/memeye
CA="--compact noassist,shortid,telegraph"
S=gemini-3.8-flash; L=gemini-2.5-flash-lite
R=${P26_RULE:-g:0.8:0.1:600}
T="Card_Playlog_Test Cartoon_Entertainment_Companion"
mkdir -p $LG $O
run() {   # run <log name> <reader> <extra args...>
  local name=$1 reader=$2; shift 2
  $PY scripts/p25_run.py --bench memeye --split all --tasks $T --reader $reader $CA --workers ${P26_WORKERS:-8} \
      --outdir $O "$@" > $LG/memeye_$name.log 2>&1
  grep '^{' $LG/memeye_$name.log >> $LG/summary.jsonl
}
run l_base $L --cond "toc38:40|read:medium"
run l_gate $L --vis_rule $R --cond "toc38:40|read:medium"
run s_base $S --cond "toc38:40|read+toc:low"
run s_gate $S --vis_rule $R --cond "toc38:40|read+toc:low"
echo "DONE $(date +%H:%M)" > $LG/STATUS_memeye
