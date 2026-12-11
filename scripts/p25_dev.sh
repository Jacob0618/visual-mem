#!/bin/bash
# Phase 25: one widened path for both readers. Candidates on the MemLens development questions (233), Gemini judge.
#   scripts/p25_dev.sh lite | strong | strong2 | ...   (re-running is free: every call is cached)
# The key is read from the environment (GEMINI_API_KEY); nothing is written to disk.
cd "$(dirname "$0")/.." || exit 1
export PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe; else PY=.venv/bin/python; fi
LG=results/p25/logs; O=results/p25/dev; Q=results/memlens_dev.json
CA="--compact noassist,shortid,telegraph"
mkdir -p $LG $O
run() {   # run <log name> <reader> <extra args...>
  local name=$1 reader=$2; shift 2
  $PY scripts/p25_run.py --bench memlens --split 32k --qids_file $Q --reader $reader $CA --workers ${P25_WORKERS:-8} --outdir $O "$@" > $LG/$name.log 2>&1
  grep '^{' $LG/$name.log >> $LG/summary_$name.jsonl
}
case $1 in
  lite)
    L=gemini-2.5-flash-lite
    # references and candidates that keep the base index (200 characters): the selection call is shared by all of them
    run lite_a $L --cond "rag:40|read:medium" --cond "toc38:40|read:medium" --cond "tocu38:40:40|read:medium" \
        --cond "tocu38:40:20|read:medium" --cond "toc38:40|readn:medium" --cond "toc38:40|readnw20:medium" \
        --cond "toc38:40|readnw40:medium" --cond "tocu38:40:20|readn:medium"
    # longer index lines (600 characters): the current lightweight path, and the same selection without notes
    run lite_b $L --snippet 600 --cond "toc38:40|readn:medium" --cond "toc38:40|read:medium" --cond "toc38:40|readnw40:medium"
    echo "DONE $(date +%H:%M)" > $LG/STATUS_lite ;;
  strong)   # references (RAG@40, standard path, current strong widened path) and the main unified candidate
    S=gemini-3.8-flash
    run strong_a $S --cond "toc38:40|read:low" --cond "toc38:40|readnw40:low" --cond "tocu38:40:40|read:low" --cond "rag:40|read:low"
    echo "DONE $(date +%H:%M)" > $LG/STATUS_strong ;;
  strong2)  # the current lightweight path given to the strong reader, and the other candidates
    S=gemini-3.8-flash
    run strong_b $S --snippet 600 --cond "toc38:40|readn:low" --cond "toc38:40|read:low"
    run strong_c $S --cond "tocu38:40:20|readn:low" --cond "toc38:40|readn:low"
    echo "DONE $(date +%H:%M)" > $LG/STATUS_strong2 ;;
  rest)     # everything still missing after the first two stages, one process at a time (see p25_run.py on why)
    S=gemini-3.8-flash; L=gemini-2.5-flash-lite
    run strong_a2 $S --cond "tocu38:40:40|read:low" --cond "rag:40|read:low"
    run strong_b $S --snippet 600 --cond "toc38:40|read:low" --cond "tocu38:40:40|read:low" --cond "toc38:40|readn:low"
    run lite_c $L --snippet 600 --cond "tocu38:40:40|read:medium" --cond "toc38:40|readnw40:medium"
    echo "DONE $(date +%H:%M)" > $LG/STATUS_rest ;;
  toc)      # the reader also receives the index (ids shared with the opened rounds: no short ids), base and long lines
    S=gemini-3.8-flash; L=gemini-2.5-flash-lite; CA="--compact noassist,telegraph"
    run toc_s600 $S --snippet 600 --cond "toc38:40|read+toc:low" --cond "toc38:40|read:low"
    run toc_l600 $L --snippet 600 --cond "toc38:40|read+toc:medium" --cond "toc38:40|read:medium"
    run toc_s200 $S --cond "toc38:40|read+toc:low"
    run toc_l200 $L --cond "toc38:40|read+toc:medium"
    echo "DONE $(date +%H:%M)" > $LG/STATUS_toc ;;
  test)     # confirmation, run once: MemLens test (466), both readers; references and the chosen path (long lines only)
    S=gemini-3.8-flash; L=gemini-2.5-flash-lite; O=results/p25/test; Q=results/memlens_test.json; mkdir -p $O
    run test_l200 $L --cond "rag:40|read:medium" --cond "toc38:40|read:medium"
    run test_l600 $L --snippet 600 --cond "toc38:40|read:medium" --cond "toc38:40|readn:medium"
    run test_s600 $S --snippet 600 --cond "toc38:40|read:low"
    run test_s200 $S --cond "toc38:40|read:low" --cond "rag:40|read:low" --cond "tocu38:40:40|read:low"
    echo "DONE $(date +%H:%M)" > $LG/STATUS_test ;;
  test2)    # after the first confirmation: one path with all three additions for both readers (long lines, notes on the
            # selected rounds, the 40 most similar rounds in raw form), test questions and the missing development run
    S=gemini-3.8-flash; L=gemini-2.5-flash-lite; O=results/p25/test; Q=results/memlens_test.json
    run test2_l $L --snippet 600 --cond "toc38:40|readnw40:medium"
    run test2_s $S --snippet 600 --cond "toc38:40|readnw40:low"
    O=results/p25/dev; Q=results/memlens_dev.json
    run dev2_s $S --snippet 600 --cond "toc38:40|readnw40:low"
    echo "DONE $(date +%H:%M)" > $LG/STATUS_test2 ;;
  *) echo "usage: $0 lite|strong|strong2|rest|toc|test|test2"; exit 1 ;;
esac
