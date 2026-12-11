"""Phase 25: compare candidate widened paths on stored per-question outputs (no API calls).

python scripts/p25_analyze.py [results/p25/dev] [--ref lite=<file stem> --ref strong=<file stem>]
Prints, per reader: accuracy, rounds given to the reader, cost per 1,000 questions, and the paired difference to the
standard path and to the reader's current widened path with a bootstrap interval over questions (for our own reading
of the noise on 233 questions; the paper reports point estimates).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LITE, STRONG = "gemini-2.5-flash-lite", "gemini-3.8-flash"
C200, C600 = "__cnoassist+shortid+telegraph", "__snip600__cnoassist+shortid+telegraph"


def load(p):
    R = {}
    for line in open(p, encoding="utf-8"):
        r = json.loads(line)
        R[r["qid"]] = r
    return R


def boot(d, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return 100 * d.mean(), 100 * np.quantile(m, 0.025), 100 * np.quantile(m, 0.975)


def main():
    d = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else ROOT / "results/p25/dev"
    files = sorted(d.glob("*.jsonl"))
    for reader, res in ((LITE, "medium"), (STRONG, "low")):
        runs = {}
        for f in files:
            if f"__{reader}" not in f.name:
                continue
            cond, tail = f.stem.split(f"__{reader}")
            runs[cond + ("  [600]" if "snip600" in tail else "") + ("  [self-notes]" if "selfnotes" in tail else "")] = load(f)
        if not runs:
            continue
        std = runs.get(f"toc38-40__read-{res}")
        cur = runs.get(f"toc38-40__readn-{res}  [600]") if reader == LITE else runs.get(f"tocu38-40-40__read-{res}")
        rag = runs.get(f"rag-40__read-{res}")
        print(f"\n=== {reader}  ({d})")
        print("%-38s %5s %6s %6s %7s %7s | %-22s %-22s %-22s" % ("condition", "n", "acc", "rounds", "$/1k", "errors", "vs RAG@40", "vs standard", "vs current widened"))
        for name, R in sorted(runs.items(), key=lambda kv: -np.mean([r["score"] for r in kv[1].values()])):
            sc = [r["score"] for r in R.values()]
            row = "%-38s %5d %6.1f %6.1f %7.2f %7d |" % (name, len(R), 100 * np.mean(sc), np.mean([r.get("n_wide_raw", r["n_loaded"]) for r in R.values()]),
                                                        1000 * np.mean([r["usd"] for r in R.values()]), sum(1 for r in R.values() if r.get("error")))
            for ref in (rag, std, cur):
                if ref is None or ref is R:
                    row += " %-22s" % ("-" if ref is None else "(reference)")
                    continue
                q = sorted(set(R) & set(ref))
                m, lo, hi = boot([R[x]["score"] - ref[x]["score"] for x in q])
                row += " %-22s" % ("%+5.1f [%+5.1f,%+5.1f]" % (m, lo, hi))
            print(row)
        # by question type for the most informative runs
        types = sorted({r["x"] for R in runs.values() for r in R.values()})
        print("  by question type: " + " | ".join(types))
        for name, R in sorted(runs.items(), key=lambda kv: -np.mean([r["score"] for r in kv[1].values()])):
            print("  %-38s " % name + " | ".join("%5.1f" % (100 * np.mean([r["score"] for r in R.values() if r["x"] == t] or [0])) for t in types))


if __name__ == "__main__":
    main()
