"""Phase 26 (offline; no key needed, cached descriptions only): what index does each line-length rule produce?
For every benchmark present on this machine and every rule: user-snippet length per round, share of rounds whose line
changes against the 200-character and the 600-character index, history visibility under both definitions of a round's
content, and the size of the index.
python -X utf8 scripts/p26_rule_stats.py [memlens_dev memeye visualmem]"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import mm  # noqa: E402
import mm2  # noqa: E402
from run_mm import episodes  # noqa: E402

RULES = [None, "fixed600", "q:0.8:600", "q:0.9:600", "q:1.0:600", "g:0.8:0.1:600", "g:0.9:0.05:600", "b:0.9:4:600",
         "lin:600", "round|q:0.45:600"]


def load(bench):
    if bench == "memlens_dev":
        return episodes("memlens", "32k", json.load(open(ROOT / "results/memlens_dev.json")))
    if bench == "memlens_test":
        return episodes("memlens", "32k", json.load(open(ROOT / "results/memlens_test.json")))
    if bench == "visualmem":
        return episodes("visualmem", "all", json.load(open(ROOT / "results/p25/vm_qids_p012.json")))
    return episodes("memeye", "all", None)


def captions(eps):
    try:
        return mm.build_captions(eps, "short"), True
    except Exception as ex:  # noqa: BLE001  no key in the environment and a description is not cached
        print(f"   (image descriptions not cached here: {type(ex).__name__}; text-only statistics)")
        return {}, False


def setrule(rule):
    mm2.SNIPPET, mm2.VIS_RULE, mm2.VIS_SCOPE = 200, None, "user"
    if rule == "fixed600":
        mm2.SNIPPET = 600
    elif rule:
        if "|" in rule:
            mm2.VIS_SCOPE, rule = rule.split("|")
        mm2.VIS_RULE = rule


def main():
    mm2.NO_ASSIST = mm2.SHORT_IDS = mm2.TELEGRAPH = True
    for bench in sys.argv[1:] or ["memlens_dev", "memeye", "visualmem"]:
        eps = load(bench)
        seen, hist = set(), []
        for e in eps:   # one entry per distinct history
            k = (e.name if bench.startswith("memlens") else tuple(r.rid for r in e.rounds[:3]) + (len(e.rounds),))
            if k not in seen:
                seen.add(k)
                hist.append(e)
        caps, ok = captions(hist)
        n_rounds = sum(len(e.rounds) for e in hist)
        print(f"== {bench}: {len(hist)} histories, {n_rounds} rounds, descriptions {'yes' if ok else 'NO'}")
        lines = {}
        for rule in RULES:
            setrule(rule)
            L, full_u, Hu, Hr, size, txt = [], [], [], [], [], []
            for e in hist:
                vu, vr, chars = [], [], 0
                for r in e.rounds:
                    n = mm2.line_budget(r, caps)
                    ulen = len(" ".join(mm2.telegraph(r.user).split()))
                    L.append(min(n, ulen))
                    full_u.append(ulen <= n)
                    vu.append(mm2.round_visibility(r, caps, n, "user"))
                    vr.append(mm2.round_visibility(r, caps, n, "round"))
                    t = mm2.toc_line(r, {p: caps.get(p, "") for p in r.images}, e)
                    chars += len(t) + 1
                    txt.append(t)
                Hu.append(np.mean(vu)); Hr.append(np.mean(vr)); size.append(chars)
            lines[rule] = txt
            same200 = np.mean([a == b for a, b in zip(txt, lines[None])])
            same600 = np.mean([a == b for a, b in zip(txt, lines["fixed600"])]) if "fixed600" in lines else float("nan")
            print(f"  {str(rule or 'fixed200'):18s} snippet chars mean {np.mean(L):5.0f} | whole message shown {100 * np.mean(full_u):5.1f}% "
                  f"| H user {np.mean(Hu):.3f} (min {np.min(Hu):.2f}) | H round {np.mean(Hr):.3f} | index {np.mean(size) / 4:7.0f} tok "
                  f"| lines = 200-index {100 * same200:5.1f}% | = 600-index {100 * same600:5.1f}%")
        setrule(None)
        # distribution of round visibility at the base length (user scope)
        v = np.array([mm2.round_visibility(r, caps, 200, "user") for e in hist for r in e.rounds])
        qs = np.percentile(v, [5, 25, 50, 75, 95])
        print(f"  round visibility at 200 chars (user scope): mean {v.mean():.3f} sd {v.std():.3f} | percentiles 5/25/50/75/95 "
              + " ".join(f"{x:.2f}" for x in qs) + f" | share below 0.9: {100 * (v < 0.9).mean():.1f}% | below 0.7: {100 * (v < 0.7).mean():.1f}%")


if __name__ == "__main__":
    main()
