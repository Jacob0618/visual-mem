"""Phase 26: named paths on MemLens-32k, development / test / pooled, from the per-question files of phases 25 and 26
(no API calls). Paired bootstrap intervals are for our own reading of the noise; the paper reports point estimates.
python -X utf8 scripts/p26_analyze.py [--types]"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LITE, STRONG = "gemini-2.5-flash-lite", "gemini-3.8-flash"
C = "cnoassist+shortid+telegraph"
PATHS = {
    LITE: [("RAG@40", "rag-40__read-medium__{m}__{c}"),
           ("standard (200-char lines)", "toc38-40__read-medium__{m}__{c}"),
           ("long lines", "toc38-40__read-medium__{m}__snip600__{c}"),
           ("long lines + notes [current]", "toc38-40__readn-medium__{m}__snip600__{c}"),
           ("long lines + index to reader", "toc38-40__read+toc-medium__{m}__snip600__{c}"),
           ("long lines U top-40", "tocu38-40-40__read-medium__{m}__snip600__{c}"),
           ("soft gate g:0.8:0.1:600", "toc38-40__read-medium__{m}__visg-0.8-0.1-600__{c}"),
           ("annotated evidence only", "oracle__read-medium__{m}__{c}")],
    STRONG: [("RAG@40", "rag-40__read-low__{m}__{c}"),
             ("standard (200-char lines)", "toc38-40__read-low__{m}__{c}"),
             ("long lines", "toc38-40__read-low__{m}__snip600__{c}"),
             ("short lines U top-40 [current]", "tocu38-40-40__read-low__{m}__{c}"),
             ("long lines U top-40", "tocu38-40-40__read-low__{m}__snip600__{c}"),
             ("long lines + index to reader", "toc38-40__read+toc-low__{m}__snip600__{c}"),
             ("long lines + index, U top-40", "tocu38-40-40__read+toc-low__{m}__snip600__{c}"),
             ("long lines + notes (lite notes)", "toc38-40__readn-low__{m}__snip600__{c}"),
             ("long lines, high-res images", "toc38-40__read-high__{m}__snip600__{c}"),
             ("soft gate g:0.8:0.1:600", "toc38-40__read-low__{m}__visg-0.8-0.1-600__{c}"),
             ("soft gate + index to reader", "toc38-40__read+toc-low__{m}__visg-0.8-0.1-600__{c}"),
             ("annotated evidence only", "oracle__read-low__{m}__{c}")],
}
REFS = ["RAG@40", "long lines"]


def load(split, stem):
    for ph in ("p26", "p25"):
        p = ROOT / f"results/{ph}/{split}/{stem}.jsonl"
        if p.exists():
            return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8")}
    return None


def boot(d, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return 100 * d.mean(), 100 * np.quantile(m, 0.025), 100 * np.quantile(m, 0.975)


def main():
    out = {}
    for reader in (LITE, STRONG):
        runs = {}
        for name, pat in PATHS[reader]:
            stem = pat.format(m=reader, c=C)
            d, t = load("dev", stem), load("test", stem)
            if d is None and t is None:
                continue
            runs[name] = (d, t)
        print(f"\n=== {reader}")
        cur = "long lines + notes [current]" if reader == LITE else "short lines U top-40 [current]"
        print("%-33s %6s %6s %7s %6s %7s %4s | %s" % ("path", "dev", "test", "pooled", "rounds", "$/1k", "err",
                                                       " | ".join("%-21s" % ("pooled vs " + r[:11]) for r in REFS + [cur])))
        for name, (d, t) in runs.items():
            both = {**(d or {}), **(t or {})}
            acc = lambda R: (100 * np.mean([r["score"] for r in R.values()]) if R else float("nan"))  # noqa: E731
            pooled = acc(both) if (d and t) else float("nan")
            row = "%-33s %6.1f %6.1f %7.1f %6.1f %7.2f %4d |" % (
                name, acc(d), acc(t), pooled, np.mean([r.get("n_wide_raw", r["n_loaded"]) for r in both.values()]),
                1000 * np.mean([r["usd"] for r in both.values()]), sum(1 for r in both.values() if r.get("error")))
            out.setdefault(reader, {})[name] = {"dev": acc(d), "test": acc(t), "pooled": pooled, "n": len(both),
                                                "usd_1k": 1000 * float(np.mean([r["usd"] for r in both.values()]))}
            for ref in REFS + [cur]:
                if ref not in runs or ref == name:
                    row += " %-21s |" % ("(reference)" if ref == name else "-")
                    continue
                rb = {**(runs[ref][0] or {}), **(runs[ref][1] or {})}
                q = sorted(set(both) & set(rb))
                m, lo, hi = boot([both[x]["score"] - rb[x]["score"] for x in q])
                row += " %-21s |" % ("%+5.1f [%+5.1f,%+5.1f] n=%d" % (m, lo, hi, len(q)))
                out[reader][name]["vs " + ref] = [m, lo, hi, len(q)]
            print(row)
        if "--types" in sys.argv:
            types = sorted({(r["x"], r["y"]) for d, t in runs.values() for R in (d, t) if R for r in R.values()})
            print("  pooled accuracy by type (n): " + " | ".join(f"{y}" for _, y in types))
            for name, (d, t) in runs.items():
                both = {**(d or {}), **(t or {})}
                print("  %-33s " % name + " | ".join(
                    "%5.1f (%d)" % (100 * np.mean([r["score"] for r in both.values() if (r["x"], r["y"]) == ty] or [0]),
                                    sum(1 for r in both.values() if (r["x"], r["y"]) == ty)) for ty in types))
    (ROOT / "results/p26").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / "results/p26/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
