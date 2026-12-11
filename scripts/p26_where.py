"""Phase 26 (offline, no API calls): where does the long-line path lose its points on MemLens?
1. Where the evidence sits: has_answer turns by role, needle images, per question type.
2. Selection coverage of the gold rounds for each selection variant, and accuracy by coverage.
3. Failure split of a path: no gold round opened / some / all opened but answered wrong.
python -I -X utf8 scripts/p26_where.py [dev|test]"""
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "dev"
QIDS = set(json.load(open(ROOT / f"results/memlens_{SPLIT}.json")))
RAW = [it for it in json.load(open(ROOT / "data/MemLens/dataset_32k.json", encoding="utf-8")) if it["question_id"] in QIDS]


def evidence_roles():
    by = collections.defaultdict(collections.Counter)
    for it in RAW:
        ans = set(it["answer_session_ids"])
        roles = collections.Counter()
        for sid, turns in zip(it["haystack_session_ids"], it["haystack_sessions"]):
            if sid not in ans:
                continue
            for t in turns:
                if t.get("has_answer"):
                    roles[t["role"]] += 1
                if any(im["file"].startswith("needle_images/") for im in (t.get("images") or [])):
                    roles["needle_" + t["role"]] += 1
        ty = it["question_type"]
        by[ty]["questions"] += 1
        by[ty]["has_answer user turns"] += roles["user"]
        by[ty]["has_answer assistant turns"] += roles["assistant"]
        by[ty]["needle images"] += roles["needle_user"] + roles["needle_assistant"]
        by[ty]["q with assistant-only text evidence"] += int(roles["assistant"] > 0 and roles["user"] == 0)
        by[ty]["q with any assistant evidence"] += int(roles["assistant"] > 0)
        by[ty]["q with needle image"] += int(roles["needle_user"] + roles["needle_assistant"] > 0)
    print(f"== evidence location, MemLens {SPLIT} ({len(RAW)} questions)")
    keys = ["questions", "has_answer user turns", "has_answer assistant turns", "needle images",
            "q with any assistant evidence", "q with assistant-only text evidence", "q with needle image"]
    for ty in sorted(by):
        print(f"  {ty:28s} " + " | ".join(f"{k}: {by[ty][k]}" for k in keys))


def load(name):
    p = ROOT / f"results/p25/{SPLIT}/{name}.jsonl"
    if not p.exists():
        return None
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p, encoding="utf-8")}


C = "cnoassist+shortid+telegraph"
FILES = {
    "lite std": f"toc38-40__read-medium__gemini-2.5-flash-lite__{C}",
    "lite long": f"toc38-40__read-medium__gemini-2.5-flash-lite__snip600__{C}",
    "lite long+notes": f"toc38-40__readn-medium__gemini-2.5-flash-lite__snip600__{C}",
    "lite rag40": f"rag-40__read-medium__gemini-2.5-flash-lite__{C}",
    "strong std": f"toc38-40__read-low__gemini-3.8-flash__{C}",
    "strong long": f"toc38-40__read-low__gemini-3.8-flash__snip600__{C}",
    "strong union": f"tocu38-40-40__read-low__gemini-3.8-flash__{C}",
    "strong rag40": f"rag-40__read-low__gemini-3.8-flash__{C}",
}


def coverage():
    print(f"\n== coverage of the gold rounds and accuracy by coverage ({SPLIT})")
    for name, f in FILES.items():
        d = load(f)
        if d is None:
            continue
        rows = list(d.values())
        n = len(rows)
        acc = sum(r["score"] for r in rows) / n
        nl = sum(r["n_loaded"] for r in rows) / n
        cov = sum(r["cov"] for r in rows) / n
        full = sum(r["full"] for r in rows) / n
        anyc = sum(r["any"] for r in rows) / n
        b = collections.defaultdict(list)
        for r in rows:
            b["none" if r["any"] == 0 else ("full" if r["full"] == 1 else "part")].append(r["score"])
        s = " | ".join(f"{k}: n={len(v)} acc={100 * sum(v) / len(v):.1f}" for k, v in sorted(b.items()))
        print(f"  {name:16s} acc {100 * acc:.1f} rounds {nl:.1f} cov {100 * cov:.1f} any {100 * anyc:.1f} full {100 * full:.1f} || {s}")


def by_type(names):
    print(f"\n== accuracy by question type ({SPLIT})")
    ds = {n: load(FILES[n]) for n in names if load(FILES[n]) is not None}
    types = sorted({r["x"] for d in ds.values() for r in d.values()})
    subs = sorted({(r["x"], r["y"]) for d in ds.values() for r in d.values()})
    print("  " + " " * 44 + "   n  " + "  ".join(f"{n:>15s}" for n in ds))
    for ty in types:
        cnt = sum(1 for r in next(iter(ds.values())).values() if r["x"] == ty)
        print(f"  {ty:44s} {cnt:4d}  " + "  ".join(
            f"{100 * sum(r['score'] for r in d.values() if r['x'] == ty) / max(1, sum(1 for r in d.values() if r['x'] == ty)):15.1f}"
            for d in ds.values()))
    for ty, sub in subs:
        cnt = sum(1 for r in next(iter(ds.values())).values() if (r["x"], r["y"]) == (ty, sub))
        print(f"    {ty[:20] + ' / ' + str(sub):42s} {cnt:4d}  " + "  ".join(
            f"{100 * sum(r['score'] for r in d.values() if (r['x'], r['y']) == (ty, sub)) / max(1, cnt):15.1f}" for d in ds.values()))


if __name__ == "__main__":
    evidence_roles()
    coverage()
    by_type(["lite std", "lite long", "lite long+notes", "lite rag40"])
    by_type(["strong std", "strong long", "strong union", "strong rag40"])
