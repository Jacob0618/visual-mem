"""Similarity rank of the evidence rounds on the two text benchmarks, as a check on Fig. 1b. No API calls.

    python scripts/p23_text_ranks.py --memdelta <path to a Mem-Delta checkout>

The text benchmarks and their gemini-embedding-2 vectors are not part of this repository. This script reads them from a
local checkout of the Mem-Delta project (data/external/* and the embedding caches that its RAG runs left behind,
opened read-only) and fails if a vector is missing, so it never issues a request.

Units match the multimodal side: a round is two consecutive turns (LoCoMo) or one user turn with the assistant reply
(LongMemEval-S), embedded with the document prefix; questions use the query prefix. Evidence rounds are the rounds
that hold an annotated evidence turn (LoCoMo: dialogue ids of the `evidence` field; LongMemEval: turns flagged
`has_answer`). Rounds are ranked by cosine similarity to the question.

Outputs (paper_acl/figure_sources/rag_motivation/):
    text_evidence_rank.csv          share of evidence rounds beyond the top k, k = 10 ... 100, and the same shares for the
                                    multimodal benchmarks from results/p16/ranks_*.json
    text_evidence_rank_perq.json    evidence ranks per question (for joins with paired_scores.csv)
The script also prints the accuracy of the stored RAG and full-context runs of Fig. 1a (paired_scores.csv) on the
questions whose evidence lies inside or outside the budget of that run (100 turns = 50 rounds on LoCoMo, 30 rounds on
LongMemEval-S). The stored LoCoMo run ranked single turns, so this split is approximate there.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "paper_acl/figure_sources/rag_motivation"
MODEL = "gemini-embedding-2"
KS = (10, 20, 30, 40, 50, 100)
LOCOMO_CATS = {1, 2, 3, 4}          # the non-adversarial categories


class Store:
    """Read-only view of the Mem-Delta embedding cache (sqlite key-value store)."""

    def __init__(self, path):
        self.db = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True, timeout=120)

    def get(self, text, kind):
        k = hashlib.sha256(json.dumps(["emb", MODEL, kind, text]).encode("utf-8")).hexdigest()
        row = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        if row is None:
            raise KeyError(f"no cached {kind} embedding for: {text[:60]!r}")
        v = np.asarray(json.loads(row[0]), dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-9)


def evidence_ranks(M, qv, ev):
    order = np.argsort(-(M @ qv))
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(1, len(order) + 1)
    return [int(r) for r in rank[ev]]


def locomo(md, store):
    """Rounds are built exactly as in Mem-Delta's contrast/ext_bench.py, because the cache is keyed by their text.
    Question ids follow paired_scores.csv: <sample id>::<index in the full question list>."""
    perq = {}
    for s in json.load(open(md / "data/external/locomo/locomo10.json", encoding="utf-8")):
        conv = s["conversation"]
        keys = sorted((k for k in conv if re.fullmatch(r"session_\d+", k)), key=lambda k: int(k.split("_")[1]))
        texts, cids, where = [], [], {}
        for k in keys:
            n, date = int(k.split("_")[1]), conv.get(k + "_date_time", "")
            lines = []
            for t in conv[k]:
                line = f'{t["speaker"]} said, "{t.get("text", "")}"'
                if t.get("blip_caption"):
                    line += f' and shared {t["blip_caption"]}.'
                lines.append((t.get("dia_id", ""), line))
            for i in range(0, len(lines), 2):
                cid = (n, i // 2)
                for dia, _ in lines[i:i + 2]:
                    where[dia] = cid
                cids.append(cid)
                texts.append(f"[Session {n} | DATE: {date}]\n" + "\n".join(x for _, x in lines[i:i + 2]))
        M = np.stack([store.get(t, "doc") for t in texts])
        for j, q in enumerate(s["qa"]):
            if q["category"] not in LOCOMO_CATS:
                continue
            gold = {where[d] for e in q.get("evidence", []) for d in re.findall(r"D\d+:\d+", str(e)) if d in where}
            ev = [i for i, c in enumerate(cids) if c in gold]
            if ev:
                perq[f'{s["sample_id"]}::{j}'] = evidence_ranks(M, store.get(q["question"], "query"), ev)
    return perq


def lme_ranks(md, store):
    data = json.load(open(md / "data/external/longmemeval/longmemeval_s_cleaned.json", encoding="utf-8"))
    folder = md / ".cache/ext_emb/lme"
    perq, skipped = {}, 0
    for x in data:
        order_s = sorted(range(len(x["haystack_sessions"])), key=lambda i: (x["haystack_dates"][i], i))
        vecs, gold = [], []
        for i in order_s:
            sess, sid = x["haystack_sessions"][i], x["haystack_session_ids"][i]
            v = np.load(folder / (re.sub(r"[^A-Za-z0-9_.-]", "_", sid) + ".npy")).astype(np.float32)
            if v.shape[0] != (len(sess) + 1) // 2:
                raise ValueError(f"cached vectors of session {sid} do not match its rounds")
            vecs.append(v)
            gold += [any(m.get("has_answer") for m in sess[r:r + 2]) for r in range(0, len(sess), 2)]
        M = np.concatenate(vecs)
        M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
        ev = [i for i, g in enumerate(gold) if g]
        if not ev:
            skipped += 1
            continue
        perq[str(x["question_id"])] = evidence_ranks(M, store.get(x["question"], "query"), ev)
    print("LongMemEval-S questions without a flagged evidence turn (skipped):", skipped)
    return perq


def summary(name, perq, unit):
    ranks = [r for v in perq.values() for r in v]
    row = {"benchmark": name, "questions": len(perq), "evidence_rounds": len(ranks), "unit": unit}
    for k in KS:
        row[f"beyond{k}_pct"] = round(100 * sum(r > k for r in ranks) / len(ranks), 1)
    for k in (30, 40, 50):
        row[f"questions_missing_at{k}_pct"] = round(100 * sum(max(v) > k for v in perq.values()) / len(perq), 1)
    return row


def miss_cost(name, perq, budget):
    sc = {r["qid"]: (float(r["rag_score"]), float(r["full_context_score"]))
          for r in csv.DictReader(open(SRC / "paired_scores.csv", encoding="utf-8")) if r["benchmark"] == name}
    inside = [sc[q] for q, v in perq.items() if q in sc and max(v) <= budget]
    outside = [sc[q] for q, v in perq.items() if q in sc and max(v) > budget]
    f = lambda L, i: 100 * sum(x[i] for x in L) / max(1, len(L))  # noqa: E731
    print(f"{name}: evidence inside the top {budget} rounds: n={len(inside)}, RAG {f(inside, 0):.1f}, full context {f(inside, 1):.1f} | "
          f"outside: n={len(outside)}, RAG {f(outside, 0):.1f}, full context {f(outside, 1):.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--memdelta", required=True, help="root of a local Mem-Delta checkout with data/external and .cache")
    a = ap.parse_args()
    md = Path(a.memdelta)
    store = Store(md / ".cache/llm.sqlite")
    P = {"LoCoMo": locomo(md, store), "LongMemEval-S": lme_ranks(md, store)}
    rows = [summary(n, p, "round of two consecutive turns") for n, p in P.items()]
    for b, n in (("memeye", "MemEye"), ("memlens", "MemLens-32k"), ("visualmem", "VisualMem"), ("camroll", "CamRoll")):
        R = json.load(open(ROOT / f"results/p16/ranks_{b}.json"))
        rows.append(summary(n, {q: list(v["gold"].values()) for q, v in R.items() if v["gold"]}, "round"))
    for r in rows:
        print(r)
    with open(SRC / "text_evidence_rank.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    json.dump(P, open(SRC / "text_evidence_rank_perq.json", "w"))
    miss_cost("LoCoMo", P["LoCoMo"], 50)
    miss_cost("LongMemEval-S", P["LongMemEval-S"], 30)
    print("wrote", SRC / "text_evidence_rank.csv")
