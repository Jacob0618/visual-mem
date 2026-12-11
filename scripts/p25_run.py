"""Phase 25 (unified widened path): run_mm2 with the MemLens judge on a Gemini model.

The paper's MemLens numbers are judged by Qwen3-VL-235B through OpenRouter. This machine has only a Gemini key, so the
exploration judges every condition with the official MemLens judge prompts on P25_JUDGE (default gemini-3.8-flash).
Scores from this script are comparable with each other, not with the paper's MemLens columns.

Usage: as scripts/run_mm2.py (same arguments). Set PYTHONUTF8=1 on Windows.
  P25_NOTE_MODEL=reader   the note writer of the readn* modes is the reader model instead of gemini-2.5-flash-lite
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
(ROOT / "results/mm2").mkdir(parents=True, exist_ok=True)

import mm2  # noqa: E402

JUDGE = os.environ.get("P25_JUDGE", "gemini-3.8-flash")
_judge = mm2.memlens_judge


def memlens_judge(qa, pred, model=None):
    return _judge(qa, pred, model=model or JUDGE)


mm2.memlens_judge = memlens_judge

if os.environ.get("P25_NOTE_MODEL") == "reader":
    # the reader writes its own notes: take the reader name from the command line
    args = sys.argv
    if "--reader" in args:
        mm2.EVA_MAP_MODEL = args[args.index("--reader") + 1]

import gem  # noqa: E402
import json  # noqa: E402


def spend(since: float = 0.0, tag_prefix=None) -> dict:
    """gem.spend() that skips unparsable lines: two processes appending to cache/usage.jsonl at the same time can tear
    a line (seen once on Windows), and one torn line would otherwise end a run after its condition is written."""
    tot = {}
    if not gem.USAGE_LOG.exists():
        return tot
    for line in open(gem.USAGE_LOG, encoding="utf-8", errors="replace"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r["t"] < since or (tag_prefix and not str(r.get("tag") or "").startswith(tag_prefix)):
            continue
        p = gem.PRICES.get(r["model"], {})
        if r.get("tag") == "embed":
            usd = r["chars"] / 4 / 1e6 * p.get("text", 0) + r["images"] * 258 / 1e6 * p.get("image", 0)
        else:
            usd = ((r["prompt"] - r["cached"]) * p.get("in", 0) + r["cached"] * p.get("cached", 0)
                   + (r["out"] + r["thoughts"]) * p.get("out", 0)) / 1e6
        tot[r["model"]] = tot.get(r["model"], 0) + usd
    tot["TOTAL"] = sum(tot.values())
    return {k: round(v, 4) for k, v in tot.items()}


gem.spend = spend

import run_mm2  # noqa: E402

run_mm2.spend = spend   # run_mm2 imports the name directly

if __name__ == "__main__":
    run_mm2.main()
