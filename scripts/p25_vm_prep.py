"""Phase 25: VisualMem images for this machine. Downscale the fetched originals (scripts/p10_fetch_visualmem.py ->
data/visualmem_data/) to 1,024 pixels on the longer side, as JPEG, into data/visualmem_data_1024/ (the layout that
src/data_visualmem.py reads), and write the question ids of the personas used for the check.

python scripts/p25_vm_prep.py [persona indices, default: 0 1 2]
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC, DST = ROOT / "data/visualmem_data", ROOT / "data/visualmem_data_1024"


def one(rel: str) -> str:
    src = ROOT / "data" / rel
    dst = (DST / Path(rel).relative_to("visualmem_data")).with_suffix(".jpg")
    if dst.exists() or not src.exists():
        return "skip" if dst.exists() else "missing"
    dst.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(src).convert("RGB")
    w, h = im.size
    s = 1024 / max(w, h)
    if s < 1:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    im.save(dst, "JPEG", quality=90)
    return "done"


def main():
    personas = [int(x) for x in sys.argv[1:]] or [0, 1, 2]
    d = json.load(open(ROOT / "data/VisualMem/data.json", encoding="utf-8"))
    need, qids = set(), []
    for p in d:
        for e in p["events"]:
            for t in e["conversation"]:
                if t.get("image_path"):
                    need.add(t["image_path"])
            for q in e.get("questions") or []:
                if q.get("type") == "image":
                    need.update(v for v in q["choices"].values() if isinstance(v, str) and v.endswith((".jpg", ".png", ".jpeg")))
                for k in ("query_image_path", "image_path"):
                    if q.get(k):
                        need.add(q[k])
                if p["idx"] in personas:
                    qids.append(f"vm{p['idx']}_{e['event_id']}_{q['id']}")
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, sorted(need)))
    print({k: res.count(k) for k in sorted(set(res))}, "| images needed:", len(need))
    out = ROOT / "results/p25"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(qids, open(out / f"vm_qids_p{''.join(map(str, personas))}.json", "w"))
    print("personas", personas, "->", len(qids), "questions")


if __name__ == "__main__":
    main()
