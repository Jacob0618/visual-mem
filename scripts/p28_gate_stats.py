"""Phase 28: what the Index Visibility Gate (IVG) does to the index. No answer is generated and nothing is judged.

For every benchmark present on the machine:
  - line visibility v(r) at the base length L0 (Eq. 3 of the paper) and the budget L(r) of the soft gate (Eq. 6);
  - which lines the gate lengthens, and visibility and index size with base lines, with the gate, and with every
    line at L_max;
  - the same index statistics for other (tau, sigma) and other L_max: how many lines keep the text they have under
    the paper's setting.
Output: results/p28/gate_stats.json (summaries, histograms of v(r), the grids). The first run on a machine writes
the image descriptions (one cached model call per image, about 0.001 USD each); with --offline the script stops
instead of calling the API. The budgets are computed here in closed form and checked against mm2.line_budget.

python -X utf8 scripts/p28_gate_stats.py [memeye memlens visualmem camroll] [--offline] [--tex]
  --tex            also write paper_acl/sections_polished/tab_gate.tex; alone, it only rewrites the table from the
                   stored statistics. Figure 4 reads the same file: python scripts/p23_figures.py gate
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import mm  # noqa: E402
import mm2  # noqa: E402
from run_mm import episodes  # noqa: E402

L0, LMAX, TAU, SIGMA = 200, 600, 0.8, 0.1          # the paper's setting
TAUS, SIGMAS = [0.6, 0.7, 0.8, 0.9], [0.0, 0.05, 0.1, 0.2]   # sigma 0 = hard threshold on v(r)
CAPS = [400, 600, 800, 1000]
EDGES = [round(0.05 * i, 2) for i in range(21)]
OUT = ROOT / "results/p28"
NAMES = {"memeye": "MemEye", "memlens": "MemLens-32k", "visualmem": "VisualMem", "camroll": "CamRoll"}


def memlens_qids(split):
    """Question ids of the MemLens split; without the list file, the keys of the tracked visibility file."""
    f = ROOT / f"results/memlens_{split}.json"
    if f.exists():
        return json.load(open(f))
    return sorted(json.load(open(ROOT / ("results/p16/hvis_memlens.json" if split == "test" else "results/p16/hvis_memlens_dev.json"))))


def load(bench):
    if bench == "memlens":      # the 466 test questions of the paper, one history each
        return episodes("memlens", "32k", memlens_qids("test"))
    if bench == "memlens_dev":
        return episodes("memlens", "32k", memlens_qids("dev"))
    return episodes(bench, "all", None)


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def budget(v0, ulen, tau, sigma, cap):
    """mm2.line_budget for the rule g:<tau>:<sigma>:<cap> (sigma 0: the hard threshold), from v(r) at L0."""
    if ulen <= L0:
        return L0
    w = (1.0 if v0 < tau else 0.0) if sigma == 0 else phi((tau - v0) / sigma)
    return int(round((L0 + (cap - L0) * w) / 10.0)) * 10


class Line:
    """One round: its telegraphed message, its descriptions, and what a line with an n-character snippet shows."""
    __slots__ = ("ut", "ulen", "caps", "full", "_vis", "_snip", "v0")

    def __init__(self, r, caps):
        self.ut = " ".join(mm2.telegraph(r.user).split())
        self.ulen = len(self.ut)
        self.caps = [caps.get(p, "") for p in r.images]
        self.full = set(mm2._words(r.user + " " + " ".join(self.caps)))
        self._vis, self._snip = {}, {}
        self.v0 = self.vis(L0)

    def snip(self, n):
        n = min(n, self.ulen) if self.ulen <= n else n
        if n not in self._snip:
            self._snip[n] = mm2._trunc(self.ut, n)
        return self._snip[n]

    def vis(self, n):
        n = min(n, self.ulen) if self.ulen <= n else n
        if n not in self._vis:
            if not self.full:
                self._vis[n] = 1.0
            else:
                line = set(mm2._words(self.snip(n) + " " + " ".join(mm2._trunc(c, 220) for c in self.caps)))
                self._vis[n] = len(self.full & line) / len(self.full)
        return self._vis[n]


def check(hist, caps, lines):
    """The closed form must reproduce the method's code: visibility, budgets under two rules, and index text length."""
    for rule, (tau, sigma, cap) in (("g:0.8:0.1:600", (TAU, SIGMA, LMAX)), ("g:0.6:0.2:800", (0.6, 0.2, 800))):
        mm2.VIS_RULE, mm2.VIS_SCOPE, mm2.SNIPPET = rule, "user", L0
        bad = 0
        for e, ls in zip(hist, lines):
            for r, ln in zip(e.rounds, ls):
                if mm2.line_budget(r, caps) != budget(ln.v0, ln.ulen, tau, sigma, cap):
                    bad += 1
        assert bad == 0, f"{bad} budgets differ from mm2.line_budget under {rule}"
    mm2.VIS_RULE = "g:0.8:0.1:600"
    for e, ls in list(zip(hist, lines))[:5]:
        for r, ln in zip(e.rounds, ls):
            assert abs(mm2.round_visibility(r, caps, L0) - ln.v0) < 1e-12
        want = len(mm2.toc(e, caps))
        mm2.VIS_RULE = None
        base = len(mm2.toc(e, caps))
        mm2.VIS_RULE = "g:0.8:0.1:600"
        got = base + sum(len(ln.snip(budget(ln.v0, ln.ulen, TAU, SIGMA, LMAX))) - len(ln.snip(L0)) for ln in ls)
        assert want == got, (e.name, want, got)
    mm2.VIS_RULE = None


def hidden(hist, caps):
    """Content words that a base line does not show although it holds the whole message: by cause."""
    n = {"words": 0, "hidden": 0, "function_word_dropped_by_compression": 0, "description_beyond_220_chars": 0}
    for e in hist:
        for r in e.rounds:
            cs = [caps.get(p, "") for p in r.images]
            ut = " ".join(mm2.telegraph(r.user).split())
            full = set(mm2._words(r.user + " " + " ".join(cs)))
            if len(ut) > L0 or not full:
                continue
            line = set(mm2._words(mm2._trunc(ut, L0) + " " + " ".join(mm2._trunc(c, 220) for c in cs)))
            userw, capw = set(mm2._words(r.user)), set(mm2._words(" ".join(cs)))
            n["words"] += len(full)
            for w in full - line:
                n["hidden"] += 1
                if w in userw and w in mm2._TG_STOP:
                    n["function_word_dropped_by_compression"] += 1
                elif w in capw and w not in userw:
                    n["description_beyond_220_chars"] += 1
    n["descriptions"] = sum(len(r.images) for e in hist for r in e.rounds)
    n["descriptions_over_220_chars"] = sum(len(" ".join(caps.get(p, "").split())) > 220 for e in hist for r in e.rounds for p in r.images)
    return n


def index_stats(lines, base_chars, n_of):
    """Statistics of the index in which line ln has an n_of(ln)-character snippet."""
    flat = [ln for ls in lines for ln in ls]
    ns = [n_of(ln) for ln in flat]
    chars = sum(base_chars) + sum(len(ln.snip(n)) - len(ln.snip(L0)) for ln, n in zip(flat, ns))
    return ns, {
        "visibility": float(np.mean([ln.vis(n) for ln, n in zip(flat, ns)])),
        "whole_message": float(np.mean([ln.ulen <= n for ln, n in zip(flat, ns)])),
        "chars_rel_base": chars / sum(base_chars),
        "chars_per_history": chars / len(lines),
    }


def same(flat, a, b):
    return float(np.mean([ln.snip(x) == ln.snip(y) for ln, x, y in zip(flat, a, b)]))


def bench_stats(bench, offline):
    eps = load(bench)
    hist, seen = [], set()
    for e in eps:
        if e.name not in seen:
            seen.add(e.name)
            hist.append(e)
    if offline:
        os.environ.pop("GEMINI_API_KEY", None)
    caps = mm.build_captions(hist, "short")
    mm2.NO_ASSIST = mm2.SHORT_IDS = mm2.TELEGRAPH = True
    mm2.SNIPPET, mm2.VIS_RULE, mm2.VIS_SCOPE = L0, None, "user"
    lines = [[Line(r, caps) for r in e.rounds] for e in hist]
    check(hist, caps, lines)
    base_chars = [len(mm2.toc(e, caps)) for e in hist]
    flat = [ln for ls in lines for ln in ls]

    n_base, s_base = index_stats(lines, base_chars, lambda ln: L0)
    n_gate, s_gate = index_stats(lines, base_chars, lambda ln: budget(ln.v0, ln.ulen, TAU, SIGMA, LMAX))
    n_600, s_600 = index_stats(lines, base_chars, lambda ln: LMAX)
    longer = np.array([ln.snip(n) != ln.snip(L0) for ln, n in zip(flat, n_gate)])
    cut = np.array([ln.ulen > L0 for ln in flat])
    v0 = np.array([ln.v0 for ln in flat])
    vg = np.array([ln.vis(n) for ln, n in zip(flat, n_gate)])
    per_hist = lambda f: [float(np.mean([f(ln) for ln in ls])) for ls in lines]   # noqa: E731
    h_base = per_hist(lambda ln: ln.v0)
    h_gate = per_hist(lambda ln: ln.vis(budget(ln.v0, ln.ulen, TAU, SIGMA, LMAX)))

    out = {
        "name": NAMES.get(bench, bench), "histories": len(hist), "rounds": len(flat),
        "images": int(sum(len(ln.caps) for ln in flat)),
        "base": s_base, "gate": s_gate, "fixed_lmax": s_600,
        "cut_by_base_line": float(cut.mean()),                   # message longer than L0 after compression
        "lengthened": float(longer.mean()),                      # lines whose text the gate changes
        "lengthened_of_cut": float(longer[cut].mean()) if cut.any() else 0.0,
        "gate_equals_fixed_lmax": same(flat, n_gate, n_600),
        "gate_equals_base": same(flat, n_gate, n_base),
        "v0_mean": float(v0.mean()), "v0_sd": float(v0.std()),
        "v0_percentiles_5_25_50_75_95": [float(x) for x in np.percentile(v0, [5, 25, 50, 75, 95])],
        "v0_below_tau": float((v0 < TAU).mean()),
        "v0_lengthened_mean": float(v0[longer].mean()) if longer.any() else None,
        "v_gate_lengthened_mean": float(vg[longer].mean()) if longer.any() else None,
        "v0_kept_mean": float(v0[~longer].mean()) if (~longer).any() else None,
        "budget_lengthened_mean": float(np.mean([n for n, lg in zip(n_gate, longer) if lg])) if longer.any() else None,
        "history_visibility_base": {"min": min(h_base), "max": max(h_base), "mean": float(np.mean(h_base))},
        "history_visibility_gate": {"min": min(h_gate), "max": max(h_gate), "mean": float(np.mean(h_gate))},
        "hist_edges": EDGES,
        "hist_kept": np.histogram(np.clip(v0[~longer], 0, 0.9999), bins=EDGES)[0].tolist(),
        "hist_lengthened": np.histogram(np.clip(v0[longer], 0, 0.9999), bins=EDGES)[0].tolist(),
        "hist_gate": np.histogram(np.clip(vg, 0, 0.9999), bins=EDGES)[0].tolist(),   # all lines, at the length IVG sets
        "grid": [], "caps": [],
        "visibility_at_60_30": [float(np.mean([ln.vis(n) for ln in flat])) for n in (60, 30)],
        "hidden_on_fitting_lines": hidden(hist, caps),
        "fixed": [],
    }
    for n in (300, 400, 500):                                    # one length for every line, between L0 and L_max
        nf, f = index_stats(lines, base_chars, lambda ln: n)
        out["fixed"].append({"chars": n, "same_as_paper_setting": same(flat, nf, n_gate), **f})
    for tau in TAUS:
        for sigma in SIGMAS:
            ns, s = index_stats(lines, base_chars, lambda ln: budget(ln.v0, ln.ulen, tau, sigma, LMAX))
            out["grid"].append({"tau": tau, "sigma": sigma, "same_as_paper_setting": same(flat, ns, n_gate),
                                "same_as_fixed_lmax": same(flat, ns, n_600), "same_as_base": same(flat, ns, n_base), **s})
    for cap in CAPS:
        ns, s = index_stats(lines, base_chars, lambda ln: budget(ln.v0, ln.ulen, TAU, SIGMA, cap))
        _, f = index_stats(lines, base_chars, lambda ln: cap)
        out["caps"].append({"cap": cap, "same_as_paper_setting": same(flat, ns, n_gate),
                            "same_as_fixed_cap": same(flat, ns, [cap] * len(flat)), "fixed_cap_whole_message": f["whole_message"], **s})
    return out


def show(b, s):
    print(f"== {b}: {s['histories']} histories, {s['rounds']} rounds, {s['images']} images")
    print(f"   v(r) at L0: mean {s['v0_mean']:.3f} sd {s['v0_sd']:.3f} | percentiles 5/25/50/75/95 "
          + " ".join(f"{x:.2f}" for x in s["v0_percentiles_5_25_50_75_95"]) + f" | below tau {100 * s['v0_below_tau']:.1f}%")
    print(f"   message cut by the base line {100 * s['cut_by_base_line']:.1f}% of lines | lengthened by the gate "
          f"{100 * s['lengthened']:.1f}% ({100 * s['lengthened_of_cut']:.1f}% of the cut lines)")
    if s["v0_lengthened_mean"] is not None:
        print(f"   lengthened lines: v {s['v0_lengthened_mean']:.3f} -> {s['v_gate_lengthened_mean']:.3f}, mean budget "
              f"{s['budget_lengthened_mean']:.0f} | kept lines: v {s['v0_kept_mean']:.3f}")
    for k in ("base", "gate", "fixed_lmax"):
        t = s[k]
        print(f"   {k:10s} visibility {t['visibility']:.3f} | whole message {100 * t['whole_message']:5.1f}% | index "
              f"{t['chars_per_history']:9.0f} chars ({100 * (t['chars_rel_base'] - 1):+5.1f}%)")
    print(f"   gate index = fixed-L_max index on {100 * s['gate_equals_fixed_lmax']:.2f}% of lines | history visibility "
          f"{s['history_visibility_base']['min']:.2f}-{s['history_visibility_base']['max']:.2f} -> "
          f"{s['history_visibility_gate']['min']:.2f}-{s['history_visibility_gate']['max']:.2f}")
    print("   (tau, sigma): lines with the text of the paper's setting % | of the fixed-L_max index % | index chars vs base")
    for g in s["grid"]:
        print(f"     tau {g['tau']:.1f} sigma {g['sigma']:.2f}: {100 * g['same_as_paper_setting']:6.2f} | "
              f"{100 * g['same_as_fixed_lmax']:6.2f} | {100 * (g['chars_rel_base'] - 1):+5.1f}% | visibility {g['visibility']:.3f}")
    for c in s["caps"]:
        print(f"     L_max {c['cap']:4d}: same as paper setting {100 * c['same_as_paper_setting']:6.2f}% | = fixed {c['cap']} "
              f"{100 * c['same_as_fixed_cap']:6.2f}% | fixed shows whole message {100 * c['fixed_cap_whole_message']:5.1f}% | "
              f"{100 * (c['chars_rel_base'] - 1):+5.1f}%")


def tex(res):
    """paper_acl/sections_polished/tab_gate.tex: other gate settings and base lines."""
    order = [b for b in ("memeye", "memlens", "visualmem", "camroll") if b in res["bench"] and res["bench"][b]["lengthened"] > 0]
    short = {"memeye": ("ME", "cME"), "memlens": ("ML", "cML"), "visualmem": ("VM", "cVM"), "camroll": ("CR", "cCR")}
    B = [res["bench"][b] for b in order]

    def pct(x):
        return "100.0" if x == 1.0 else (f"{100 * x:.2f}" if x > 0.9995 else f"{100 * x:.1f}")   # 99.98, not a rounded 100.0

    def grow(x):
        return f"{100 * (x - 1):.1f}"

    def cell(s, tau, sigma):
        return next(g for g in s["grid"] if g["tau"] == tau and g["sigma"] == sigma)

    def row(label, same, rel, ours=False):
        return ("\\oursrow " if ours else "") + label + " & " + " & ".join(same) + " & " + " & ".join(rel) + " \\\\"

    rows = [row("\\textbf{\\ivg{}}", ["100.0"] * len(B), [grow(s["gate"]["chars_rel_base"]) for s in B], ours=True)]
    for label, tau, sigma in (("\\quad $\\tau=0.6$", 0.6, SIGMA), ("\\quad $\\tau=0.7$", 0.7, SIGMA), ("\\quad $\\tau=0.9$", 0.9, SIGMA),
                              ("\\quad $\\sigma=0.05$", TAU, 0.05), ("\\quad $\\sigma=0.2$", TAU, 0.2),
                              ("\\quad hard threshold", TAU, 0.0)):
        rows.append(row(label, [pct(cell(s, tau, sigma)["same_as_paper_setting"]) for s in B],
                        [grow(cell(s, tau, sigma)["chars_rel_base"]) for s in B]))
    fixed = [row("\\quad base lines", [pct(s["gate_equals_base"]) for s in B], ["0.0"] * len(B))]
    for n in (300, 400):
        fx = [next(f for f in s["fixed"] if f["chars"] == n) for s in B]
        fixed.append(row(f"\\quad {n} characters", [pct(f["same_as_paper_setting"]) for f in fx], [grow(f["chars_rel_base"]) for f in fx]))
    k = len(B)
    head = " & ".join(f"\\{short[b][1]} {short[b][0]}" for b in order)
    body = "\n".join([
        "\\begin{table}[t]", "\\centering", "\\tabfont", "\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{tabularx}{\\columnwidth}{l|" + "Y" * k + "|" + "Y" * k + "}", "\\toprule",
        f" & \\multicolumn{{{k}}}{{c|}}{{\\textbf{{Same line (\\%)}}}} & \\multicolumn{{{k}}}{{c}}{{\\textbf{{Index growth (\\%)}}}} \\\\",
        f"\\textbf{{Setting}} & {head} & {head} \\\\", "\\midrule", *rows, "\\midrule",
        *fixed, "\\bottomrule", "\\end{tabularx}",
        "\\caption{\\textbf{Gate settings.} Share of index lines whose text is the same as under \\ivg{} with $\\tau{=}0.8$ and "
        "$\\sigma{=}0.1$, and growth of the index in characters over base lines, when one parameter changes, when the gate is a "
        "hard threshold on $v(r)$, and when every line has one length. On CamRoll no setting changes a line.}",
        "\\label{tab:gate}", "\\end{table}", ""])
    out = ROOT / "paper_acl/sections_polished/tab_gate.tex"
    out.write_text(body, encoding="utf-8")
    print(f"-> {out}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    offline = "--offline" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "gate_stats.json"
    res = json.load(open(path)) if path.exists() else {"setting": {}, "bench": {}}
    res["setting"] = {"L0": L0, "Lmax": LMAX, "tau": TAU, "sigma": SIGMA, "index": "noassist,shortid,telegraph",
                      "visibility": "content words of the user message and the image descriptions (scope user)"}
    for b in args or ([] if "--tex" in sys.argv else ["memeye", "memlens", "visualmem", "camroll"]):
        try:
            s = bench_stats(b, offline)
        except (FileNotFoundError, RuntimeError) as ex:      # no data here, or a description is missing in --offline
            print(f"== {b}: skipped ({ex})")
            continue
        res["bench"][b] = s
        show(b, s)
        json.dump(res, open(path, "w"), indent=1)
    print(f"-> {path}")
    if "--tex" in sys.argv:
        tex(res)


if __name__ == "__main__":
    main()
