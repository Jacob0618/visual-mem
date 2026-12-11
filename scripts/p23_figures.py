"""Phase 23 figures for paper_acl/main_polished.tex. No API calls.

    python scripts/p23_figures.py [fig1|access|gate|diag|cost|all]

Inputs are summary files tracked in the repository:
    paper_acl/figure_sources/rag_motivation/rag_accuracy.csv            Fig. 1a (RAG and full context)
    paper_acl/figure_sources/rag_motivation/text_evidence_rank.csv      Fig. 1b (evidence outside RAG's budget; p23_text_ranks.py)
    paper_acl/figure_sources/rag_motivation/representation_memeye.csv   Fig. 1c (images vs descriptions)
    results/p16/paper_stats.json                                        ranks, missed evidence, paths, visibility
    results/p16/set_analysis_rows_v2.json, select_eval_compact_std.json evidence completeness by evidence count
    results/p16/main_cells.json                                         accuracy and cost of every method
    results/p28/gate_stats.json                                         line visibility and the gated index (p28_gate_stats.py)
Outputs go to paper_acl/figures_polished/ as PDF (vector, Type 42 fonts) plus a PNG preview, together with
figures_manifest.json (sizes, inputs, notes).

Conventions (scientific-visualization skill of K-Dense scientific-agent-skills, and the palette validator of the
dataviz skill): exact physical size (ACL column 3.03 in, text width 6.30 in), constrained layout, no tight bounding
box, bars from a zero baseline (Fig. 1a keeps the 60-100 axis the paper already used and marks the break),
one soft palette with a second encoding (hatching at 45 degrees, marker shape, direct labels), text in ink colours.
    blue #5289C6       RAG / similarity retrieval            orange #DC7B44       VGS
    hatched orange     what RAG does not reach or loses      grey                 memory systems
The palette (phase 27) is shared with the overview figure (sections_polished/fig_overview.tex): blue, orange, teal
#007F68 and purple #6A4FA9 pass the dataviz validator with --pairs all (worst pair: CVD 9.3, normal vision 15.2), and
the two light tints pass it as ordinal pairs. Labels inside bars are ink, not white (white on #5289C6 is 3.7:1).
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_acl/figures_polished"
SRC = ROOT / "paper_acl/figure_sources/rag_motivation"
P16 = ROOT / "results/p16"

COL_W, TEXT_W = 3.03, 6.30                      # inches
INK, INK2, GRID = "#191919", "#555555", "#e3e3e3"
BLUE, BLUE_L = "#5289C6", "#8BBAE1"             # ordinal pair, validated (--ordinal)
VERM, VERM_L = "#DC7B44", "#E7A77C"             # ordinal pair, validated (--ordinal)
GREEN, PURPLE = "#007F68", "#6A4FA9"
GREY, GREY_L = "#8c8c8c", "#c9c9c9"
BAND = "#F3F5F8"                                # background band behind a group of bars
HATCH = "/////"
MISS = dict(facecolor="#FDF3EC", edgecolor=VERM, hatch=HATCH, linewidth=0.5)   # what RAG does not reach / a summary loses
STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.0, "axes.titlesize": 7.2, "axes.labelsize": 6.8,
    "xtick.labelsize": 6.4, "ytick.labelsize": 6.4, "legend.fontsize": 6.0, "axes.linewidth": 0.6,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "axes.titlepad": 3.5,
    "hatch.linewidth": 0.55, "lines.linewidth": 1.2, "lines.markersize": 3.6, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.transparent": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}
BENCH = ["memeye", "memlens", "visualmem", "camroll"]
SHORT = {"memeye": "ME", "memlens": "ML", "visualmem": "VM", "camroll": "CR"}
NAME = {"memeye": "MemEye", "memlens": "MemLens", "visualmem": "VisualMem", "camroll": "CamRoll"}
MANIFEST = {}


def stats():
    return json.load(open(P16 / "paper_stats.json"))


def lost(ax, x, bottom, height, width, horizontal=False):
    """Hatched segment: the part that RAG or a summary does not deliver."""
    kw = dict(zorder=2, **MISS)
    if horizontal:
        return ax.barh(x, height, width, left=bottom, **kw)
    return ax.bar(x, height, width, bottom=bottom, **kw)


def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.tick_params(axis="x", length=0)


def save(fig, name, width, height, inputs, note):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")                         # exact page size: no bbox_inches="tight"
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    MANIFEST[name] = {"width_in": width, "height_in": height, "inputs": inputs, "note": note}
    print("wrote", name, f"{width:.2f} x {height:.2f} in")


# ------------------------------------------------------------------------------------------- Figure 1
def fig1():
    rows = list(csv.DictReader((SRC / "rag_accuracy.csv").open()))
    rag = np.array([100 * float(r["rag_accuracy"]) for r in rows])
    full = np.array([100 * float(r["full_context_accuracy"]) for r in rows])
    names = ["LoCoMo", "LongMemEval-S", "MemEye", "MemLens", "VisualMem"]
    rep = list(csv.DictReader((SRC / "representation_memeye.csv").open()))
    pooled = {}
    for cond in ("original_images_low_res", "detailed_descriptions", "short_descriptions"):
        rr = [r for r in rep if r["condition"] == cond]
        pooled[cond] = 100 * sum(float(r["accuracy"]) * int(r["n"]) for r in rr) / sum(int(r["n"]) for r in rr)

    W, H = COL_W, 3.12
    fig = plt.figure(figsize=(W, H), layout="constrained")
    axd = fig.subplot_mosaic([["a", "a"], ["b", "c"]], height_ratios=[1.0, 0.95], width_ratios=[1.0, 1.12])
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.045, wspace=0.04, hspace=0.06)

    # (a) RAG accuracy and the gap to full-context reading
    ax = axd["a"]
    x = np.array([0.0, 1.25, 2.75, 3.75, 4.75])
    w = 0.62
    ax.axvspan(-0.55, 1.80, color=BAND, lw=0, zorder=0)
    ax.axvspan(2.20, 5.30, color=BAND, lw=0, zorder=0)
    for xi, r, f in zip(x, rag, full):
        ax.bar(xi, r, w, color=BLUE, zorder=2)
        lost(ax, xi, r, f - r, w)
        ax.text(xi, r - 1.0, f"{r:.1f}", ha="center", va="top", color=INK, fontsize=6.4, fontweight="bold", zorder=4)
        ax.text(xi, f + 0.6, f"+{f - r:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", zorder=4)
    ax.set_xlim(-0.55, 5.30)
    ax.set_ylim(60, 107)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x, names, fontsize=6.3)
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.text(0.625, 105.6, "Text memory", ha="center", va="center", fontsize=6.8, fontweight="bold")
    ax.text(3.75, 105.6, "Multimodal memory", ha="center", va="center", fontsize=6.8, fontweight="bold")
    # axis break: the accuracy axis starts at 60
    for dy in (0.045, 0.085):
        ax.plot([-0.022, 0.022], [dy - 0.018, dy + 0.018], transform=ax.transAxes, color=INK, linewidth=0.6, clip_on=False, zorder=5)
    ax.set_title("(a) RAG and full-context reading")
    ax.legend(handles=[Patch(facecolor=BLUE, label="RAG"),
                       Patch(label="gap to full context (points)", **MISS)],
              loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, handlelength=1.5, handleheight=0.8,
              columnspacing=1.4, handletextpad=0.45, borderaxespad=0.0)

    # (b) evidence rounds outside the rounds that RAG reads in (a): same five benchmarks, same budgets
    ax = axd["b"]
    tr = {r["benchmark"]: r for r in csv.DictReader((SRC / "text_evidence_rank.csv").open())}
    miss = [float(tr["LoCoMo"]["beyond50_pct"]), float(tr["LongMemEval-S"]["beyond30_pct"]), float(tr["MemEye"]["beyond30_pct"]),
            float(tr["MemLens-32k"]["beyond30_pct"]), float(tr["VisualMem"]["beyond30_pct"])]
    yb = np.array([4.25, 3.25, 2.0, 1.0, 0.0])
    ax.axhspan(2.72, 4.80, color=BAND, lw=0, zorder=0)
    ax.axhspan(-0.55, 2.53, color=BAND, lw=0, zorder=0)
    for y, v in zip(yb, miss):
        lost(ax, y, 0, v, 0.60, horizontal=True)
        ax.text(v + 1.6, y, f"{v:.1f}", ha="left", va="center", fontsize=6.4, fontweight="bold", zorder=4)
    ax.set_yticks(yb, names, fontsize=6.0)
    ax.set_xlim(0, 74)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("Evidence rounds (%)", labelpad=1.5)
    ax.set_ylim(-0.55, 4.80)
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.text(72.5, 3.75, "text", ha="right", va="center", fontsize=6.0, fontstyle="italic", color=INK2)
    ax.text(72.5, 1.50, "multimodal", ha="right", va="center", fontsize=6.0, fontstyle="italic", color=INK2)
    ax.set_title("(b) Evidence that RAG misses")

    # (c) reading the annotated evidence as images or as descriptions (MemEye)
    ax = axd["c"]
    labels = ["original\nimages", "detailed\ndescriptions", "short\ndescriptions"]
    vals = [pooled["original_images_low_res"], pooled["detailed_descriptions"], pooled["short_descriptions"]]
    yy = np.array([2, 1, 0])
    ref = vals[0]
    for y, v in zip(yy, vals):
        ax.barh(y, v, 0.60, color=BLUE, zorder=2)
        if ref - v > 0.05:
            lost(ax, y, v, ref - v, 0.60, horizontal=True)
        ax.text(v - 1.5, y, f"{v:.1f}", ha="right", va="center", color=INK, fontsize=6.4, fontweight="bold", zorder=4)
    ax.text((vals[2] + ref) / 2, 0, f"−{ref - vals[2]:.1f}", ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=4,
            bbox=dict(boxstyle="round,pad=0.12", facecolor=MISS["facecolor"], edgecolor="none"))
    ax.set_yticks(yy, labels, fontsize=6.0)
    ax.set_xlim(0, 82)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Accuracy on MemEye (%)", labelpad=1.5)
    ax.set_ylim(-0.55, 2.55)
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_title("(c) Images or descriptions")
    save(fig, "rag_motivation", W, H,
         ["paper_acl/figure_sources/rag_motivation/rag_accuracy.csv",
          "paper_acl/figure_sources/rag_motivation/text_evidence_rank.csv (scripts/p23_text_ranks.py; multimodal rows from results/p16/ranks_*.json)",
          "paper_acl/figure_sources/rag_motivation/representation_memeye.csv"],
         "(a) accuracy axis starts at 60 (break marked); (b) share of evidence rounds ranked beyond the budget of (a): 50 rounds "
         "(100 turns) on LoCoMo, 30 rounds elsewhere; (c) pools the two MemEye halves by question count: "
         + ", ".join(f"{k}={v:.2f}" for k, v in pooled.items()))


# ------------------------------------------------------------------------------------------- Figure: access
def fig_access():
    S = stats()
    W, H = COL_W, 1.74
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, H), layout="constrained", gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.05)
    x = np.arange(len(BENCH))
    op = np.array([[100 * v for v in S[b_]["story"]["vgs_opens"]] for b_ in BENCH])      # top 10, 11-40, beyond 40
    a.bar(x - 0.27, op[:, 0], 0.25, color=BLUE, zorder=2)
    a.bar(x, op[:, 1], 0.25, color=BLUE_L, zorder=2)
    a.bar(x + 0.27, op[:, 2], 0.25, zorder=2, **MISS)
    for xi, v in zip(x, op[:, 2]):
        a.text(xi + 0.27, v + 2.0, f"{v:.0f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    a.set_xticks(x, [SHORT[b_] for b_ in BENCH]); ygrid(a)
    a.set_ylim(0, 108); a.set_yticks([0, 25, 50, 75, 100]); a.set_ylabel("Opened by VGS (%)")
    a.set_title("(a) Evidence by similarity rank")
    a.legend(handles=[Patch(facecolor=BLUE, label="top 10"), Patch(facecolor=BLUE_L, label="11–40"),
                      Patch(label="beyond 40", **MISS)],
             loc="upper center", bbox_to_anchor=(0.42, -0.16), ncol=3, fontsize=5.8, handlelength=0.95, handleheight=0.75,
             columnspacing=0.55, handletextpad=0.3, borderaxespad=0.0)
    miss = np.array([100 * (S[b_]["story"]["vgs_on_rag_incomplete"] - S[b_]["story"]["rag_incomplete"]) for b_ in BENCH])
    comp = np.array([100 * (S[b_]["story"]["vgs_on_rag_complete"] - S[b_]["story"]["rag_complete"]) for b_ in BENCH])
    b.bar(x - 0.19, miss, 0.36, color=VERM, zorder=2)
    b.bar(x + 0.19, comp, 0.36, color=VERM_L, zorder=2)
    for xi, v in zip(x, miss):
        b.text(xi - 0.19, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    b.axhline(0, color=INK, linewidth=0.6)
    b.set_xticks(x, [SHORT[b_] for b_ in BENCH]); ygrid(b)
    b.set_ylim(0, 26); b.set_yticks([0, 5, 10, 15, 20, 25]); b.set_ylabel("VGS − RAG@40 (points)")
    b.set_title("(b) Gain by question group")
    b.legend(handles=[Patch(facecolor=VERM, label="RAG@40 misses evidence"), Patch(facecolor=VERM_L, label="RAG@40 has all of it")],
             loc="upper center", bbox_to_anchor=(0.40, -0.16), ncol=1, fontsize=5.8, handlelength=0.95, handleheight=0.75,
             labelspacing=0.25, handletextpad=0.35, borderaxespad=0.0)
    save(fig, "vgs_access", W, H, ["results/p16/paper_stats.json (story.vgs_opens, story.*complete)"],
         "lightweight answer LLM; (a) share of evidence rounds in each similarity-rank bucket that VGS opens")


# ------------------------------------------------------------------------------------------- Figure: gate
def fig_gate():
    """What IVG does to the index (results/p28/gate_stats.json, written by scripts/p28_gate_stats.py; no accuracy).
    (a) lines by their visibility at the base length, the lengthened ones in orange; (b) history visibility with base
    lines and with IVG, labelled with the growth of the index. A benchmark without per-line statistics on this
    machine (CamRoll) enters (b) through results/p16/hvis_camroll.json: its lines hold a capture time, so the gate
    changes none of them (H200 = H600 in that file)."""
    G = json.load(open(ROOT / "results/p28/gate_stats.json"))
    tau = G["setting"]["tau"]
    G = G["bench"]
    rows = [b_ for b_ in BENCH if b_ in G]
    W, H = COL_W, 1.84
    fig = plt.figure(figsize=(W, H), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.012, wspace=0.07, hspace=0.0)
    gs = fig.add_gridspec(len(rows), 2, width_ratios=[1.3, 1.0])
    axes = []
    for i, b_ in enumerate(rows):
        ax = fig.add_subplot(gs[i, 0], sharex=axes[0] if axes else None)
        axes.append(ax)
        g = G[b_]
        edges = np.array(g["hist_edges"]); mid = (edges[:-1] + edges[1:]) / 2
        kept = 100 * np.array(g["hist_kept"]) / g["rounds"]; lng = 100 * np.array(g["hist_lengthened"]) / g["rounds"]
        ax.bar(mid, kept, 0.042, color=GREY_L, zorder=2)
        ax.bar(mid, lng, 0.042, bottom=kept, color=VERM, zorder=2)
        ax.axvline(tau, color=INK2, linewidth=0.7, linestyle=(0, (1.2, 1.6)), zorder=3)
        top = float((kept + lng).max())
        tick = max(t for t in (5, 10, 15, 20, 25, 50, 75) if t <= top)
        ax.set_ylim(0, 1.22 * top); ax.set_yticks([0, tick])
        ax.yaxis.grid(True, color=GRID, linewidth=0.5)
        ax.text(0.03, 0.80, f"{SHORT[b_]}: {100 * g['lengthened']:.0f}% lengthened", transform=ax.transAxes, ha="left", va="center", fontsize=6.0)
        ax.tick_params(axis="x", labelbottom=(i == len(rows) - 1))
    axes[0].text(tau + 0.012, 0.80, r"$\tau$", transform=axes[0].get_xaxis_transform(), ha="left", va="center", fontsize=6.6)
    axes[0].set_xlim(0.2, 1.0); axes[0].set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_title("(a) Lines by visibility")
    k = len(rows) // 2
    axes[k].set_ylabel("Lines (%)", y=0.5 if len(rows) % 2 else 1.0)
    axes[-1].set_xlabel("Line visibility $v(r)$ at $L_0$", labelpad=1.5)
    # both legends sit in the bottom margin of the figure, so that they share one baseline
    fig.legend(handles=[Patch(facecolor=GREY_L, label="kept at $L_0$"), Patch(facecolor=VERM, label="lengthened by IVG")],
               loc="outside lower left", ncol=2, fontsize=5.8, handlelength=0.95, handleheight=0.75, columnspacing=0.8,
               handletextpad=0.35, borderaxespad=0.15)

    b = fig.add_subplot(gs[:, 1])
    pts = [(SHORT[b_], G[b_]["history_visibility_base"]["mean"], G[b_]["history_visibility_gate"]["mean"],
            100 * (G[b_]["gate"]["chars_rel_base"] - 1)) for b_ in rows]
    src = [f"results/p28/gate_stats.json ({', '.join(rows)})"]
    for b_ in BENCH:
        f = P16 / f"hvis_{b_}.json"
        if b_ not in G and f.exists():
            hist = {v["hist"]: v for v in json.load(open(f)).values()}
            h2 = float(np.mean([v["H200"] for v in hist.values()])); h6 = float(np.mean([v["H600"] for v in hist.values()]))
            assert abs(h2 - h6) < 1e-9, "the fallback only applies when longer lines change nothing"
            pts.append((SHORT[b_], h2, h2, 0.0))
            src.append(f"results/p16/hvis_{b_}.json (H200 = H600: no line changes)")
    x = np.arange(len(pts))
    for xi, (_, h0, h1, gr) in zip(x, pts):
        b.plot([xi, xi], [h0, h1], color=VERM, linewidth=1.3, zorder=2, solid_capstyle="butt")
        b.plot([xi], [h0], marker="o", markersize=4.2, markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=0.8, linestyle="", zorder=3)
        b.plot([xi], [h1], marker="o", markersize=4.2, markerfacecolor=VERM, markeredgecolor="white", markeredgewidth=0.5, linestyle="", zorder=4)
        b.text(xi, max(h0, h1) + 0.022, f"+{gr:.0f}%" if gr >= 0.5 else "0%", ha="center", va="bottom", fontsize=6.0)
    b.set_xticks(x, [p_[0] for p_ in pts]); b.set_xlim(-0.55, len(pts) - 0.45)
    b.set_ylim(0.68, 1.07); b.set_yticks([0.7, 0.8, 0.9, 1.0]); b.set_ylabel("History visibility $H(h)$")
    b.yaxis.grid(True, color=GRID, linewidth=0.5); b.tick_params(axis="x", length=0)
    b.set_title("(b) Effect on the index")
    fig.legend(handles=[Line2D([], [], marker="o", markersize=4.2, markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=0.8,
                               linestyle="", label="base lines"),
                        Line2D([], [], marker="o", markersize=4.2, markerfacecolor=VERM, markeredgecolor="white", markeredgewidth=0.5,
                               linestyle="", label="with IVG")],
               loc="outside lower right", ncol=2, fontsize=5.8, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.15)
    save(fig, "vgs_gate", W, H, src,
         "index statistics only, no accuracy; (a) each row is scaled to its own largest bin, bins of 0.05, lines with v(r) below 0.2 "
         "(0.2% of MemLens) are outside the axis; (b) mean over histories of the mean line visibility, labels = growth of the index in characters")


# ------------------------------------------------------------------------------------------- Figure: diagnosis details
def fig_diag():
    S = stats()
    W, H = TEXT_W, 1.72
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(W, H), layout="constrained", gridspec_kw={"width_ratios": [1.0, 1.05, 0.9]})
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.03, wspace=0.06)
    x = np.arange(len(BENCH))
    comp = np.array([100 * S[b_]["story"]["rag_complete"] for b_ in BENCH])
    miss = np.array([100 * S[b_]["story"]["rag_incomplete"] for b_ in BENCH])
    a.bar(x - 0.19, comp, 0.36, color=BLUE, zorder=2)
    a.bar(x + 0.19, miss, 0.36, color=BLUE_L, zorder=2)
    for xi, v, m in zip(x, comp, miss):
        a.text(xi - 0.19, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.0)
        a.text(xi + 0.19, m + 1.2, f"{m:.0f}", ha="center", va="bottom", fontsize=6.0)
    a.set_xticks(x, [SHORT[b_] for b_ in BENCH]); ygrid(a)
    a.set_ylim(0, 92); a.set_yticks([0, 20, 40, 60, 80]); a.set_ylabel("RAG@40 accuracy (%)")
    a.set_title("(a) Accuracy when evidence is missed")
    a.legend(handles=[Patch(facecolor=BLUE, label="all evidence retrieved"), Patch(facecolor=BLUE_L, label="evidence missed")],
             loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=2, handlelength=0.95, handleheight=0.75, columnspacing=0.9,
             handletextpad=0.35, borderaxespad=0.0)
    rows = json.load(open(P16 / "set_analysis_rows_v2.json"))
    qss = {r["qid"]: r for r in json.load(open(P16 / "select_eval_compact_std.json"))["per_q"]}
    bins = [(1, 1, "1"), (2, 3, "2–3"), (4, 5, "4–5"), (6, 99, "≥6")]
    nb = [sum(lo <= r["g"] <= hi for r in rows) for lo, hi, _ in bins]
    mean = lambda f: [100 * float(np.mean([f(r) for r in rows if lo <= r["g"] <= hi])) for lo, hi, _ in bins]  # noqa: E731
    xk = np.arange(len(bins))
    for lab, f, col, m, ls in (("cosine top-10", lambda r: r["cos10"], BLUE_L, "o", (0, (3, 1.5))),
                               ("cosine top-40", lambda r: r["cos40"], BLUE, "s", (0, (3, 1.5))),
                               ("retrieval LLM (about 7 rounds)", lambda r: qss[r["qid"]]["full"], VERM, "D", "-")):
        b.plot(xk, mean(f), marker=m, color=col, linestyle=ls, markeredgecolor="white", markeredgewidth=0.5, label=lab, zorder=3)
    b.set_xticks(xk, [f"{l}\n$n$={n}" for (_, _, l), n in zip(bins, nb)], fontsize=6.0)
    b.set_xlabel("Evidence rounds per question (MemEye)", labelpad=1.5)
    b.set_ylim(-4, 104); b.set_yticks([0, 25, 50, 75, 100]); b.set_ylabel("Questions with all evidence (%)")
    b.yaxis.grid(True, color=GRID, linewidth=0.5)
    b.set_title("(b) Evidence returned in full")
    b.legend(loc="lower left", fontsize=5.8, handlelength=1.9, labelspacing=0.25, borderaxespad=0.3)
    vd = [("ME", 81.0, 21.6), ("VM", 60.9, 29.7), ("MG", 90.9, 89.2)]
    xv = np.arange(len(vd))
    c.bar(xv - 0.19, [v[1] for v in vd], 0.36, color=BLUE, zorder=2)
    c.bar(xv + 0.19, [v[2] for v in vd], 0.36, color=GREY_L, zorder=2)
    for xi, (_, w_, wo) in zip(xv, vd):
        c.text(xi - 0.19, w_ + 1.2, f"{w_:.0f}", ha="center", va="bottom", fontsize=6.0)
        c.text(xi + 0.19, wo + 1.2, f"{wo:.0f}", ha="center", va="bottom", fontsize=6.0)
    c.set_xticks(xv, [v[0] for v in vd]); ygrid(c)
    c.set_ylim(0, 104); c.set_yticks([0, 25, 50, 75, 100]); c.set_ylabel("Accuracy (%)")
    c.set_title("(c) Visual information")
    c.legend(handles=[Patch(facecolor=BLUE, label="with"), Patch(facecolor=GREY_L, label="without")],
             loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=2, handlelength=0.95, handleheight=0.75, columnspacing=0.9,
             handletextpad=0.35, borderaxespad=0.0)
    save(fig, "diag", W, H,
         ["results/p16/paper_stats.json (story.rag_complete, story.rag_incomplete)", "results/p16/set_analysis_rows_v2.json",
          "results/p16/select_eval_compact_std.json", "panel (c): values of the paper's appendix (MemEye full context, strong answer LLM; "
          "VisualMem annotated evidence, lightweight answer LLM; Mem-Gallery fixed half, full context, strong answer LLM)"],
         "(a) lightweight answer LLM; (b) MemEye, 371 questions; (c) conditions differ by benchmark, see the appendix")


# ------------------------------------------------------------------------------------------- Figure: cost
def fig_cost():
    T = json.load(open(P16 / "main_cells.json"))
    W, H = TEXT_W, 3.05
    fig, axes = plt.subplots(2, 4, figsize=(W, H), layout="constrained", sharex=True)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.035, wspace=0.04, hspace=0.05)
    key = [("rag", "RAG@40", "o", BLUE, 22), ("rerank", "+ LLM rerank", "D", BLUE_L, 18), ("fc", "Full context", "s", INK, 18),
           ("vgs", "VGS (ours)", "*", VERM, 62)]
    other = [("simplemem", "SimpleMem", "^"), ("omni", "Omni-SimpleMem", "v"), ("telemem", "TeleMem", "<"), ("vmem", "V-Mem", ">"), ("mma", "MMA", "P")]
    for i, (reader, rl) in enumerate((("lite", "Lightweight answer LLM"), ("strong", "Strong answer LLM"))):
        for j, bench in enumerate(BENCH):
            ax = axes[i, j]
            for k, _, m in other:
                v = T.get(f"{bench}|{reader}|{k}")
                if v:
                    ax.scatter(v["usd"], 100 * v["acc"], marker=m, s=15, color=GREY_L, edgecolor=GREY, linewidth=0.5, zorder=2)
            for k, _, m, col, s in key:
                v = T.get(f"{bench}|{reader}|{k}")
                if v:
                    ax.scatter(v["usd"], 100 * v["acc"], marker=m, s=s, color=col, edgecolor="white", linewidth=0.5, zorder=4 if k == "vgs" else 3)
            ax.set_xscale("log"); ax.set_xlim(0.25, 260); ax.set_xticks([1, 10, 100], ["1", "10", "100"]); ax.minorticks_off()
            ax.grid(True, color=GRID, linewidth=0.5)
            lo, hi = ax.get_ylim(); pad = 0.06 * (hi - lo); ax.set_ylim(lo - pad, hi + pad)
            if i == 0:
                ax.set_title(NAME[bench])
            if j == 0:
                ax.set_ylabel(f"{rl}\nAccuracy (%)")
    hs = [Line2D([], [], marker=m, color=col, linestyle="", markersize=7.0 if k == "vgs" else 4.4, markeredgecolor="white",
                 markeredgewidth=0.5, label=l) for k, l, m, col, _ in key]
    hs += [Line2D([], [], marker=m, color=GREY_L, linestyle="", markersize=4.0, markeredgecolor=GREY, markeredgewidth=0.5, label=l) for _, l, m in other]
    # legend above the panels, axis title below them: the two must not share the bottom margin
    fig.legend(handles=hs, loc="outside upper center", ncol=9, fontsize=6.0, handletextpad=0.15, columnspacing=0.9, borderaxespad=0.2)
    fig.supxlabel("Cost in USD per 1,000 questions (log scale)", fontsize=6.8)
    save(fig, "cost_panels", W, H, ["results/p16/main_cells.json (acc, usd)"],
         "cost axis is logarithmic; accuracy axes differ between panels; cost includes memory construction and caches")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    todo = {"fig1": fig1, "access": fig_access, "gate": fig_gate, "diag": fig_diag, "cost": fig_cost}
    with plt.rc_context(STYLE):
        for k, f in todo.items():
            if what in (k, "all"):
                f()
    mf = OUT / "figures_manifest.json"
    old = json.load(open(mf)) if mf.exists() else {}
    old.update(MANIFEST)
    json.dump(old, open(mf, "w"), indent=1, sort_keys=True)
    print("manifest:", mf)
