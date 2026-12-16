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
    blue #5289C6       RAG / similarity retrieval            orange #DC7B44       ContactSheet (ours)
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
BLUE_D, VERM_D = "#2F5F99", "#B5521F"           # darker steps for text on white (labels next to the marks)
GREEN, PURPLE ="#007F68", "#6A4FA9"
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
    """Figure 1, three claims in three panels (design notes: section 7 of paper_acl/figure_sources/overview/OVERVIEW_FIGURE_GUIDE.md).
    One meaning per colour: blue = accuracy of RAG or of the answer LLM, hollow ink = full context (the reference),
    orange = what is lost. No hatching, no background bands; gaps are written as numbers next to their marks."""
    rows = list(csv.DictReader((SRC / "rag_accuracy.csv").open()))
    rag = np.array([100 * float(r["rag_accuracy"]) for r in rows])
    full = np.array([100 * float(r["full_context_accuracy"]) for r in rows])
    names = ["LoCoMo", "LongMemEval-S", "MemEye", "MemLens", "VisualMem"]
    multi = [False, False, True, True, True]
    rep = list(csv.DictReader((SRC / "representation_memeye.csv").open()))
    pooled = {}
    for cond in ("original_images_low_res", "detailed_descriptions", "short_descriptions"):
        rr = [r for r in rep if r["condition"] == cond]
        pooled[cond] = 100 * sum(float(r["accuracy"]) * int(r["n"]) for r in rr) / sum(int(r["n"]) for r in rr)

    W, H = COL_W, 2.95
    fig = plt.figure(figsize=(W, H), layout="constrained")
    axd = fig.subplot_mosaic([["a", "a"], ["b", "c"]], height_ratios=[1.0, 0.88], width_ratios=[1.0, 1.0])
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.05, wspace=0.05, hspace=0.07)
    bold = dict(fontweight="bold")

    # (a) RAG against full-context reading: one pair of marks per benchmark, the gap as a bar between them
    ax = axd["a"]
    x = np.array([0.0, 1.22, 2.62, 3.62, 4.62])
    for xi, r, f, m in zip(x, rag, full, multi):
        ax.plot([xi, xi], [r, f], color=VERM_L if m else GREY_L, linewidth=5.2, solid_capstyle="butt", zorder=2)
        ax.plot([xi - 0.21, xi + 0.21], [f, f], color=INK, linewidth=1.1, zorder=4)                      # full context
        ax.plot([xi], [r], marker="o", markersize=5.6, markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=0.6,
                linestyle="", zorder=5)                                                                   # RAG
        ax.text(xi, r - 2.3, f"{r:.1f}", ha="center", va="top", fontsize=6.3, color=BLUE_D)
        ax.text(xi, f + 1.1, f"{f:.1f}", ha="center", va="bottom", fontsize=6.3, color=INK)
        ax.text(xi + 0.30, (r + f) / 2 if m else r, f"−{f - r:.1f}", ha="left", va="center", fontsize=6.9 if m else 6.2,
                color=VERM_D if m else GREY, fontweight="bold" if m else "normal")
    ax.axvline(1.95, color=GRID, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
    ax.set_xlim(-0.55, 5.32); ax.set_ylim(57, 106)
    ax.set_yticks([60, 70, 80, 90, 100]); ax.set_ylabel("Accuracy (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_xticks(x, names, fontsize=6.1); ax.tick_params(axis="x", length=0, pad=2.0)
    ax.text(0.61, 104.2, "Text memory", ha="center", va="center", fontsize=6.6, color=INK2, fontstyle="italic")
    ax.text(3.62, 104.2, "Multimodal memory", ha="center", va="center", fontsize=6.6, color=INK2, fontstyle="italic")
    ax.set_title("(a) RAG trails full context on multimodal memory", **bold)
    ax.legend(handles=[Line2D([], [], color=INK, linewidth=1.1, label="full context"),
                       Line2D([], [], marker="o", markersize=5.0, markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=0.6,
                              linestyle="", label="RAG"),
                       Patch(facecolor=VERM_L, label="gap (points)")],
              loc="lower left", bbox_to_anchor=(0.0, 0.0), ncol=1, fontsize=5.9, handlelength=1.2, handleheight=0.7,
              labelspacing=0.25, handletextpad=0.5, borderaxespad=0.35)

    # (b) evidence rounds outside the rounds that RAG reads in (a): same five benchmarks, same budgets
    ax = axd["b"]
    tr = {r["benchmark"]: r for r in csv.DictReader((SRC / "text_evidence_rank.csv").open())}
    miss = [float(tr["LoCoMo"]["beyond50_pct"]), float(tr["LongMemEval-S"]["beyond30_pct"]), float(tr["MemEye"]["beyond30_pct"]),
            float(tr["MemLens-32k"]["beyond30_pct"]), float(tr["VisualMem"]["beyond30_pct"])]
    yb = np.array([4.3, 3.3, 2.0, 1.0, 0.0])
    for y, v, m in zip(yb, miss, multi):
        ax.barh(y, v, 0.62, color=VERM if m else GREY_L, zorder=2)
        ax.text(v + 1.8, y, f"{v:.0f}%", ha="left", va="center", fontsize=6.4, color=VERM_D if m else GREY,
                fontweight="bold" if m else "normal", zorder=4)
    ax.set_yticks(yb, ["LoCoMo", "LongMemEval-S", "MemEye", "MemLens", "VisualMem"], fontsize=6.0)
    ax.set_xlim(0, 76); ax.set_xticks([0, 25, 50, 75]); ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_xlabel("Evidence rounds not retrieved (%)", labelpad=1.5)
    ax.set_ylim(-0.6, 4.9); ax.tick_params(axis="y", length=0, pad=2.5)
    ax.axhline(2.65, color=GRID, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
    ax.set_title("(b) RAG misses evidence", **bold)

    # (c) reading the annotated evidence as images or as descriptions (MemEye); dashed line = original images
    ax = axd["c"]
    labels = ["original\nimages", "detailed\ndescriptions", "short\ndescriptions"]
    vals = [pooled["original_images_low_res"], pooled["detailed_descriptions"], pooled["short_descriptions"]]
    yy = np.array([2, 1, 0]); ref = vals[0]
    for y, v, col in zip(yy, vals, (BLUE, BLUE_L, BLUE_L)):
        ax.barh(y, v, 0.62, color=col, zorder=2)
        ax.text(v - 1.8, y, f"{v:.1f}", ha="right", va="center", color="white" if col == BLUE else INK, fontsize=6.4, zorder=4)
    ax.plot([ref, ref], [-0.6, 2.31], color=INK, linewidth=0.7, linestyle=(0, (1.5, 1.5)), zorder=3)
    ax.annotate("", xy=(vals[2] + 0.8, -0.13), xytext=(ref - 0.6, -0.13),
                arrowprops=dict(arrowstyle="-|>", color=VERM, linewidth=1.1, mutation_scale=6, shrinkA=0, shrinkB=0), zorder=4)
    ax.text((vals[2] + ref) / 2 + 1.0, -0.04, f"−{ref - vals[2]:.1f}", ha="center", va="bottom", fontsize=6.9, color=VERM_D, fontweight="bold")
    ax.set_yticks(yy, labels, fontsize=6.0)
    ax.set_xlim(0, 84); ax.set_xticks([0, 25, 50, 75]); ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_xlabel("Accuracy on MemEye (%)", labelpad=1.5)
    ax.set_ylim(-0.6, 2.6); ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_title("(c) Summaries lose detail", **bold)
    save(fig, "rag_motivation", W, H,
         ["paper_acl/figure_sources/rag_motivation/rag_accuracy.csv",
          "paper_acl/figure_sources/rag_motivation/text_evidence_rank.csv (scripts/p23_text_ranks.py; multimodal rows from results/p16/ranks_*.json)",
          "paper_acl/figure_sources/rag_motivation/representation_memeye.csv"],
         "(a) marks, not bars: the accuracy axis runs from 57 to 106; the short horizontal line is full-context reading, the dot is RAG; "
         "(b) share of evidence rounds ranked beyond the budget of (a): 50 rounds (100 turns) on LoCoMo, 30 rounds elsewhere; "
         "(c) pools the two MemEye halves by question count: " + ", ".join(f"{k}={v:.2f}" for k, v in pooled.items()))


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
    a.set_ylim(0, 108); a.set_yticks([0, 25, 50, 75, 100]); a.set_ylabel("Rounds opened (%)")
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
    for xi, v in zip(x, comp):                                                    # both groups are read in Section 5.2
        b.text(xi + 0.19, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0)
    b.axhline(0, color=INK, linewidth=0.6)
    b.set_xticks(x, [SHORT[b_] for b_ in BENCH]); ygrid(b)
    b.set_ylim(0, 26); b.set_yticks([0, 5, 10, 15, 20, 25]); b.set_ylabel("Points over RAG@40")
    b.set_title("(b) Gain by question group")
    b.legend(handles=[Patch(facecolor=VERM, label="RAG@40 misses evidence"), Patch(facecolor=VERM_L, label="RAG@40 has all of it")],
             loc="upper center", bbox_to_anchor=(0.40, -0.16), ncol=1, fontsize=5.8, handlelength=0.95, handleheight=0.75,
             labelspacing=0.25, handletextpad=0.35, borderaxespad=0.0)
    save(fig, "vgs_access", W, H, ["results/p16/paper_stats.json (story.vgs_opens, story.*complete)"],
         "lightweight answer LLM; (a) share of evidence rounds in each similarity-rank bucket that ContactSheet opens")


# ------------------------------------------------------------------------------------------- Figure: gate
def fig_gate():
    """What IVG does to the index (results/p28/gate_stats.json, written by scripts/p28_gate_stats.py; no accuracy).
    (a) the MemLens lines by visibility, with base lines (top) and at the lengths IVG sets (bottom); (b) the visibility
    of the lines IVG lengthens, before and after, labelled with their share of all lines. CamRoll has no such line
    (its lines hold a capture time), so it is absent from (b)."""
    G = json.load(open(ROOT / "results/p28/gate_stats.json"))
    tau = G["setting"]["tau"]
    G = G["bench"]
    W, H = COL_W, 1.84
    fig = plt.figure(figsize=(W, H), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.012, wspace=0.07, hspace=0.0)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1.0])
    g = G["memlens"]
    edges = np.array(g["hist_edges"]); mid = (edges[:-1] + edges[1:]) / 2
    base = 100 * (np.array(g["hist_kept"]) + np.array(g["hist_lengthened"])) / g["rounds"]
    gate = 100 * np.array(g["hist_gate"]) / g["rounds"]
    top = 1.12 * float(max(base.max(), gate.max()))
    axes = []
    for i, (vals, col, lab, whole) in enumerate(((base, GREY_L, "base lines", g["base"]["whole_message"]),
                                                 (gate, VERM, "with IVG", g["gate"]["whole_message"]))):
        ax = fig.add_subplot(gs[i, 0], sharex=axes[0] if axes else None)
        axes.append(ax)
        ax.bar(mid, vals, 0.042, color=col, zorder=2)
        ax.axvline(tau, color=INK2, linewidth=0.7, linestyle=(0, (1.2, 1.6)), zorder=3)
        ax.set_ylim(0, top); ax.set_yticks([0, 25, 50])
        ax.yaxis.grid(True, color=GRID, linewidth=0.5)
        ax.text(0.03, 0.84, lab, transform=ax.transAxes, ha="left", va="center", fontsize=6.4, fontweight="bold")
        ax.text(0.03, 0.62, f"whole message on\n{100 * whole:.0f}% of the lines", transform=ax.transAxes, ha="left", va="center",
                fontsize=5.8, linespacing=1.05)
        ax.tick_params(axis="x", labelbottom=(i == 1))
    axes[0].text(tau - 0.012, 0.86, r"$\tau$", transform=axes[0].get_xaxis_transform(), ha="right", va="center", fontsize=6.6)
    axes[0].set_xlim(0.2, 1.0); axes[0].set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_title("(a) MemLens lines")
    axes[1].set_ylabel("Lines (%)", y=1.0)
    axes[1].set_xlabel("Line visibility $v(r)$", labelpad=1.5)

    b = fig.add_subplot(gs[:, 1])
    rows = [b_ for b_ in BENCH if b_ in G and G[b_]["lengthened"] > 0]
    rows.sort(key=lambda b_: -G[b_]["lengthened"])
    pts = [(SHORT[b_], G[b_]["v0_lengthened_mean"], G[b_]["v_gate_lengthened_mean"], 100 * G[b_]["lengthened"]) for b_ in rows]
    x = np.arange(len(pts))
    for xi, (_, h0, h1, share) in zip(x, pts):
        b.annotate("", xy=(xi, h1 - 0.012), xytext=(xi, h0 + 0.012),
                   arrowprops=dict(arrowstyle="-|>", color=VERM, linewidth=1.3, mutation_scale=6, shrinkA=0, shrinkB=0), zorder=2)
        b.plot([xi], [h0], marker="o", markersize=4.2, markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=0.8, linestyle="", zorder=3)
        b.plot([xi], [h1], marker="o", markersize=4.2, markerfacecolor=VERM, markeredgecolor="white", markeredgewidth=0.5, linestyle="", zorder=4)
        b.text(xi, h1 + 0.022, f"{h1:.2f}", ha="center", va="bottom", fontsize=6.0)
        b.text(xi, h0 - 0.024, f"{h0:.2f}", ha="center", va="top", fontsize=6.0)
    b.set_xticks(x, [f"{p_[0]}\n{p_[3]:.0f}%" for p_ in pts]); b.set_xlim(-0.55, len(pts) - 0.45)
    b.tick_params(axis="x", length=0)
    b.set_xlabel("share of lines lengthened", fontsize=5.8, labelpad=1.0)
    b.set_ylim(0.5, 1.0); b.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); b.set_ylabel("Line visibility $v(r)$")
    b.yaxis.grid(True, color=GRID, linewidth=0.5)
    b.set_title("(b) Lengthened lines")
    fig.legend(handles=[Line2D([], [], marker="o", markersize=4.2, markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=0.8,
                               linestyle="", label="base lines"),
                        Line2D([], [], marker="o", markersize=4.2, markerfacecolor=VERM, markeredgecolor="white", markeredgewidth=0.5,
                               linestyle="", label="with IVG")],
               loc="outside lower right", ncol=2, fontsize=5.8, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.15)
    save(fig, "vgs_gate", W, H, [f"results/p28/gate_stats.json (memlens for (a); {', '.join(rows)} for (b))"],
         "index statistics only, no accuracy; (a) MemLens-32k test lines, bins of 0.05, lines with v(r) below 0.2 (0.2%) are outside "
         "the axis; (b) mean visibility of the lines whose text IVG changes, at the base length and at the length IVG sets; the "
         "tick labels give the share of all lines that IVG lengthens; the y-axis starts at 0.5")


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
           ("vgs", "ContactSheet (ours)", "*", VERM, 62)]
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
