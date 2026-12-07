"""Benchmark charts for Singularity-MARC-0.8B (round 3, weights ec819b0a).

One accent on purpose: MARC is the solid orange dot or bar, every other model is grey.
Numbers come from the saved reports under marc/reports/ (no model or API calls);
the typed-eval table and the base-vs-r3 headline numbers are the model card's tables.

Run from the repo root:  python marc/docs/charts/make_charts.py
Needs matplotlib (3.10 used). Writes PNG (2x) and SVG next to this file.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPORTS = ROOT / "marc" / "reports"

# ---------------------------------------------------------------- style
# Two themes from the same greys. Light: ink on white. Dark: the same roles stepped for a near-black page.
THEMES = {
    "light": {"INK": "#0c0c0e", "ACCENT": "#e8590c", "GREY": "#8e9098", "GREY_DARK": "#5d5f68", "GREY_LIGHT": "#c4c5ca",
              "GRID": "#ebebed", "PAPER": "#ffffff", "SUFFIX": ""},
    "dark": {"INK": "#f2f2f3", "ACCENT": "#ff7a30", "GREY": "#7c7e86", "GREY_DARK": "#a3a5ad", "GREY_LIGHT": "#4b4d55",
             "GRID": "#232428", "PAPER": "#0c0c0e", "SUFFIX": "-dark"},
}
INK = ACCENT = GREY = GREY_DARK = GREY_LIGHT = GRID = PAPER = SUFFIX = ""


def set_theme(name: str) -> None:
    globals().update(THEMES[name])
    plt.rcParams.update({
        "axes.edgecolor": GREY, "axes.labelcolor": GREY_DARK, "xtick.color": GREY_DARK, "ytick.color": GREY_DARK,
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    })


for f in (
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    str(Path.home() / "Library/Fonts/Inter-Regular.ttf"),
    str(Path.home() / "Library/Fonts/Inter-Medium.ttf"),
    str(Path.home() / "Library/Fonts/Inter-SemiBold.ttf"),
    str(Path.home() / "Library/Fonts/Inter-Bold.ttf"),
):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)

SERIF = "Georgia"
SANS = "Inter"
plt.rcParams.update(
    {
        "font.family": [SANS, "DejaVu Sans"],
        "font.size": 12,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "svg.fonttype": "path",
    }
)

FOOT = "Singularity Layer  ·  Singularity-MARC-0.8B, round 3 (ec819b0a)"


def title(fig, text: str, sub: str, lede: str | None = None) -> None:
    """Title block measured in inches from the top, so it holds at any figure height."""
    h = fig.get_figheight()
    fig.text(0.06, 1 - 0.3 / h, text, family=SERIF, size=24, weight="bold", color=INK, ha="left", va="top")
    fig.text(0.06, 1 - 0.85 / h, sub, size=12, color=GREY_DARK, ha="left", va="top", linespacing=1.35)
    if lede:
        fig.text(0.06, 1 - 1.45 / h, lede, size=10.5, color=INK, ha="left", va="top", linespacing=1.4)


def footer(fig, note: str) -> None:
    fig.text(0.06, 0.06, note, size=9.5, color=GREY_DARK, ha="left", va="bottom", linespacing=1.45)
    fig.text(0.06, 0.018, FOOT, size=9, color=INK, ha="left", va="bottom", weight="bold")


def clean(ax, grid_axis: str = "both") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    fig.savefig(HERE / f"{name}{SUFFIX}.png", dpi=200)
    fig.savefig(HERE / f"{name}{SUFFIX}.svg")
    plt.close(fig)
    print("wrote", name + SUFFIX)


def load(p: str):
    return json.loads((REPORTS / p).read_text())


# ---------------------------------------------------------------- data

MARC = "MARC-0.8B (r3)"
JEV = "Jev 1.14"

# Decision-model class on MARC-eval-unseen (1,000 rows), model card typed table.
# Latency = recorded p50 per call (round1/baseline_*.json; MARC = speed/h200.json p50, one request at a time).
DECISION_CLASS = [
    # name, typed accuracy, p50 seconds
    (JEV, 0.906, 0.388),
    ("clef-flash", 0.767, 0.1646),
    ("Kev-0.8B", 0.600, 0.163),
    ("xMESH-0.8B", 0.333, 0.1187),
    ("Laya Router", 0.212, 0.0213),
]
MARC_TYPED, MARC_P50, MARC_BATCHED = 0.961, 0.46, 0.0257  # round3/trained_hint_s0.json batched_seconds_per_row
BASE_TYPED = 0.364  # Qwen3.5-0.8B base; timed only batched, so drawn as a reference line

FRONTIER_DIRS = {
    "Claude Opus 5.5": "opus",
    "Claude Sonnet 5.5": "sonnet",
    "Claude Haiku 5.5": "haiku",
    "Gemini 4 Argon": "gemini-pro",
    "Gemini 3.8 Flash": "gemini-flash",
    "Grok 4.7": "grok",
    "Mistral Large 4": "mistral-large",
    "DeepSeek V4 Pro": "deepseek",
    "Qwen3.8 Max": "qwen-max",
    "GLM-5.4": "glm",
}
# Small models on the holdout (job hf-6b1504ee, marc/reports/holdout_r5/summary.json): chart name -> summary name
HOLDOUT_SMALL = {"clef-flash": ("Cloudflare clef-flash", "decision"), "Kev-0.8B": ("Kev-0.8B", "decision"),
                 "xMESH-0.8B": ("Singularity-xMESH-0.8B", "decision"), "Laya Router": ("Laya (Router)", "decision"),
                 "Qwen3.5-0.8B base": ("Qwen3.5-0.8B base", "base")}


def big_models_eval():
    """(name, typed accuracy, p50 s, rows) for large/frontier models on MARC-eval-unseen."""
    out = []
    q = load("round1/baseline_qwen3.8-27b.json")
    out.append(("Qwen3.8-27B", q["typed"]["typed_accuracy"], q["latency_p50_s"], 1000))
    g = load("round1/baseline_gpt-6.1-terra_sample120.json")
    out.append(("GPT-6.1-Terra", g["typed"]["typed_accuracy"], g["latency_p50_s"], 120))
    for name, d in FRONTIER_DIRS.items():
        p = REPORTS / f"frontier/runs/{d}/main/report.json"
        if p.exists():
            r = json.loads(p.read_text())
            out.append((name, r["typed"]["typed_accuracy"], r["latency_p50_s"], 150))
    return out


def holdout_rows():
    """(name, typed accuracy, mode, single pick, group) on the 49-row fresh holdout."""
    jv = load("realworld_v2/jev/jev_vs_r3.json")["holdout_r5_49"]
    m, j = jv["MARC r3 (projected)"], jv["Jev 1.14"]
    rows = [
        (MARC, m["typed_accuracy"], m["decision_mode_accuracy"], m["single_pick_accuracy"], "marc"),
        (JEV, j["typed_accuracy"], j["decision_mode_accuracy"], j["single_pick_accuracy"], "decision"),
    ]
    small = load("holdout_r5/summary.json")["models"]
    for name, (key, group) in HOLDOUT_SMALL.items():
        t = small[key]
        rows.append((name, t["typed_accuracy"], t["decision_mode_accuracy"], t["single_pick_accuracy"], group))
    for name, d in FRONTIER_DIRS.items():
        p = REPORTS / f"frontier/runs/{d}/ho/report.json"
        if p.exists():
            t = json.loads(p.read_text())["typed"]
            rows.append((name, t["typed_accuracy"], t["decision_mode_accuracy"], t["single_pick_accuracy"], "big"))
    return rows


def dot(ax, x, y, group, size=None):
    if group == "marc":
        ax.scatter(x, y, s=size or 170, facecolor=ACCENT, edgecolor=ACCENT, linewidth=0, zorder=5)
    elif group == "decision":
        ax.scatter(x, y, s=size or 100, facecolor=PAPER, edgecolor=GREY_DARK, linewidth=1.9, zorder=4)
    else:
        ax.scatter(x, y, s=size or 85, facecolor=GREY_LIGHT, edgecolor=GREY_LIGHT, linewidth=0, zorder=3)


# ---------------------------------------------------------------- 1. hero scatter
def hero():
    H = 7.2
    fig = plt.figure(figsize=(8, H))
    ax = fig.add_axes([0.1, 1.55 / H, 0.86, 1 - 1.75 / H - 1.55 / H])
    clean(ax)
    ax.set_xscale("log")
    ax.set_xlim(0.012, 60)
    ax.set_ylim(0.15, 1.03)
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2", "5", "10", "20"])
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Seconds per decision, median (log scale)", size=11.5)
    ax.set_ylabel("Typed accuracy (mode + pick)", size=11.5)

    ax.axhline(BASE_TYPED, color=GREY, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(0.013, BASE_TYPED + 0.012, "Qwen3.5-0.8B base, 0.364 (timed only batched)", size=10, color=GREY_DARK,
            ha="left", va="bottom")

    # decision-model class
    offs = {JEV: (-10, -3, "right"), "clef-flash": (-10, 0, "right"), "Kev-0.8B": (-10, 0, "right"),
            "xMESH-0.8B": (10, -9, "left"), "Laya Router": (10, 0, "left")}
    for name, acc, sec in DECISION_CLASS:
        dot(ax, sec, acc, "decision")
        dx, dy, ha = offs[name]
        lab = f"{acc:.3f}  {name}" if ha == "right" else f"{name}  {acc:.3f}"
        ax.annotate(lab, (sec, acc), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    size=10.5, color=INK)

    # large and frontier models: labels stacked in a column on the right, with leader lines
    big = sorted(big_models_eval(), key=lambda r: -r[1])
    label_x = 14.0
    ys = []
    for i, (name, acc, sec, n) in enumerate(big):
        dot(ax, sec, acc, "big")
        y = acc
        if ys and ys[-1] - y < 0.034:
            y = ys[-1] - 0.034
        ys.append(y)
        suffix = "" if n == 1000 else f" ({n} rows)"
        ax.plot([sec * 1.08, label_x * 0.93], [acc, y], color=GREY_LIGHT, lw=0.7, zorder=2)
        ax.text(label_x, y, f"{name}  {acc:.3f}{suffix}", size=9.5, color=GREY_DARK, ha="left", va="center")
    ax.set_xlim(0.012, 300)
    ax.spines["bottom"].set_bounds(0.012, 30)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())

    # MARC
    dot(ax, MARC_P50, MARC_TYPED, "marc")
    ax.annotate(f"MARC-0.8B  {MARC_TYPED:.3f}", (MARC_P50, MARC_TYPED), xytext=(0, 13), textcoords="offset points",
                ha="center", va="bottom", size=12, weight="bold", color=INK)
    ax.scatter(MARC_BATCHED, MARC_TYPED, s=70, facecolor=PAPER, edgecolor=ACCENT, linewidth=1.5, zorder=4)
    ax.plot([MARC_BATCHED * 1.15, MARC_P50 / 1.15], [MARC_TYPED, MARC_TYPED], color=ACCENT, lw=0.8, ls=(0, (1, 2)), zorder=2)
    ax.annotate("MARC batched,\n0.03 s per row", (MARC_BATCHED, MARC_TYPED), xytext=(0, -13), textcoords="offset points",
                ha="center", va="top", size=9.5, color=GREY_DARK)

    # legend
    lx = fig.add_axes([0.06, 1 - 1.5 / H, 0.9, 0.22 / H])
    lx.axis("off")
    lx.set_xlim(0, 1)
    lx.set_ylim(0, 1)
    dot(lx, 0.01, 0.5, "marc", 110)
    lx.text(0.03, 0.5, "MARC-0.8B", va="center", size=10.5, weight="bold", color=INK)
    dot(lx, 0.2, 0.5, "decision", 70)
    lx.text(0.22, 0.5, "typed decision models", va="center", size=10.5, color=INK)
    dot(lx, 0.52, 0.5, "big", 60)
    lx.text(0.54, 0.5, "large and frontier models", va="center", size=10.5, color=INK)

    title(fig, "Decision accuracy against speed", "MARC-eval-unseen: requests with unseen brands, same payload and scorer")
    footer(fig, "Decision models, Qwen3.8-27B and MARC: all 1,000 rows. Frontier: a 150-row stratified sample (GPT-6.1: 120),\n"
                "where MARC scores 0.953. Latency is not like-for-like: hosted models include the network.")
    save(fig, "hero_accuracy_vs_latency")


# ---------------------------------------------------------------- 2. fresh real-question holdout
def holdout():
    rows = sorted(holdout_rows(), key=lambda r: r[2])
    n = len(rows)
    H = 11.0
    fig = plt.figure(figsize=(8, H))
    bottom, top = 1.75 / H, 1 - 3.0 / H
    axm = fig.add_axes([0.32, bottom, 0.27, top - bottom])
    axp = fig.add_axes([0.63, bottom, 0.27, top - bottom])
    for a, lab in ((axm, "Decision mode"), (axp, "Single pick")):
        a.set_xlim(0, 1)
        a.set_ylim(-0.7, n - 0.3)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
        a.grid(True, axis="x", color=GRID, linewidth=0.8)
        a.set_axisbelow(True)
        a.set_yticks([])
        a.set_xticks([0, 0.5, 1.0])
        a.set_xticklabels(["0", "0.5", "1"])
        a.tick_params(axis="x", length=0)
        a.text(0, n - 0.1, lab, size=11, weight="bold", color=INK, va="bottom")
    colour = {"marc": ACCENT, "decision": GREY_DARK, "big": GREY_LIGHT, "base": GREY}  # noqa: F841
    i = 0
    for name, typed, mode, pick, g in rows:
        is_marc = g == "marc"
        w = "bold" if is_marc else "normal"
        axm.text(-0.06, i, name, ha="right", va="center", size=11.5 if is_marc else 10.5, weight=w,
                 color=INK if g != "big" else GREY_DARK)
        for a, v in ((axm, mode), (axp, pick)):
            if g == "decision":
                a.barh(i, v, height=0.62, color=PAPER, edgecolor=GREY_DARK, linewidth=1.6)
            else:
                a.barh(i, v, height=0.62, color=colour[g])
            a.text(v + 0.03, i, f"{v:.2f}", va="center", size=10, weight=w, color=INK if g != "big" else GREY_DARK)
        i += 1
    # legend
    lx = fig.add_axes([0.06, 1 - 2.45 / H, 0.9, 0.25 / H])
    lx.axis("off")
    lx.set_xlim(0, 1)
    lx.set_ylim(0, 1)
    lx.add_patch(plt.Rectangle((0.0, 0.15), 0.03, 0.7, color=ACCENT))
    lx.text(0.04, 0.5, "MARC-0.8B", va="center", size=10.5, weight="bold", color=INK)
    lx.add_patch(plt.Rectangle((0.2, 0.15), 0.03, 0.7, facecolor=PAPER, edgecolor=GREY_DARK, linewidth=1.4))
    lx.text(0.24, 0.5, "typed decision models", va="center", size=10.5, color=INK)
    lx.add_patch(plt.Rectangle((0.53, 0.15), 0.03, 0.7, color=GREY_LIGHT))
    lx.text(0.57, 0.5, "large and frontier models", va="center", size=10.5, color=INK)
    title(fig, "Fresh real questions",
          "49 new posts from Ask HN and Software Recommendations Stack Exchange\nasking which service to use, collected after round 3",
          "Among small models, clef-flash gets the mode right most often (0.73, MARC 0.69) and ties MARC on\n"
          "the pick (0.39). Jev never picks when nothing fits but gives up on 19 of 29 asks where a service\n"
          "fits (MARC and clef-flash: 7). Most large models we ran score higher than every small model.")
    footer(fig, "Two-labeler key, 28 single rows. One row = 2.0 points (single pick: 3.6). Never used to choose a model.")
    save(fig, "holdout_mode_and_pick")


# ---------------------------------------------------------------- 3. base vs r3
def before_after():
    higher = [
        ("Exact decision match", 0.261, 0.932),
        ("Single pick", 0.520, 0.946),
        ("Workflow", 0.005, 0.855),
        ("Valid workflow", 0.010, 0.890),
        ("Abstain", 0.000, 0.953),
        ("Clarify", 0.000, 0.967),
        ("Typed accuracy", 0.364, 0.961),
        ("Same decision, candidates reordered", 0.32, 0.936),
    ]
    lower = [
        ("Hard-constraint violations", 0.423, 0.015),
        ("Calibration error (ECE)", 0.122, 0.023),
    ]
    fig = plt.figure(figsize=(8, 9.2))
    ax = fig.add_axes([0.38, 0.33, 0.52, 0.5])
    ax2 = fig.add_axes([0.38, 0.13, 0.52, 0.1])
    for a, data, xmax in ((ax, higher, 1.0), (ax2, lower, 0.5)):
        n = len(data)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
        a.grid(True, axis="x", color=GRID, linewidth=0.8)
        a.set_axisbelow(True)
        a.set_yticks([])
        a.tick_params(axis="x", length=0)
        a.set_xlim(0, xmax)
        a.set_ylim(-0.6, n - 0.4)
        for i, (name, b, r) in enumerate(reversed(data)):
            a.text(-0.03 * xmax, i, name, ha="right", va="center", size=11, color=INK)
            a.plot([b, r], [i, i], color=GREY, lw=2, zorder=1, solid_capstyle="round")
            a.scatter(b, i, s=80, facecolor=PAPER, edgecolor=GREY, linewidth=1.8, zorder=3)
            a.scatter(r, i, s=110, facecolor=ACCENT, edgecolor=ACCENT, zorder=4)
            fmt = (lambda x: f"{x * 100:.1f}%") if name.startswith("Hard") else (lambda x: f"{x:.3f}")
            left, right = (b, r) if r >= b else (r, b)
            a.text(left - 0.012 * xmax, i + 0.36, fmt(left), ha="right", va="center", size=9.5,
                   color=INK if left == r else GREY_DARK, weight="bold" if left == r else "normal")
            a.text(right + 0.012 * xmax, i + 0.36, fmt(right), ha="left", va="center", size=9.5,
                   color=INK if right == r else GREY_DARK, weight="bold" if right == r else "normal")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1"])
    ax2.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.text(0, 1.015, "Higher is better", size=10.5, color=GREY_DARK, weight="bold", transform=ax.transAxes, va="bottom")
    ax2.text(0, 1.06, "Lower is better", size=10.5, color=GREY_DARK, weight="bold", transform=ax2.transAxes, va="bottom")
    # legend
    fig.text(0.38, 0.865, "", size=1)
    lx = fig.add_axes([0.06, 0.85, 0.6, 0.03])
    lx.axis("off")
    lx.set_xlim(0, 1)
    lx.set_ylim(0, 1)
    lx.scatter(0.02, 0.5, s=80, facecolor=PAPER, edgecolor=GREY, linewidth=1.8)
    lx.text(0.05, 0.5, "Qwen3.5-0.8B base", va="center", size=11, color=GREY_DARK)
    lx.scatter(0.42, 0.5, s=110, facecolor=ACCENT)
    lx.text(0.45, 0.5, "MARC-0.8B (round 3)", va="center", size=11, color=INK, weight="bold")
    title(fig, "Same 0.8B model, before and after", "MARC-eval-unseen, 1,000 requests with unseen brands")
    footer(fig, "Reorder consistency: base 0.29 to 0.35 across seeds (midpoint shown), MARC 3-seed mean.\n"
                "Typed accuracy: mode + pick. ECE: decision-token probability for both models.")
    save(fig, "base_vs_r3")


# ---------------------------------------------------------------- 4. no regression
def no_regression():
    data = [
        ("ARC-Challenge\n1,172 questions", 0.6203, 0.6672, None, None),
        ("MMLU\n3 samples of 1,000", 0.459, 0.4763, [0.454, 0.481, 0.442], [0.466, 0.534, 0.429]),
    ]
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_axes([0.11, 0.24, 0.83, 0.47])
    clean(ax, "y")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(0, 0.8)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    w = 0.32
    for i, (name, b, r, bs, rs) in enumerate(data):
        ax.bar(i - w / 2 - 0.02, b, width=w, color=GREY)
        ax.bar(i + w / 2 + 0.02, r, width=w, color=ACCENT)
        top_b = max([b] + (bs or []))
        top_r = max([r] + (rs or []))
        ax.text(i - w / 2 - 0.02, top_b + 0.015, f"{b:.3f}", ha="center", va="bottom", size=11, color=GREY_DARK)
        ax.text(i + w / 2 + 0.02, top_r + 0.015, f"{r:.3f}", ha="center", va="bottom", size=11.5, color=INK, weight="bold")
        if bs:
            for s in bs:
                ax.scatter(i - w / 2 - 0.02, s, s=22, facecolor=PAPER, edgecolor=INK, linewidth=1, zorder=4)
            for s in rs:
                ax.scatter(i + w / 2 + 0.02, s, s=22, facecolor=PAPER, edgecolor=INK, linewidth=1, zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([d[0] for d in data], size=11.5, color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Accuracy", size=11.5)
    lx = fig.add_axes([0.06, 0.755, 0.88, 0.03])
    lx.axis("off")
    lx.set_xlim(0, 1)
    lx.set_ylim(0, 1)
    lx.add_patch(plt.Rectangle((0.0, 0.2), 0.025, 0.6, color=GREY))
    lx.text(0.035, 0.5, "Qwen3.5-0.8B base", va="center", size=11, color=GREY_DARK)
    lx.add_patch(plt.Rectangle((0.32, 0.2), 0.025, 0.6, color=ACCENT))
    lx.text(0.355, 0.5, "MARC-0.8B (round 3)", va="center", size=11, color=INK, weight="bold")
    lx.scatter(0.67, 0.5, s=22, facecolor=PAPER, edgecolor=INK, linewidth=1)
    lx.text(0.685, 0.5, "one MMLU sample", va="center", size=11, color=GREY_DARK)
    title(fig, "No general regression", "General knowledge and reasoning after post-training, base vs round 3")
    footer(fig, "MMLU bars are the mean of three 1,000-question samples (seeds 0, 1, 2); the dots are each sample.\n"
                "MARC's three samples spread by 10 points, so MMLU is flat within noise; ARC is up 4.7 points.")
    save(fig, "no_regression")


# ---------------------------------------------------------------- 0. headline: same-rows bars
# Small decision models: typed only (no full decision), all 1,000 rows, model card typed table; latency = p50 per call.
SMALL_1000 = [
    (JEV, 0.906, 0.39),
    ("clef-flash", 0.767, 0.16),
    ("Kev-0.8B", 0.600, 0.16),
    ("Qwen3.5-0.8B base", 0.364, None),  # generative: exact match 0.261, timed only batched
    ("xMESH-0.8B", 0.333, 0.12),
    ("Laya Router", 0.212, 0.02),
]


def headline():
    h = load("frontier/headline.json")
    groups = []
    m150 = h["main150"]
    rest = sorted(((k, v) for k, v in m150.items() if isinstance(v, dict) and k not in ("MARC-0.8B", "Qwen3.8-27B")),
                  key=lambda kv: -kv[1]["typed_accuracy"])
    g = [(k, v, "big") for k, v in rest]
    g.insert(sum(v["typed_accuracy"] > m150["MARC-0.8B"]["typed_accuracy"] for _, v in rest), ("MARC-0.8B", m150["MARC-0.8B"], "marc"))
    groups.append(("Frontier sample: the same 150 rows for every model", g))
    g120 = h["gpt120"]
    groups.append(("GPT-6.1-Terra's own 120 rows", [("MARC-0.8B", g120["MARC-0.8B"], "marc"),
                                                    ("GPT-6.1-Terra", g120["GPT-6.1-Terra"], "big")]))
    f = h["full1000"]
    g = [("MARC-0.8B", f["MARC-0.8B"], "marc"), ("Qwen3.8-27B", f["Qwen3.8-27B"], "big")]
    for name, acc, sec in SMALL_1000:
        v = {"typed_accuracy": acc, "latency_p50_s": sec}
        if name == "Qwen3.5-0.8B base":
            v["exact_match"] = 0.261
        g.append((name, v, "decision"))
    g.sort(key=lambda r: -r[1]["typed_accuracy"])
    groups.append(("All 1,000 rows", g))

    n_rows = sum(len(x[1]) for x in groups)
    row_h, gap = 0.36, 0.62
    plot_h = n_rows * row_h + len(groups) * gap
    top_in, bot_in = 1.95, 1.55
    H = top_in + plot_h + bot_in
    fig = plt.figure(figsize=(9, H))
    ax = fig.add_axes([0.0, bot_in / H, 1.0, plot_h / H])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(plot_h, 0)
    x0, x1 = 0.27, 0.60  # bar area, 0 to 1 typed accuracy
    cols = {"Typed": 0.665, "Exact": 0.76, "$ / 1k": 0.86, "s": 0.955}
    head_y = gap - 0.2
    for lab, x in (("Typed acc.", cols["Typed"]), ("Exact match", cols["Exact"]),
                   ("$ per 1k", cols["$ / 1k"]), ("s / decision", cols["s"])):
        ax.text(x, head_y, lab, ha="right", va="center", size=9.5, color=GREY_DARK, weight="bold")
    y = 0.0
    for gname, items in groups:
        y += gap
        ax.text(0.06, y - 0.2, gname, ha="left", va="center", size=10.5, color=INK, weight="bold")
        ax.plot([0.06, 0.955], [y - 0.02, y - 0.02], color=GRID, lw=0.9)
        for name, v, kind in items:
            yc = y + row_h / 2
            acc = v["typed_accuracy"]
            w = (x1 - x0) * acc
            is_marc = kind == "marc"
            if kind == "marc":
                ax.add_patch(plt.Rectangle((x0, yc - 0.13), w, 0.26, color=ACCENT))
            elif kind == "decision":
                ax.add_patch(plt.Rectangle((x0, yc - 0.12), w, 0.24, facecolor=PAPER, edgecolor=GREY_DARK, lw=1.3))
            else:
                ax.add_patch(plt.Rectangle((x0, yc - 0.13), w, 0.26, color=GREY_LIGHT))
            col = INK if kind != "big" else GREY_DARK
            wt = "bold" if is_marc else "normal"
            ax.text(x0 - 0.012, yc, name, ha="right", va="center", size=10.5 if not is_marc else 11, color=col,
                    weight=wt)
            em = v.get("exact_match")
            usd = v.get("usd_per_1k_decisions")
            sec = v.get("latency_p50_s")
            vals = {"Typed": f"{acc:.3f}", "Exact": f"{em:.3f}" if em is not None else "typed only",
                    "$ / 1k": (f"${usd:.3f}" if usd < 0.1 else f"${usd:.2f}") if usd is not None else "",
                    "s": f"{sec:.2f}" if sec is not None else ""}
            for c, x in cols.items():
                ax.text(x, yc, vals[c], ha="right", va="center", size=10 if vals[c] != "typed only" else 8.5,
                        color=col if vals[c] != "typed only" else GREY, weight=wt)
            y += row_h
    # light gridlines for the bar area
    for t in (0.5, 1.0):
        ax.plot([x0 + (x1 - x0) * t] * 2, [gap - 0.02, plot_h], color=GRID, lw=0.7, zorder=0)
        ax.text(x0 + (x1 - x0) * t, plot_h + 0.05, f"{t:g}", ha="center", va="top", size=8.5, color=GREY)
    ax.text(x0, plot_h + 0.05, "0", ha="center", va="top", size=8.5, color=GREY)

    lx = fig.add_axes([0.06, 1 - 1.75 / H, 0.9, 0.24 / H])
    lx.axis("off")
    lx.set_xlim(0, 1)
    lx.set_ylim(0, 1)
    lx.add_patch(plt.Rectangle((0.0, 0.15), 0.03, 0.7, color=ACCENT))
    lx.text(0.04, 0.5, "MARC-0.8B", va="center", size=10.5, weight="bold", color=INK)
    lx.add_patch(plt.Rectangle((0.18, 0.15), 0.03, 0.7, color=GREY_LIGHT))
    lx.text(0.22, 0.5, "frontier and large models", va="center", size=10.5, color=INK)
    lx.add_patch(plt.Rectangle((0.52, 0.15), 0.03, 0.7, facecolor=PAPER, edgecolor=GREY_DARK, linewidth=1.3))
    lx.text(0.56, 0.5, "small decision models (all 1,000 rows)", va="center", size=10.5, color=INK)
    title(fig, "Service decisions on unseen brands",
          "MARC-eval-unseen. MARC is a 0.8B model that runs locally, on one GPU or a Mac.\n"
          "Bars: typed accuracy (decision mode + pick). Each group compares models on the same rows.")
    footer(fig, "Same prompt and scorer, temperature 0. Exact match also checks the full decision, including the workflow DAG.\n"
                "MARC: one H200 at 32.8 decisions/s batched; hosted cost = API spend on these rows; latency is one request\n"
                "at a time and includes the network for hosted models.")
    save(fig, "headline_frontier")


if __name__ == "__main__":
    import sys

    only = set(sys.argv[1:])
    for theme in ("light", "dark"):
        set_theme(theme)
        for fn in (headline, hero, holdout, before_after, no_regression):
            if not only or fn.__name__ in only:
                fn()
