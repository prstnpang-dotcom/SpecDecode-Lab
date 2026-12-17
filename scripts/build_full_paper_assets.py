"""Build reproducible vector figures for the consolidated SpecDecode-Lab paper.

Every plotted value is read from retained v3.5/v3.6 evidence.  The script does
not run a model, alter experiment outputs, or infer missing measurements.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "full-paper-assets"
OUT.mkdir(parents=True, exist_ok=True)

SUMMARY = json.loads(
    (ROOT / "results/pilot-v36-analysis-01/summary.json").read_text(encoding="utf-8")
)
SHAPE_CACHE = json.loads(
    (
        ROOT
        / "evidence/verification/v36-shape-cache-20261129T163022304419Z/result.json"
    ).read_text(encoding="utf-8")
)
FP32 = json.loads(
    (
        ROOT
        / "evidence/verification/v36-fp32-feasibility-20261129T163132096599Z/result.json"
    ).read_text(encoding="utf-8")
)
ROWS = [
    json.loads(line)
    for line in (
        ROOT / "results/pilot-v36-observation-01/runs.jsonl"
    ).read_text(encoding="utf-8").splitlines()
]


BLUE = "#3B6FB6"
ORANGE = "#D97732"
GREEN = "#3F8F72"
RED = "#B84A4A"
GREY = "#6B7280"
LIGHT = "#E8EEF5"
INK = "#17212B"


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.5,
            "legend.fontsize": 8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.edgecolor": "#7B8794",
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def protocol_timeline() -> None:
    fig, ax = plt.subplots(figsize=(7.15, 2.15))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    nodes = [
        (0.02, "v3.5 FP16\n5 / 80 requests", LIGHT, INK),
        (0.22, "Exact-ID gate\nfirst mismatch", "#FBE9E7", RED),
        (0.42, "Controlled replay\nshape × cache history", "#FFF3DF", ORANGE),
        (0.63, "v3.6 FP32\nnew freeze", "#E8F3EE", GREEN),
        (0.82, "Pilot complete\n16 cal. / 80 obs.", "#E7EFFA", BLUE),
    ]
    width, height, y = 0.155, 0.45, 0.39
    for i, (x, label, face, edge) in enumerate(nodes):
        box = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor=face,
            edgecolor=edge,
            linewidth=1.1,
        )
        ax.add_patch(box)
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", color=INK)
        if i < len(nodes) - 1:
            nx = nodes[i + 1][0]
            ax.add_patch(
                FancyArrowPatch(
                    (x + width + 0.006, y + height / 2),
                    (nx - 0.006, y + height / 2),
                    arrowstyle="-|>",
                    mutation_scale=10,
                    linewidth=0.9,
                    color=GREY,
                )
            )

    ax.text(
        0.5,
        0.18,
        "Outcome: tested-request correctness restored; no stable speed-up established",
        ha="center",
        va="center",
        color=INK,
        fontsize=9,
        fontweight="bold",
    )
    ax.text(
        0.5,
        0.06,
        "O-S-P1 was exposed during diagnosis and is reported both included and excluded.",
        ha="center",
        va="center",
        color=GREY,
        fontsize=7.4,
    )
    save(fig, "figure-1-protocol-timeline")


def near_tie() -> None:
    c = {row["name"]: row for row in SHAPE_CACHE["conditions"]}
    fp = FP32["fp32_fresh_position42"]
    labels = ["FP16 AR", "FP16 fixed k4", "Shape only", "History only", "FP32 fresh"]
    vals_1469 = [
        c["R1_AR_hist42_q1"]["logit_1469"],
        c["R2_K4_hist41_q5"]["logit_1469"],
        c["S1_AR_hist41_q5"]["logit_1469"],
        c["H1_K4_hist41_q1q1"]["logit_1469"],
        fp["logit_1469"],
    ]
    vals_7016 = [
        c["R1_AR_hist42_q1"]["logit_7016"],
        c["R2_K4_hist41_q5"]["logit_7016"],
        c["S1_AR_hist41_q5"]["logit_7016"],
        c["H1_K4_hist41_q1q1"]["logit_7016"],
        fp["logit_7016"],
    ]

    delta = [b - a for a, b in zip(vals_1469, vals_7016)]
    fig, ax = plt.subplots(figsize=(7.15, 2.75))
    x = list(range(len(labels)))
    colors = [GREY if abs(v) < 1e-12 else ORANGE for v in delta]
    bars = ax.bar(x, delta, width=0.52, color=colors, edgecolor="white", linewidth=0.7)
    for i, (bar, value) in enumerate(zip(bars, delta)):
        if abs(value) < 1e-12:
            label = "tie → 1469"
            y = 0.00017
        elif i == len(delta) - 1:
            label = f"7016 by {value:.2e}"
            y = value + 0.00017
        else:
            label = f"7016 by {value:.7f}"
            y = value + 0.00017
        ax.text(i, y, label, ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("logit(7016) − logit(1469)")
    ax.set_ylim(-0.00035, 0.00885)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.grid(axis="y", color="#D5DCE3", linewidth=0.6, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "figure-2-near-tie-diagnostic")


def source_ratios() -> None:
    sources = SUMMARY["sources"]
    med = SUMMARY["source_median_seconds"]
    fig, ax = plt.subplots(figsize=(7.15, 3.0))
    for offset, method, color, marker, label in [
        (-0.10, "FIXED_K4", BLUE, "o", "Fixed k4"),
        (0.10, "HF_DYNAMIC", ORANGE, "s", "HF dynamic"),
    ]:
        ys = [med["AR"][s] / med[method][s] for s in sources]
        xs = [i + offset for i in range(len(sources))]
        ax.scatter(xs, ys, s=38, color=color, marker=marker, edgecolor="white", linewidth=0.7, label=label, zorder=3)
    ax.axhline(1.0, color=GREY, linestyle="--", linewidth=0.9)
    ax.text(len(sources) - 0.15, 1.025, "parity with AR", ha="right", va="bottom", color=GREY, fontsize=7)
    ax.set_xticks(range(len(sources)), sources)
    ax.set_ylabel("AR median latency / method median latency\n(>1 favours speculative method)")
    ax.set_ylim(0.45, 1.82)
    ax.grid(axis="y", color="#D5DCE3", linewidth=0.6, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    save(fig, "figure-3-source-latency-ratios")


def mechanism_scatter() -> None:
    sources = SUMMARY["sources"]
    med = SUMMARY["source_median_seconds"]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.85), sharey=True)
    for ax, method, color, marker, title in [
        (axes[0], "FIXED_K4", BLUE, "o", "Fixed k4"),
        (axes[1], "HF_DYNAMIC", ORANGE, "s", "HF dynamic"),
    ]:
        for source in sources:
            calls = statistics.median(
                row["forward_counts"]["target"]
                for row in ROWS
                if row["source_id"] == source and row["method"] == method
            )
            ratio = med["AR"][source] / med[method][source]
            ax.scatter(calls, ratio, s=38, color=color, marker=marker, edgecolor="white", linewidth=0.7, zorder=3)
            ax.annotate(source, (calls, ratio), xytext=(3, 3), textcoords="offset points", fontsize=6.2, color=INK)
        ax.axhline(1.0, color=GREY, linestyle="--", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("Target forward calls per source (median)")
        ax.grid(color="#D5DCE3", linewidth=0.55, alpha=0.75)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("AR latency / method latency")
    axes[0].set_ylim(0.45, 1.82)
    save(fig, "figure-4-target-calls-vs-speed")


def main() -> None:
    style()
    protocol_timeline()
    near_tie()
    source_ratios()
    mechanism_scatter()
    print(json.dumps({"output": str(OUT), "figures": 4}, indent=2))


if __name__ == "__main__":
    main()
