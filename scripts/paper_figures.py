"""Matplotlib figures of the manuscript, drawn from the result files.

    python scripts/paper_figures.py rq1 \
        artifacts/runs/retrieval_ab_questions_hotpotqa_bridge_h2.json \
        artifacts/runs/retrieval_ab_questions_hotpotqa_comparison_h2.json \
        docs/Graph_Rag/figures/fig_rq1.pdf

``rq1`` is the gold-evidence completeness figure (fig:rq1): for each passage arm
the number of the 100 questions of each HotpotQA type for which it supplied every
gold article, with its paired wins and losses against dense top-5 and the exact
McNemar p before adjustment. Every value is computed from the per-question
outcomes of the ``rag retrieval-ab`` reports and printed for checking.

Text is set by pdflatex through the PGF backend in the manuscript's own
sans-serif at its \\footnotesize (10 pt), with the number columns at 9 pt and
their heads at 8 pt, and the colours are the manuscript's Okabe-Ito palette, so
the figure matches the TikZ figures beside it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory

from multimodal_graph_rag.evaluation.statistics import mcnemar_exact

# The manuscript's palette (\definecolor in its preamble).
C_TEXT = "#0072B2"
C_GRAPH = "#009E73"
C_ALT = "#F0E442"

FOOTNOTESIZE = 10.0  # \footnotesize of a 12pt elsarticle
NUMBERS = 9.0  # the number columns
HEADS = 8.0  # the heads of the number columns
TEXT_WIDTH_IN = 390.0 / 72.27  # \textwidth of elsarticle preprint, 12pt

REFERENCE = "baseline"
ARMS = [  # (key in the report, row label, fill)
    ("dense-top3", "Dense top-3", ("mix", C_TEXT, 0.35, "white")),
    ("baseline", "Dense top-5", ("mix", C_TEXT, 0.80, "white")),
    ("bm25", "BM25 top-5", ("mix", C_ALT, 0.80, "black")),
    ("hybrid-rrf", "Hybrid (RRF)", ("mix", C_ALT, 0.80, "black")),
    ("+lexical", "Lexical expansion", ("mix", C_ALT, 0.80, "black")),
    ("+random", "Random padding", ("mix", "#000000", 0.25, "white")),
    ("+HippoRAG", r"HippoRAG\,2", ("mix", C_GRAPH, 0.35, "white")),
    ("+KGret", "+KGret", ("mix", C_GRAPH, 0.80, "white")),
]
PANELS = [  # (question type, title, right end of the count axis)
    ("bridge", r"Bridge ($n=100$)", 80),
    ("comparison", r"Comparison ($n=100$)", 97),
]
AXIS_START = 35


def mix(colour: str, share: float, other: str) -> tuple[float, float, float]:
    """xcolor's ``colour!share!other``: ``share`` of ``colour``, the rest ``other``."""
    a, b = to_rgb(colour), to_rgb(other)
    return tuple(share * x + (1 - share) * y for x, y in zip(a, b, strict=True))


def grey(share_black: float) -> tuple[float, float, float]:
    """xcolor's ``black!share``."""
    return mix("#000000", share_black, "white")


def format_p(p: float) -> str:
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def completeness_rows(report_path: Path) -> list[dict]:
    """Count, wins and losses against the reference, and exact McNemar p per arm."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    outcomes = report["arms"]["outcomes"]
    reference = [int(o[REFERENCE]["complete"]) for o in outcomes]
    rows = []
    for key, label, _ in ARMS:
        arm = [int(o[key]["complete"]) for o in outcomes]
        test = mcnemar_exact(reference, arm)
        rows.append(
            {
                "key": key,
                "label": label,
                "questions": len(arm),
                "complete": sum(arm),
                "wins": test["treatment_only"],
                "losses": test["baseline_only"],
                "p": test["p_value"],
            }
        )
        summary = report["arms"]["summary"][key]["complete"]
        if summary != sum(arm):
            sys.exit(f"{report_path.name}: {key} summary {summary} != {sum(arm)}")
    return rows


def draw_rq1(bridge: Path, comparison: Path, output: Path) -> None:
    data = {
        "bridge": completeness_rows(bridge),
        "comparison": completeness_rows(comparison),
    }
    for name, rows in data.items():
        print(f"== {name}")
        for r in rows:
            print(
                f"  {r['key']:<12} complete {r['complete']:>3}/{r['questions']}  "
                f"wins {r['wins']:>2} losses {r['losses']:>2}  p {r['p']:.4f}"
            )

    mpl.rcParams.update(
        {
            "pgf.texsystem": "pdflatex",
            "pgf.rcfonts": False,
            "pgf.preamble": r"\renewcommand{\familydefault}{\sfdefault}",
            "font.family": "sans-serif",
            "font.size": FOOTNOTESIZE,
        }
    )

    n_rows = len(ARMS)
    row_h = 0.5 / 2.54  # TikZ row pitch, 0.5 cm, in inches
    top_pad, bottom_pad = 0.46, 0.46
    height = top_pad + n_rows * row_h + bottom_pad
    fig = Figure(figsize=(TEXT_WIDTH_IN, height))

    label_w = 1.13  # inches for the row labels
    inch_per_question = 0.0129  # the same scale in both panels
    # Inches from the end of the dot axis to the right edge of each number column.
    columns = {"complete": 0.21, "paired": 0.79, "p": 1.33}
    widths = [(end - AXIS_START) * inch_per_question for _, _, end in PANELS]
    gap = TEXT_WIDTH_IN - label_w - sum(widths) - 2 * columns["p"] - 0.04
    ax_bottom = bottom_pad / height
    ax_height = n_rows * row_h / height

    axes = []
    x0 = label_w
    for dots_w in widths:
        axes.append(
            fig.add_axes(
                (x0 / TEXT_WIDTH_IN, ax_bottom, dots_w / TEXT_WIDTH_IN, ax_height)
            )
        )
        x0 += dots_w + columns["p"] + gap

    # Light bands on alternate rows, across labels, dots and numbers.
    band = blended_transform_factory(fig.transFigure, axes[0].transData)
    for i in range(1, n_rows, 2):
        fig.add_artist(
            Rectangle(
                (0.0, i - 0.5),
                1.0,
                1.0,
                transform=band,
                facecolor=grey(0.05),
                edgecolor="none",
                zorder=0,
            )
        )

    for ax, (name, title, end), dots_w in zip(axes, PANELS, widths, strict=True):
        rows = data[name]
        reference = next(r for r in rows if r["key"] == REFERENCE)["complete"]
        ax.set_xlim(AXIS_START, end)
        ax.set_ylim(n_rows - 0.5, -0.5)
        ax.set_axis_off()
        ax.patch.set_alpha(0)
        beside = blended_transform_factory(ax.transAxes, ax.transData)
        for v in (40, 60, 80):
            ax.add_line(
                Line2D([v, v], [-0.5, n_rows - 0.4], color=grey(0.2), lw=0.5, zorder=1)
            )
            ax.text(v, n_rows - 0.2, str(v), ha="center", va="top", color=grey(0.8))
        ax.add_line(
            Line2D(
                [reference, reference],
                [-0.5, n_rows - 0.4],
                color=mix(C_TEXT, 0.8, "black"),
                lw=1.0,
                ls=(0, (3, 2)),
                zorder=2,
            )
        )
        right = {k: 1 + inches / dots_w for k, inches in columns.items()}
        for y, (r, (_, _, fill)) in enumerate(zip(rows, ARMS, strict=True)):
            _, colour, share, other = fill
            # Stem from dense top-5 to the arm, the net of its wins and losses.
            ax.add_line(
                Line2D(
                    [reference, r["complete"]],
                    [y, y],
                    color=grey(0.6),
                    lw=1.4,
                    zorder=2,
                )
            )
            ax.plot(
                r["complete"],
                y,
                marker="o",
                markersize=7.4,
                markerfacecolor=mix(colour, share, other),
                markeredgecolor=grey(0.8),
                markeredgewidth=0.6,
                clip_on=False,
                zorder=3,
            )
            weight = "bold" if r["key"] == "+KGret" else "normal"
            cells = {"complete": str(r["complete"]), "p": "reference"}
            if r["key"] != REFERENCE:
                cells["paired"] = f"{r['wins']} / {r['losses']}"
                cells["p"] = format_p(r["p"])
            for column, text in cells.items():
                ax.text(
                    right[column],
                    y,
                    text,
                    transform=beside,
                    ha="right",
                    va="center_baseline",
                    fontsize=NUMBERS,
                    fontweight=weight if column == "complete" else "normal",
                )
        for column, text in (
            ("complete", "complete"),
            ("paired", "win / loss"),
            ("p", "$p$"),
        ):
            ax.text(
                right[column],
                -0.62,
                text,
                transform=beside,
                ha="right",
                va="baseline",
                fontsize=HEADS,
                fontstyle="italic",
                color=grey(0.8),
            )
        ax.text(
            0,
            -1.4,
            title,
            transform=beside,
            ha="left",
            va="bottom",
            fontweight="bold",
        )

    first = axes[0]
    for y, (_, label, _) in enumerate(ARMS):
        first.text(
            -0.1 / widths[0],
            y,
            label,
            transform=blended_transform_factory(first.transAxes, first.transData),
            ha="right",
            va="center_baseline",
            fontweight="bold" if label == "+KGret" else "normal",
        )
    fig.text(
        # midway between the outer ends of the two count axes
        (label_w + (x0 - gap - columns["p"])) / 2 / TEXT_WIDTH_IN,
        0.03 / height,
        "questions with every gold article supplied (of 100)",
        ha="center",
        va="bottom",
        color=grey(0.8),
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, backend="pgf")
    print(f"figure -> {output}")


def main(argv: list[str]) -> int:
    if len(argv) == 5 and argv[1] == "rq1":
        draw_rq1(Path(argv[2]), Path(argv[3]), Path(argv[4]))
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
