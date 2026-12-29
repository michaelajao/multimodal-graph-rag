"""TikZ source of the evidence-state figure (fig:statedist).

    python scripts/state_figure.py artifacts/runs/text_sets_4gen/text_set_report.json \
        docs/Graph_Rag/figures/fig_statedist.tex

Reads the state counts written by ``text_set_report.py``. Panels (a) and (b)
show each system pooled over the generators, panels (c) and (d) each generator
under dense top-5. Lines of an existing output file that start with ``%GEM5``
hold a superseded version of the figure and are copied to the end of the new one.
"""

import json
import sys
from pathlib import Path

SYSTEMS = [
    ("dense-top3", "Dense top-3"),
    ("+KG", "+KG"),
    ("baseline", "Dense top-5"),
    ("bm25", "BM25 top-5"),
    ("hybrid-rrf", "Hybrid (RRF)"),
    ("+lexical", "Lexical expansion"),
    ("+random", "Random padding"),
    ("+HippoRAG", "HippoRAG\\,2"),
    ("+KGret", "\\textbf{+KGret}"),
    ("control:oracle", "Oracle"),
    ("control:partial-gold", "Partial gold"),
    ("control:shuffled", "Shuffled"),
]
GENERATORS = [
    ("llama4-scout", "Llama 4 Scout"),
    ("gpt-6-luna", "GPT-6 Luna"),
    ("gemma-4-31b", "Gemma 4 31B"),
    ("gemini-3.8-flash", "Gemini 3.8 Flash"),
    ("qwen3.8-max", "Qwen 3.8 Max"),
]
CORRECT = [
    ("complete_retrieval", "cCredit!75"),
    ("non_gold_supported_answer", "cNotCredit"),
    ("closed_book_answer", "cNotCredit!45"),
    ("unsupported_answer", "cNotCredit!20"),
]
WRONG = [
    ("evidence_use_failure", "black!72"),
    ("incomplete_retrieval", "black!42"),
    ("retrieval_failure", "black!16"),
]
WIDTH = 5.0  # cm for 100%
PITCH = 0.42  # cm between rows
HALF_BAR = 0.155  # cm from the middle of a bar to its edge
CONTROL_GAP = 0.2  # cm more above the first evidence control
LEFT = {"bridge": 0.0, "comparison": 5.6}
LABEL_LEFT = -2.75  # cm, left edge of the row labels and of the legend
NUMBERS = {2: "two", 3: "three", 4: "four", 5: "five"}
STYLE = r"""\begin{tikzpicture}[
  row/.style  = {font=\sffamily\footnotesize, anchor=base east, inner sep=0pt},
  tick/.style = {font=\sffamily\scriptsize, text=black!80, below},
  axis/.style = {font=\sffamily\scriptsize, text=black!80, anchor=base},
  ttl/.style  = {font=\sffamily\footnotesize\bfseries, anchor=south west, inner xsep=0pt},
  leg/.style  = {font=\sffamily\scriptsize, anchor=base west, inner sep=0pt},
  key/.style  = {draw=black!45, line width=0.25pt},
]"""


def bar(counts: dict[str, int], left: float, y: float) -> list[str]:
    known = {name for name, _ in CORRECT + WRONG}
    if set(counts) - known:
        raise SystemExit(f"state without a colour: {sorted(set(counts) - known)}")
    total = sum(counts.values())
    lines, x, low, high = [], left, y - HALF_BAR, y + HALF_BAR
    for name, fill in CORRECT + WRONG:
        if name == WRONG[0][0]:
            mark = x
        end = x + WIDTH * counts.get(name, 0) / total
        if end > x:
            lines.append(
                f"\\filldraw[fill={fill}, draw=white, line width=0.5pt] "
                f"({x:.3f},{low:.3f}) rectangle ({end:.3f},{high:.3f});"
            )
        x = end
    lines.append(
        f"\\draw[black!45, line width=0.25pt] ({left:.3f},{low:.3f}) "
        f"rectangle ({left + WIDTH:.3f},{high:.3f});"
    )
    lines.append(
        f"\\draw[black, line width=1pt] ({mark:.3f},{low - 0.04:.3f}) -- "
        f"({mark:.3f},{high + 0.04:.3f});"
    )
    return lines


def axis(title: str, left: float, top: float, bottom: float) -> list[str]:
    lines = [f"\\node[ttl] at ({left:.3f},{top:.3f}) {{{title}}};"]
    for percent in (0, 25, 50, 75, 100):
        x = left + WIDTH * percent / 100
        lines.append(
            f"\\draw[black!25, line width=0.4pt] ({x:.3f},{top:.3f}) -- ({x:.3f},{bottom:.3f});"
        )
        lines.append(f"\\node[tick] at ({x:.3f},{bottom:.3f}) {{{percent}}};")
    return lines


def panels(rows, first: float, titles) -> tuple[list[str], float]:
    """Bridge and comparison bars side by side; ``rows`` holds label and counts."""
    heights, y = [], first + PITCH
    for label, _, _ in rows:
        y -= PITCH + (CONTROL_GAP if label == "Oracle" else 0)
        heights.append(y)
    top, bottom = first + 0.23, y - 0.23
    lines = axis(titles[0], LEFT["bridge"], top, bottom)
    lines += axis(titles[1], LEFT["comparison"], top, bottom)
    for y, (label, bridge, comparison) in zip(heights, rows, strict=True):
        lines += bar(bridge, LEFT["bridge"], y)
        lines.append(f"\\node[row] at (-0.150,{y - 0.11:.3f}) {{{label}}};")
        lines += bar(comparison, LEFT["comparison"], y)
    return lines, bottom


def axis_title(bottom: float) -> list[str]:
    """The shared unit, under the tick labels of both columns."""
    return [
        f"\\node[axis] at ({left + WIDTH / 2:.3f},{bottom - 0.72:.3f}) "
        "{share of answers (\\%)};"
        for left in LEFT.values()
    ]


def legend(top: float) -> list[str]:
    """The states under the three groups of Figs. 1 and 3, left to right as in a bar."""
    groups = [
        (LABEL_LEFT, "Correct, credited", [("cCredit!75", "8 complete retrieval")]),
        (
            1.45,
            "Correct, not credited",
            [
                ("cNotCredit", "3 supported by incomplete evidence"),
                ("cNotCredit!45", "4 closed-book recoverable"),
                ("cNotCredit!20", "5 unsupported"),
            ],
        ),
        (
            7.3,
            "Error",
            [
                ("black!72", "7 evidence-use failure"),
                ("black!42", "6 incomplete retrieval"),
                ("black!16", "2 retrieval failure"),
            ],
        ),
    ]
    lines = []
    for x, heading, entries in groups:
        lines.append(
            f"\\node[leg, font=\\sffamily\\scriptsize\\bfseries] "
            f"at ({x:.3f},{top:.3f}) {{{heading}}};"
        )
        for row, (fill, label) in enumerate(entries, 1):
            y = top - 0.4 * row
            lines.append(
                f"\\filldraw[key, fill={fill}] ({x:.3f},{y - 0.03:.3f}) rectangle "
                f"({x + 0.4:.3f},{y + 0.2:.3f});"
            )
            lines.append(f"\\node[leg] at ({x + 0.52:.3f},{y:.3f}) {{{label}}};")
    x, y = LABEL_LEFT + 0.2, top - 1.7  # below the groups, since it spans two
    lines.append(
        f"\\draw[black, line width=1pt] ({x:.3f},{y - 0.07:.3f}) -- "
        f"({x:.3f},{y + 0.24:.3f});"
    )
    lines.append(
        f"\\node[leg] at ({x + 0.32:.3f},{y:.3f}) {{end of all correct answers}};"
    )
    return lines


def figure(report: dict) -> str:
    states, used = report["states"], report["generators"]
    pooled = [
        (
            label,
            states["bridge"]["pooled"][key],
            states["comparison"]["pooled"][key],
        )
        for key, label in SYSTEMS
    ]
    single = [
        (
            label,
            states["bridge"]["per_generator"][key]["baseline"],
            states["comparison"]["per_generator"][key]["baseline"],
        )
        for key, label in GENERATORS
        if key in used
    ]
    upper, bottom = panels(
        pooled, 0.0, ("(a) Bridge, by arm", "(b) Comparison, by arm")
    )
    lower, bottom = panels(
        single,
        bottom - 1.3,
        ("(c) Bridge, by generator", "(d) Comparison, by generator"),
    )
    n, n_single = sum(pooled[0][1].values()), sum(single[0][1].values())
    caption = (
        f"\\caption{{Evidence states of HotpotQA answers by arm (a, b), with {n} answers each from\n"
        f"{NUMBERS[len(used)]} generators, and by generator under dense top-5 (c, d), with "
        f"{n_single} answers each.\n"
        "State numbers follow Table~\\ref{tab:states}. State~1 does not occur, and the\n"
        "closed-book arm has no bar because it defines state~4.}"
    )
    return "\n".join(
        [
            "% RQ4: evidence states (Table~\\ref{tab:states}) of every HotpotQA answer.",
            "\\begin{figure*}[!tbp]",
            "\\centering",
            STYLE,
            *upper,
            *lower,
            *axis_title(bottom),
            *legend(bottom - 1.35),
            "\\end{tikzpicture}",
            caption,
            "\\label{fig:statedist}",
            "\\end{figure*}",
            "",
        ]
    )


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    output = Path(sys.argv[2])
    text = figure(report)
    if output.exists():
        old = output.read_text(encoding="utf-8").splitlines(keepends=True)
        text += "".join(line for line in old if line.startswith("%GEM5"))
    output.write_text(text, encoding="utf-8")
    print(f"figure -> {sys.argv[2]}")


if __name__ == "__main__":
    main()
