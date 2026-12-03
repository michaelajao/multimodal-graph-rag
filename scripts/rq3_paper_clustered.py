"""The RQ3 contrasts with papers as the resampling unit, and the gold-crop split.

    python scripts/rq3_paper_clustered.py artifacts/runs

Reads the existing figure-set traces (no model is called) and writes two new
files next to them. ``multimodal_rq3_paper_clustered.json`` holds, for the
primary and the adjudicated verdicts, the whole RQ3 analysis resampled by
question (it reproduces ``multimodal_rq3.json`` and
``multimodal_rq3_adjudicated.json``) and resampled by paper, since SPIQA
questions written on one paper share its text and figures.
``multimodal_rq3_gold_split.json`` holds the pixels-minus-text-only gain on the
questions whose top crop was gold and on the rest, for the screened and the
flagged sets, with paired intervals from both resamplings.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from multimodal_graph_rag.evaluation.multimodal import (
    PIXELS,
    analyse,
    apply_adjudication,
    gold_sent,
    gold_sent_gain,
    merge_caption_arms,
    text_recoverable,
    with_papers,
)
from multimodal_graph_rag.evaluation.pooled import load_outcomes
from multimodal_graph_rag.schemas import load_questions

QUESTIONS = Path("data/questions")
INTEGRITY = "figure_integrity_spiqa_primary.csv"
STEMS = {
    "screened": "questions_spiqa_native_primary",
    "captions": "questions_spiqa_native_primary_captions",
    "flagged": "questions_spiqa_native_flagged",
    "publaynet": "questions_publaynet_figures",
}
STAMPS = {
    "screened": {
        "llama4-scout": "20261103_195807",
        "gpt-6-luna": "20261103_195822",
        "gemma-4-31b": "20261103_195837",
        "gemini-3.8-flash": "20261103_195852",
    },
    "captions": {
        "llama4-scout": "20261104_010230",
        "gpt-6-luna": "20261104_010245",
        "gemma-4-31b": "20261104_010300",
        "gemini-3.8-flash": "20261104_010315",
    },
    "flagged": {
        "llama4-scout": "20261103_222849",
        "gpt-6-luna": "20261103_222901",
        "gemma-4-31b": "20261103_224510",
        "gemini-3.8-flash": "20261103_222916",
    },
    "publaynet": {
        "llama4-scout": "20261104_010239",
        "gpt-6-luna": "20261104_010254",
        "gemma-4-31b": "20261104_010309",
        "gemini-3.8-flash": "20261104_010325",
    },
}
QUESTION_FILES = {
    "screened": "questions_spiqa_native_primary.json",
    "flagged": "questions_spiqa_native_flagged.json",
    "publaynet": "questions_publaynet_figures.json",
}


def trace_paths(runs: Path, name: str) -> list[Path]:
    stem = STEMS[name]
    # Alphabetical by file name, the order the original analysis read them in.
    paths = sorted(
        runs / f"trace_{stem}_{generator}_{stamp}.jsonl"
        for generator, stamp in STAMPS[name].items()
    )
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise SystemExit(f"missing traces: {missing}")
    return paths


def build(runs: Path, adjudicated: bool) -> dict[str, Any]:
    """Outcomes and what each set's top crop was, as the CLI analysis builds them."""
    questions = {
        name: load_questions(QUESTIONS / file) for name, file in QUESTION_FILES.items()
    }
    traces = {name: trace_paths(runs, name) for name in STAMPS}
    pixels = load_outcomes(traces["screened"], questions["screened"])
    captions = load_outcomes(traces["captions"], questions["screened"])
    flagged = load_outcomes(traces["flagged"], questions["flagged"])
    obscure = load_outcomes(traces["publaynet"], questions["publaynet"])
    if adjudicated:
        for outcomes, names in (
            (pixels, "screened"),
            (captions, "captions"),
            (flagged, "flagged"),
            (obscure, "publaynet"),
        ):
            apply_adjudication(outcomes, traces[names])
    return {
        "questions": questions,
        "flagged": flagged,
        "screened": merge_caption_arms(pixels, captions),
        "obscure": obscure,
        "sent": {
            "flagged": gold_sent(traces["flagged"], questions["flagged"], PIXELS),
            "screened": gold_sent(traces["screened"], questions["screened"], PIXELS),
            "publaynet": gold_sent(traces["publaynet"], questions["publaynet"], PIXELS),
        },
    }


def run(runs: Path, iterations: int, seed: int) -> None:
    clustered: dict[str, Any] = {"iterations": iterations, "seed": seed}
    split: dict[str, Any] = {"iterations": iterations, "seed": seed}
    recoverable = text_recoverable(runs / INTEGRITY)
    existing = {
        "primary": runs / "multimodal_rq3.json",
        "adjudicated": runs / "multimodal_rq3_adjudicated.json",
    }
    for variant, path in existing.items():
        data = build(runs, adjudicated=variant == "adjudicated")
        questions, sent = data["questions"], data["sent"]
        by_question = {
            "flagged": data["flagged"],
            "screened": data["screened"],
            "obscure": data["obscure"],
        }
        by_paper = {
            "flagged": with_papers(data["flagged"], questions["flagged"]),
            "screened": with_papers(data["screened"], questions["screened"]),
            "obscure": with_papers(data["obscure"], questions["publaynet"]),
        }
        reports = {}
        for label, outcomes in (
            ("question_clustered", by_question),
            ("paper_clustered", by_paper),
        ):
            reports[label] = analyse(
                **outcomes,
                recoverable_from_text=recoverable,
                flagged_sent=sent["flagged"],
                screened_sent=sent["screened"],
                obscure_sent=sent["publaynet"],
                iterations=iterations,
                seed=seed,
            )
        reproduced = json.loads(json.dumps(reports["question_clustered"])) == (
            json.loads(path.read_text(encoding="utf-8"))
        )
        clustered[variant] = {**reports, "question_clustered_matches_file": reproduced}
        print(
            f"{variant}: question-clustered analysis reproduces {path.name}: {reproduced}"
        )
        for name, test in reports["paper_clustered"]["family"].items():
            plain = reports["question_clustered"]["family"][name]
            print(
                f"  {name:<32} question {plain['delta']:+.3f} "
                f"[{plain['lower']:+.3f}, {plain['upper']:+.3f}] p {plain['p']:.4f}"
                f" | paper [{test['lower']:+.3f}, {test['upper']:+.3f}]"
                f" p {test['p']:.4f} Holm {test['p_holm']:.4f}"
            )
        split[variant] = {
            "screened": gold_sent_gain(
                by_paper["screened"], sent["screened"], iterations=iterations, seed=seed
            ),
            "flagged": gold_sent_gain(
                by_paper["flagged"], sent["flagged"], iterations=iterations, seed=seed
            ),
        }
        for name, entry in split[variant]["screened"].items():
            if isinstance(entry, dict) and "n" in entry:
                gain = entry["question_clustered"]
                print(
                    f"  screened {name} n={entry['n']} gain {gain['delta']:+.3f} "
                    f"[{gain['lower']:+.3f}, {gain['upper']:+.3f}]"
                )
    for name, document in (
        ("multimodal_rq3_paper_clustered.json", clustered),
        ("multimodal_rq3_gold_split.json", split),
    ):
        (runs / name).write_text(json.dumps(document, indent=1), encoding="utf-8")
        print(f"wrote {runs / name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, help="the artifacts/runs directory")
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args()
    run(args.runs, args.iterations, args.seed)


if __name__ == "__main__":
    main()
