"""Smaller numbers the revised paper reports, derived from stored reports and traces.

    python scripts/revision_derived_checks.py artifacts/runs

No model is called. Three files are written next to the inputs:

``ppr_completeness_mcnemar.json``
    Exact McNemar tests of +PPR against dense top-5 and +KGret on gold
    completeness, from the per-question outcomes in
    ``ppr_completeness_hotpotqa.json`` (written by ``ppr_completeness.py``).
``image_scope_chance.json``
    How often a random ranking would put the gold crop first, over every crop
    and within the question's paper, from ``image_scope_retrieval.json``.
``multimodal_rq3_paper_clustered_extra.json``
    The RQ3 contrasts outside the Holm family (oracle image against text-only
    and against the oracle caption, and the flagged-set caption arm), with
    questions and with papers as the resampling unit. The question-level
    numbers reproduce ``multimodal_rq3_flagged_captions.json``, which is
    checked before anything is written.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

from multimodal_graph_rag.evaluation.multimodal import (
    BASELINE,
    CAPTIONS,
    ORACLE_CAPTION,
    ORACLE_IMAGE,
    merge_caption_arms,
    with_papers,
)
from multimodal_graph_rag.evaluation.pooled import Outcomes, compare, load_outcomes
from multimodal_graph_rag.evaluation.statistics import mcnemar_exact
from multimodal_graph_rag.schemas import QuestionRecord, load_questions

QUESTIONS = Path("data/questions")
SEED = 20261022
ITERATIONS = 10_000
TRACES = {
    "screened": "questions_spiqa_native_primary",
    "screened_captions": "questions_spiqa_native_primary_captions",
    "flagged": "questions_spiqa_native_flagged",
    "flagged_captions": "questions_spiqa_native_flagged_captions",
}
STAMPS = {
    "screened": {
        "llama4-scout": "20261103_195807",
        "gpt-6-luna": "20261103_195822",
        "gemma-4-31b": "20261103_195837",
        "gemini-3.8-flash": "20261103_195852",
    },
    "screened_captions": {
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
    "flagged_captions": {
        "llama4-scout": "20261118_232013",
        "gpt-6-luna": "20261118_232029",
        "gemma-4-31b": "20261118_232044",
        "gemini-3.8-flash": "20261118_232100",
    },
}


def ppr_tests(runs: Path) -> dict[str, Any]:
    ppr = json.loads((runs / "ppr_completeness_hotpotqa.json").read_text("utf-8"))
    result: dict[str, Any] = {
        "source": "ppr_completeness_hotpotqa.json",
        "test": "exact McNemar",
    }
    for name in ("bridge", "comparison"):
        outcomes = ppr[name]["outcomes"]
        complete = {
            arm: [int(o[arm]["complete"]) for o in outcomes]
            for arm in ("dense-top5", "+KGret", "+PPR", "+PPR-only-top5")
        }
        totals = {arm: sum(values) for arm, values in complete.items()}
        for arm, total in totals.items():
            if total != ppr[name]["summary"][arm]["complete"]:
                raise SystemExit(f"{name} {arm}: outcomes disagree with the summary")
        result[name] = {
            "n": len(outcomes),
            "complete": totals,
            "+PPR_vs_dense-top5": mcnemar_exact(
                complete["dense-top5"], complete["+PPR"]
            ),
            "+PPR_vs_+KGret": mcnemar_exact(complete["+KGret"], complete["+PPR"]),
        }
    return result


def crop_chance(runs: Path) -> dict[str, Any]:
    scope = json.loads((runs / "image_scope_retrieval.json").read_text("utf-8"))
    result: dict[str, Any] = {"source": "image_scope_retrieval.json"}
    for name in ("screened", "flagged"):
        rows = scope[name]["per_question"]
        result[name] = {
            "questions": len(rows),
            "expected_top1_random_within_paper": sum(
                1 / r["paper_crops"] for r in rows
            ),
            "expected_top1_random_global": len(rows) / scope[name]["crops_in_index"],
            "observed_top1_within_paper": sum(r["paper_rank"] == 1 for r in rows),
            "observed_top1_global": sum(r["global_rank"] == 1 for r in rows),
        }
    return result


def outcomes_for(
    runs: Path, pixel_run: str, caption_run: str, file: str
) -> tuple[Outcomes, list[QuestionRecord]]:
    questions = load_questions(QUESTIONS / file)

    def paths(run: str) -> list[Path]:
        return sorted(
            runs / f"trace_{TRACES[run]}_{generator}_{stamp}.jsonl"
            for generator, stamp in STAMPS[run].items()
        )

    pixels = load_outcomes(paths(pixel_run), questions)
    captions = load_outcomes(paths(caption_run), questions)
    return merge_caption_arms(pixels, captions), questions


def contrasts(outcomes: Outcomes) -> dict[str, Any]:
    against_text = compare(outcomes, BASELINE, iterations=ITERATIONS, seed=SEED)
    against_caption = compare(
        outcomes, ORACLE_CAPTION, iterations=ITERATIONS, seed=SEED
    )

    def pick(report: dict[str, Any], system: str) -> dict[str, Any]:
        entry = dict(report["systems"][system]["differences"]["acc"])
        entry.pop("p_holm", None)
        return entry

    return {
        "captions_minus_text_only": pick(against_text, CAPTIONS),
        "oracle_image_minus_text_only": pick(against_text, ORACLE_IMAGE),
        "oracle_caption_minus_text_only": pick(against_text, ORACLE_CAPTION),
        "oracle_image_minus_oracle_caption": pick(against_caption, ORACLE_IMAGE),
    }


def rq3_extra(runs: Path) -> dict[str, Any]:
    stored = json.loads(
        (runs / "multimodal_rq3_flagged_captions.json").read_text("utf-8")
    )
    result: dict[str, Any] = {
        "note": "Outside the RQ3 Holm family; p values unadjusted; primary verdicts.",
        "iterations": ITERATIONS,
        "seed": SEED,
    }
    for name, pixel_run, caption_run, file in (
        (
            "flagged",
            "flagged",
            "flagged_captions",
            "questions_spiqa_native_flagged.json",
        ),
        (
            "screened",
            "screened",
            "screened_captions",
            "questions_spiqa_native_primary.json",
        ),
    ):
        outcomes, questions = outcomes_for(runs, pixel_run, caption_run, file)
        by_question = contrasts(outcomes)
        by_paper = contrasts(with_papers(outcomes, questions))
        result[name] = {
            "papers": len(set(with_papers(outcomes, questions).groups or ())),
            "question_clustered": by_question,
            "paper_clustered": by_paper,
        }
    checks = (
        (stored["tests"], result["flagged"]["question_clustered"]),
        (stored["screened_reference"], result["screened"]["question_clustered"]),
    )
    for reference, computed in checks:
        for test, values in reference.items():
            if test not in computed:
                continue
            for key in ("delta", "lower", "upper"):
                if not math.isclose(values[key], computed[test][key], abs_tol=1e-12):
                    raise SystemExit(f"{test} {key} does not reproduce the stored file")
            if "p_unadjusted" in values and not math.isclose(
                values["p_unadjusted"], computed[test]["p"], abs_tol=1e-12
            ):
                raise SystemExit(f"{test} p does not reproduce the stored file")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, help="the artifacts/runs directory")
    args = parser.parse_args()
    for name, document in (
        ("ppr_completeness_mcnemar.json", ppr_tests(args.runs)),
        ("image_scope_chance.json", crop_chance(args.runs)),
        ("multimodal_rq3_paper_clustered_extra.json", rq3_extra(args.runs)),
    ):
        (args.runs / name).write_text(json.dumps(document, indent=1), encoding="utf-8")
        print(f"wrote {args.runs / name}")


if __name__ == "__main__":
    main()
