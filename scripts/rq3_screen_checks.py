"""How the leakage screen behaves, and what its misses do to the RQ3 gain.

    python scripts/rq3_screen_checks.py artifacts/runs

Reads the question files, captions, SPIQA text, and figure-set traces (no model is
called) and writes ``rq3_screen_checks.json`` next to the traces. The screen matches
an answer string with its full stops and articles kept. This script counts what the
same screen flags once punctuation and articles are removed and matches fall on word
boundaries, and re-estimates the pixel gain without the primary items it then flags.
It also splits the flagged set by the kind of match, and counts how often two runs
of the same input get different verdicts. All of it was added after the results.
"""

import argparse
import json
from pathlib import Path
from typing import Any

from rq3_paper_clustered import QUESTIONS, build, trace_paths

from multimodal_graph_rag.evaluation.answer_match import contains_reference
from multimodal_graph_rag.evaluation.audits import corpus_text_for_image
from multimodal_graph_rag.evaluation.integrity import audit_answer_recoverability
from multimodal_graph_rag.evaluation.multimodal import (
    BASELINE,
    ORACLE_IMAGE,
    PIXELS,
    closed_book_recoverable,
    gain_difference,
    gains,
    restrict,
    text_recoverable,
    with_papers,
)
from multimodal_graph_rag.evaluation.posthoc import load_trace
from multimodal_graph_rag.evaluation.statistics import (
    cluster_bootstrap_delta,
    sign_flip_test,
)
from multimodal_graph_rag.schemas import load_questions

CORPUS = Path("spiqa_corpus")
CAPTIONS = Path("spiqa_images/captions.json")
AUTHOR_CAPTIONS = Path("spiqa_images/author_captions.json")


def gain(outcomes: Any, iterations: int, seed: int) -> dict[str, Any]:
    """Pixels minus text-only, resampled by paper, with an unadjusted p-value."""
    base = outcomes.values[BASELINE]["acc"]
    pixels = outcomes.values[PIXELS]["acc"]
    options = {"iterations": iterations, "seed": seed, "groups": outcomes.groups}
    estimate = cluster_bootstrap_delta(base, pixels, **options)
    return {
        "n": len(outcomes.questions),
        "baseline": float(base.mean()),
        "pixels": float(pixels.mean()),
        "delta": estimate.delta,
        "lower": estimate.lower,
        "upper": estimate.upper,
        "p_unadjusted": sign_flip_test(gains(outcomes), **options),
    }


def screen(questions: Any) -> dict[str, Any]:
    """Caption flags as stored, as the code gives them now, and on word boundaries."""
    captions = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (CAPTIONS, AUTHOR_CAPTIONS)
    ]
    stored, recomputed, exact, words = set(), set(), set(), set()
    for question in questions:
        texts = [str(channel.get(question.gold_sources[0], "")) for channel in captions]
        audits = [audit_answer_recoverability(question.answer, text) for text in texts]
        if question.leakage_status != "screened_unflagged":
            stored.add(question.id)
        if any(audit.needs_human_review for audit in audits):
            recomputed.add(question.id)
        if any(audit.exact_match for audit in audits):
            exact.add(question.id)
        if any(contains_reference(text, question.answer) for text in texts):
            words.add(question.id)
    if stored != recomputed:
        raise SystemExit("the stored caption flags are not reproduced by the screen")
    return {"stored": stored, "exact": exact, "words": words}


def repeated_inputs(runs: Path) -> dict[str, dict[str, int]]:
    """Pixel and oracle-image answers whose evidence and crop were the same."""
    counts = {}
    for name in ("screened", "flagged", "publaynet"):
        tally = {"pairs": 0, "verdict_differs": 0, "same_text": 0}
        for path in trace_paths(runs, name):
            arms: dict[str, dict[str, Any]] = {PIXELS: {}, ORACLE_IMAGE: {}}
            for record in load_trace(path):
                if record["system"] in arms:
                    arms[record["system"]][record["question_id"]] = record
            for question_id, first in arms[PIXELS].items():
                second = arms[ORACLE_IMAGE][question_id]
                if sent(first) != sent(second):
                    continue
                tally["pairs"] += 1
                tally["verdict_differs"] += (
                    first["metrics"]["acc"] != second["metrics"]["acc"]
                )
                tally["same_text"] += first["answer"] == second["answer"]
        counts[name] = tally
    return counts


def sent(record: dict[str, Any]) -> list[tuple[str, str]]:
    """The passages and the crop that reached the generator, in order."""
    return [
        (item["source"], item["content"] if item["modality"] == "text" else "")
        for item in record["evidence"]["items"]
        if item["modality"] == "text" or item["selection_reason"].endswith("(sent)")
    ]


def run(runs: Path, iterations: int, seed: int) -> None:
    everything = load_questions(QUESTIONS / "questions_spiqa_native.json")
    by_id = {question.id: question for question in everything}
    flags = screen(everything)
    data = build(runs, adjudicated=False)
    primary = with_papers(data["screened"], data["questions"]["screened"])
    flagged = with_papers(data["flagged"], data["questions"]["flagged"])
    missed = flags["words"] - flags["stored"]
    missed_primary = missed & set(primary.questions)
    in_text = text_recoverable(runs / "figure_integrity_spiqa_primary.csv")
    missed_text = {
        qid
        for qid in set(primary.questions) - in_text
        if contains_reference(
            corpus_text_for_image(CORPUS, by_id[qid].gold_sources[0]),
            by_id[qid].answer,
        )
    }
    screened = [q for q in primary.questions if q not in missed_primary]
    without_text = [q for q in screened if q not in in_text | missed_text]
    closed_book = closed_book_recoverable(primary)
    without_both = [q for q in without_text if q not in closed_book]
    numeric_only = flags["stored"] - flags["exact"]

    kept = restrict(primary, screened)
    moved = restrict(primary, missed_primary)
    report = {
        "iterations": iterations,
        "seed": seed,
        "pool": len(everything),
        "references_ending_in_full_stop": sum(
            q.answer.rstrip().endswith(".") for q in everything
        ),
        "flagged": len(flags["stored"]),
        "flagged_by_string": len(flags["stored"] & flags["exact"]),
        "flagged_by_numbers_only": len(numeric_only),
        "flagged_on_word_boundaries": len(flags["stored"] | flags["words"]),
        "missed": len(missed),
        "missed_in_primary": sorted(missed_primary),
        "missed_text_in_primary": sorted(missed_text),
        "gain_as_reported": gain(primary, iterations, seed),
        "gain_without_missed": gain(kept, iterations, seed),
        "gain_without_missed_or_text": gain(
            restrict(primary, without_text), iterations, seed
        ),
        "gain_without_missed_text_or_closed_book": gain(
            restrict(primary, without_both), iterations, seed
        ),
        "gain_flagged_by_string": gain(
            restrict(flagged, flags["stored"] & flags["exact"]), iterations, seed
        ),
        "gain_flagged_by_numbers_only": gain(
            restrict(flagged, numeric_only), iterations, seed
        ),
        "flagged_with_missed_minus_screened": gain_difference(
            [*gains(flagged), *gains(moved)],
            gains(kept),
            iterations=iterations,
            seed=seed,
            groups_first=[*flagged.groups, *moved.groups],
            groups_second=kept.groups,
        ),
        "same_input_pairs": repeated_inputs(runs),
    }
    path = runs / "rq3_screen_checks.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, help="the artifacts/runs directory")
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args()
    run(args.runs, args.iterations, args.seed)


if __name__ == "__main__":
    main()
