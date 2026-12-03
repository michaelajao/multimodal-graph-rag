"""Pooled analysis over questions, or arms, that were run in separate traces.

``rag pooled-analysis`` takes one question file and one trace per generator. A
later run on further questions, or of a further arm on the same questions, has
its own trace, so this script reads every trace given, groups the records by
generator, keeps the chosen systems, and runs the same comparison
(``multimodal_graph_rag.evaluation.pooled.compare``) on the union. The original
traces and question files are only read.

    python scripts/pooled_extension.py \
        --questions data/questions/questions_hotpotqa_bridge.json \
                    data/questions/questions_hotpotqa_bridge_ext300.json \
        --traces <old trace per generator> <new trace per generator> \
        --systems dense-top3 baseline +KGret --reference baseline \
        --split "+KGret=baseline" --output artifacts/runs/pooled_<new name>.json

Every system kept must have a record for every question, generator pair; a
record for the same question, system, and generator in two traces is an error,
and a generator has to appear in every trace group the same way (its name in
``model_versions``). The Holm correction covers the systems kept, so it is
narrower than the one in the report of the full original run.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from multimodal_graph_rag.errors import ConfigurationError
from multimodal_graph_rag.evaluation.answer_match import normalise_answer
from multimodal_graph_rag.evaluation.pooled import compare, load_outcomes
from multimodal_graph_rag.schemas import QuestionRecord, load_questions


def merge_questions(paths: Sequence[str | Path]) -> list[QuestionRecord]:
    """The questions of every file in order, which must not share an id."""
    merged: list[QuestionRecord] = []
    seen: set[str] = set()
    for path in paths:
        for question in load_questions(path):
            if question.id in seen:
                raise ConfigurationError(f"question {question.id} is in two files")
            seen.add(question.id)
            merged.append(question)
    return merged


def merge_traces(
    traces: Sequence[str | Path],
    question_ids: set[str],
    systems: Sequence[str],
    directory: Path,
) -> list[Path]:
    """One trace file per generator holding the chosen systems and questions."""
    rows_by_generator: dict[str, list[dict[str, Any]]] = defaultdict(list)
    keys: set[tuple[str, str, str]] = set()
    for trace in traces:
        with Path(trace).open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        for row in rows:
            if row["system"] not in systems or row["question_id"] not in question_ids:
                continue
            names = list(row["model_versions"])
            if len(names) != 1:
                raise ConfigurationError(f"{trace} holds a record of {names}")
            key = (names[0], row["system"], row["question_id"])
            if key in keys:
                raise ConfigurationError(
                    f"{key[1]} on question {key[2]} by {key[0]} is in two traces"
                )
            keys.add(key)
            rows_by_generator[names[0]].append(row)
    paths = []
    for generator, rows in sorted(rows_by_generator.items()):
        path = directory / f"trace_{generator}.jsonl"
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        paths.append(path)
    return paths


def pooled_report(
    question_files: Sequence[str | Path],
    traces: Sequence[str | Path],
    systems: Sequence[str],
    reference: str,
    *,
    splits: Sequence[tuple[str, str]] = (),
    iterations: int = 10_000,
    seed: int = 20261022,
) -> dict[str, Any]:
    questions = [
        q for q in merge_questions(question_files) if normalise_answer(q.answer)
    ]
    with tempfile.TemporaryDirectory() as scratch:
        merged = merge_traces(traces, {q.id for q in questions}, systems, Path(scratch))
        outcomes = load_outcomes(merged, questions)
    report = compare(
        outcomes, reference, splits=splits, iterations=iterations, seed=seed
    )
    report["question_files"] = [str(path) for path in question_files]
    report["systems_kept"] = list(systems)
    return report


def parse_splits(pairs: Sequence[str]) -> list[tuple[str, str]]:
    splits = []
    for pair in pairs:
        treatment, _, base = pair.partition("=")
        if not base:
            raise ConfigurationError(f"--split takes TREATMENT=REFERENCE, not {pair!r}")
        splits.append((treatment, base))
    return splits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--questions", nargs="+", required=True)
    parser.add_argument("--traces", nargs="+", required=True)
    parser.add_argument("--systems", nargs="+", required=True)
    parser.add_argument("--reference", default="baseline")
    parser.add_argument("--split", action="append", default=[])
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"{output} exists; give a new file name")
    report = pooled_report(
        args.questions,
        args.traces,
        args.systems,
        args.reference,
        splits=parse_splits(args.split),
        iterations=args.iterations,
        seed=args.seed,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(
        f"{report['n_questions']} questions x {len(report['generators'])} "
        f"generators, reference {args.reference}"
    )
    for system, entry in report["systems"].items():
        line = (
            f"  {system:<14} complete {entry['complete']:.2f}  judge {entry['acc']:.3f}"
        )
        difference = entry["differences"].get("acc")
        if difference:
            line += (
                f"  delta {difference['delta']:+.3f} "
                f"[{difference['lower']:+.3f}, {difference['upper']:+.3f}] "
                f"p {difference['p']:.4f}"
            )
        print(line)
    print(f"report -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
