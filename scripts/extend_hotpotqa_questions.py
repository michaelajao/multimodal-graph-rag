"""Write further HotpotQA bridge questions drawn from the existing corpus.

The corpus was built from the first 600 validation questions, and the 100
bridge and 100 comparison questions evaluated so far are a seeded shuffle of
that pool. This script repeats the shuffle, checks that its first 100 bridge
and 100 comparison questions are exactly the stored ones, in order, and writes
the next ``--count`` bridge questions to a new file in the same format. It
reads the corpus and the stored question files and writes nothing else; in
particular it never rebuilds the corpus, which would change the file times the
index and graph caches are keyed on.

    python scripts/extend_hotpotqa_questions.py
    python scripts/extend_hotpotqa_questions.py --count 300 \
        --output data/questions/questions_hotpotqa_bridge_ext300.json

Every new question must name two gold articles that exist in the corpus with
the text the pool holds for them.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from multimodal_graph_rag.corpora.hotpotqa import (
    HF_CONFIG,
    HF_DATASET,
    Pool,
    collect_pool,
    shuffled_selection,
)
from multimodal_graph_rag.schemas import (
    QuestionRecord,
    load_questions,
    write_questions,
)

POOL = 600
SEED = 20260903
STORED = {"bridge": 100, "comparison": 100}
EXTRA_TYPE = "bridge"
DEFAULT_COUNT = 300


def check_stored_first(
    shuffled: dict[str, list[QuestionRecord]],
    stored: dict[str, Sequence[QuestionRecord]],
) -> None:
    """Fail unless each stored set is the head of its type's shuffled order."""
    for qtype, records in stored.items():
        head = shuffled[qtype][: len(records)]
        if [q.id for q in head] != [q.id for q in records]:
            raise ValueError(
                f"the shuffle does not reproduce the stored {qtype} ids in order; "
                "the pool or seed differs from the one the stored questions used"
            )
        if list(head) != list(records):
            raise ValueError(f"the stored {qtype} records differ from the regenerated")


def extension_questions(
    pool: Pool,
    stored: dict[str, Sequence[QuestionRecord]],
    *,
    seed: int,
    count: int,
    qtype: str = EXTRA_TYPE,
) -> list[QuestionRecord]:
    """The ``count`` questions of ``qtype`` after the stored ones in shuffled order."""
    shuffled = shuffled_selection(pool.candidates, seed)
    check_stored_first(shuffled, stored)
    start = len(stored[qtype])
    chosen = shuffled[qtype][start : start + count]
    if len(chosen) < count:
        raise ValueError(
            f"only {len(chosen)} unused {qtype} questions remain, {count} asked"
        )
    used = {q.id for records in stored.values() for q in records}
    if used & {q.id for q in chosen}:
        raise ValueError("an extension question is already in a stored set")
    return chosen


def check_gold_in_corpus(
    questions: Sequence[QuestionRecord], pool: Pool, corpus_dir: Path
) -> None:
    """Each question's gold files exist and hold the pool's paragraph text."""
    for question in questions:
        if len(question.gold_sources) != 2:
            raise ValueError(f"{question.id} has {len(question.gold_sources)} golds")
        for source in question.gold_sources:
            path = corpus_dir / source
            if not path.is_file():
                raise ValueError(f"{question.id}: {source} is not in {corpus_dir}")
            if path.read_text(encoding="utf-8") != pool.paragraphs[path.stem]:
                raise ValueError(f"{question.id}: {source} differs from the pool text")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT)
    parser.add_argument("--corpus-dir", default="hotpotqa_corpus")
    parser.add_argument("--questions-dir", default="data/questions")
    parser.add_argument("--pool", type=int, default=POOL)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--output",
        help="new question file (default: <questions-dir>/"
        "questions_hotpotqa_bridge_ext<count>.json)",
    )
    args = parser.parse_args()
    questions_dir = Path(args.questions_dir)
    output = Path(
        args.output or questions_dir / f"questions_hotpotqa_bridge_ext{args.count}.json"
    )
    if output.exists():
        raise SystemExit(f"{output} exists; give a new file name")
    stored = {
        qtype: load_questions(questions_dir / f"questions_hotpotqa_{qtype}.json")
        for qtype in STORED
    }
    for qtype, expected in STORED.items():
        if len(stored[qtype]) != expected:
            raise SystemExit(f"stored {qtype} file holds {len(stored[qtype])}")
    pool = collect_pool(args.pool)
    if pool.seen != args.pool:
        raise SystemExit(f"the dataset gave {pool.seen} questions, not {args.pool}")
    chosen = extension_questions(
        pool, stored, seed=args.seed, count=args.count, qtype=EXTRA_TYPE
    )
    check_gold_in_corpus(chosen, pool, Path(args.corpus_dir))
    digest = write_questions(
        chosen, output, source_file=f"{HF_DATASET}:{HF_CONFIG}:validation"
    )
    levels: dict[str, int] = {}
    for question in chosen:
        level = str(question.metadata.get("level", "unknown"))
        levels[level] = levels.get(level, 0) + 1
    print(
        f"stored 100 bridge and 100 comparison ids reproduced first and in order; "
        f"{len(chosen)} new {EXTRA_TYPE} questions, gold articles all in "
        f"{args.corpus_dir}, levels {levels}"
    )
    print(f"wrote {output} (sha256 {digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
