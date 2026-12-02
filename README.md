# Evidence Attribution in Graph-Augmented and Multimodal RAG

Controlled document question-answering experiments that separate retrieval
failure, incomplete evidence, evidence-use failure, non-gold support,
closed-book answers, and unsupported answers when a RAG pipeline is augmented
with a knowledge graph (at the generation stage, `+KG`, or the retrieval
stage, `+KGret`) or with retrieved figure crops (`+multimodal`, `+both`).

Everything runs through one installed command, `rag`, from one package,
`multimodal_graph_rag`. There is a single implementation of every provider
call, retriever, graph, judge, and artifact builder; failures stop a run
explicitly instead of being scored as zero.

## Repository layout

```text
src/multimodal_graph_rag/
  cli.py                 the `rag` command
  clients.py             provider registry, frozen pricing, ModelClient (all model calls)
  config.py              ExperimentConfig with a deterministic identity hash
  schemas.py             QuestionRecord, EvidenceBundle, RunRecord, question file I/O
  errors.py              explicit error types (provider, pricing, cache, evidence)
  corpora/               loaders, captioning/OCR, and the HotpotQA, SPIQA and
                         PubLayNet ingesters
  questions/             validators and the authoring protocols
  retrieval/             dense TextIndex, KnowledgeGraph, graph expansion,
                         CLIP image index, lexical/random controls, metrics
  pipelines/             systems under comparison, evidence-control arms,
                         and the evaluation runner
  evaluation/            judges and post-hoc judge passes, evidence states,
                         leakage screening, question review, triple judging,
                         pooled and multimodal analyses
  artifacts/             manifests, run selection, tables, figures
configs/                 experiment configs and the frozen pricing snapshots
data/questions/          released question sets
data/graphs/             extracted-triple caches (one per corpus)
docs/                    REVISION_PLAN.md (plan, decisions and run log), the
                         scripts that turn analysis reports into the paper's
                         table rows, and the architecture diagram
artifacts/spotcheck/     samples, offline labeller and scorers for the author
                         spot-check and the third-model audit
artifacts/runs/legacy/   the run files behind the first submission
artifacts/{tables,figures}/legacy/   tables and figures as first submitted
tests/                   offline test suite with a deterministic fake client
```

New runs write their traces, summaries and judgement files to
`artifacts/runs/`, which is not tracked. Superseded scripts, the runs
invalidated by the source-prefix bug and the first submission's report were
removed from the tree on 2026-12-02 and remain in the git history.

## Installation

The environment is conda-based (FAISS and Tesseract come from conda-forge;
the pip-installed package pins the versions used for the released runs).

```powershell
conda env create -f environment.yml
conda activate rag
Copy-Item .env.example .env      # add only the keys a run needs
rag --help
```

`environment.yml` is CPU-only and takes the whole numerical stack from
conda-forge so that FAISS, NumPy, Matplotlib, and PyTorch share one OpenMP
runtime. For a local judge, a local generator arm, or a document-image
retriever, use `environment-gpu.yml` instead. It is also conda-forge only and
pins `cuda-version=12.8`, which Blackwell cards (RTX 50-series, `sm_120`)
require and which the CUDA 12.4 build behind PyTorch 2.6 does not provide.

```powershell
conda env create -f environment-gpu.yml
conda activate rag-gpu
python -c "import torch; print(torch.cuda.get_device_name(0), torch.version.cuda)"
```

Provider keys are read from the environment (and `.env`) when a command that
needs them starts. Every model, generator, judge, and embedding alike, is
served through OpenRouter under one `OPENROUTER_API_KEY`. The open-weight
generators are pinned to one upstream provider each, so the served
quantisation cannot change between runs. The revision configs run five
generators (Llama 4 Scout, GPT-6 Luna, Gemma 4 31B, Gemini 3.8 Flash and
Qwen 3.8 Max); the registry in `clients.py` also keeps the first submission's
models so its runs can still be read. Prices are frozen per model in
`configs/pricing_2026-10-20.json`; `pricing_2026-09-03.json` is the snapshot
the first submission's runs cite.
`TESSERACT_CMD` points at the Tesseract binary if it is not on `PATH`. No key
is required to run the tests or a dry run.

## Published comparator (HippoRAG 2)

The `+HippoRAG` system compares our graph expansion with a published graph
retriever at the same candidate budget. HippoRAG brings its own model stack,
so it runs in a separate environment and never inside an evaluation:

```powershell
# comparators environment, once per corpus
pip install -e .[comparators]
python -m multimodal_graph_rag.retrieval.hipporag_index --corpus-dir hotpotqa_corpus --questions data/questions/questions_hotpotqa_bridge.json --output .cache/hipporag/hotpotqa/retrievals_hotpotqa_bridge.json --save-dir .cache/hipporag/hotpotqa/index

# main environment: retrieval-only check, then point a config at the file
rag comparator-ab --questions data/questions/questions_hotpotqa_bridge.json --retrievals .cache/hipporag/hotpotqa/retrievals_hotpotqa_bridge.json --corpus-dir hotpotqa_corpus --k 5
```

The indexer feeds HippoRAG the same chunks the dense baseline embeds and maps
every returned text back to its source file, so gold-provenance scoring works
unchanged. The retrievals file records the corpus fingerprint and question-set
digest it was built for and refuses a corpus that has changed. Set
`comparator_retrievals` in the config and add `+HippoRAG` to `systems`.

## Workflow

Every experiment is described by a JSON config (`configs/*.json`) naming the
corpus, question set, systems, generators, candidate budget, bridge depth,
vision mode, evidence controls, and the pricing snapshot. The config hash and
the question-file checksum are written into every summary row.

```powershell
# 1. Build a corpus from its public dataset
rag ingest --config configs/spiqa_cross_paper.json --papers 100

# 2. Author question sets (each protocol is one command; all items need manual review)
rag questions --protocol text  --config configs/publaynet_figures.json --corpus-dir publaynet_corpus --out data/questions/questions_publaynet_text.json --target 35
rag questions --protocol figure --config configs/publaynet_figures.json --image-dir publaynet_images --out data/questions/questions_publaynet_figures.json --target 35
rag questions --protocol caption-matched --config configs/spiqa_cross_paper.json --pixel-file data/questions/questions_spiqa_figures.json --image-dir spiqa_images --out data/questions/questions_spiqa_figures_caption.json
rag questions --protocol cross-paper --config configs/spiqa_cross_paper.json --corpus-dir spiqa_corpus --out data/questions/questions_spiqa_multihop_cross.json --target 50

# ...or convert SPIQA's own test-A QA, which needs no model and no keys
rag questions --protocol spiqa-native --gold-file data/questions/spiqa_gold_qa.json --image-dir spiqa_images --out data/questions/questions_spiqa_native.json --target 0
rag questions --protocol spiqa-native --gold-file data/questions/spiqa_gold_qa.json --image-dir spiqa_images --out data/questions/questions_spiqa_native_primary.json --target 150 --exclude-flagged
rag questions --protocol spiqa-native --gold-file data/questions/spiqa_gold_qa.json --image-dir spiqa_images --out data/questions/questions_spiqa_native_flagged.json --target 0 --only-flagged

# 3. Inspect the plan without spending credit, then run
rag evaluate --config configs/primary_revision.json --dry-run
rag evaluate --config configs/primary_revision.json --limit 5      # pilot
rag evaluate --config configs/primary_revision.json

# 4. Retrieval-only comparison of every passage arm (pre-specified primary outcome)
rag retrieval-ab --config configs/primary_revision.json

# 5. Judge passes over saved traces (resumable; each has a --dry-run)
rag judge-pass artifacts/runs/trace_<run>.jsonl --questions data/questions/questions_hotpotqa_bridge.json --pass sufficiency --judge gpt-6.1-sol
rag evidence-states artifacts/runs/trace_<run>.jsonl --questions data/questions/questions_hotpotqa_bridge.json --corpus-dir hotpotqa_corpus --output artifacts/runs/evidence_states.csv

# 6. The analyses behind the paper's tables
rag pooled-analysis <one trace per generator> --questions data/questions/questions_hotpotqa_bridge.json --split "+KGret=baseline" --output artifacts/runs/pooled_hotpotqa_bridge.json
rag holm-family artifacts/runs/pooled_hotpotqa_bridge.json artifacts/runs/pooled_hotpotqa_comparison.json
rag multimodal-analysis --help      # the RQ3 table and tests, from the figure-set traces
python docs/paper_tables.py artifacts/runs/pooled_hotpotqa_bridge.json artifacts/runs/pooled_hotpotqa_comparison.json
```

The figure sets ran from the `*_lean.json` configs, which keep a reduced set
of arms and judge accuracy only in the run; the configs without that suffix
hold the full design that was planned. `rag freeze-manifest`,
`rag validate-release` and `rag artifacts` build tables and figures from a
checksummed manifest or a directory scan; they produced the first submission's
tables from `artifacts/runs/legacy`.

Each evaluation writes three timestamped files that are never overwritten:
`summary_*.csv` (one row per system), `detail_*.csv` (one row per question),
and `trace_*.jsonl` (one `RunRecord` per question and system with the full
evidence bundle: ranked passages, graph-bridged passages, graph facts, scored
and sent images, and the raw judge calls). A provider failure aborts the run
after writing the completed rows as `detail_partial_*.csv`.

### Systems and evidence controls

| system                 | context supplied to the generator                                  |
|------------------------|--------------------------------------------------------------------|
| `dense-top3`           | dense top-3 passages                                               |
| `baseline`             | dense top-`k` passages (`k` is the candidate budget, 5)            |
| `bm25`                 | BM25 top-`k` over the same chunks                                  |
| `hybrid-rrf`           | dense and BM25 rankings fused by reciprocal rank, top-`k`          |
| `+KG`                  | dense top-3 plus graph facts restricted to those passages          |
| `+KGret`               | dense top-3 plus graph-expanded passages, same total budget        |
| `+lexical`             | dense top-3 plus chunks naming a question entity, no graph edges   |
| `+random`              | dense top-3 plus random chunks from unretrieved sources            |
| `+HippoRAG`            | HippoRAG 2 top-`k`, precomputed in its own environment             |
| `+multimodal`          | baseline passages plus a CLIP-retrieved crop (pixels or caption)   |
| `+both`                | `+multimodal` plus graph facts restricted to its passages          |
| `control:closed-book`  | no context                                                         |
| `control:shuffled`     | unrelated passages of matched length                               |
| `control:oracle`       | passages from every gold document                                  |
| `control:partial-gold` | passages from the first gold document only                         |
| `control:oracle-image` | baseline passages plus the gold crop in place of CLIP's            |

Controls are switched on per config through the `controls` list. Every
passage-only arm uses the same prompt and shows passages without any marker of
the arm that chose them, so the arms differ in retrieval alone. `dense-top3`
is the control for `+KG` (same passages, no facts); `baseline` (dense top-5)
is the reference for every five-passage arm.

Judges write a one-sentence justification and then the verdict on its own
line; the trace keeps the whole reply. Reasoning judges spend hidden tokens
against the same cap, so run a `--limit 5` pilot and check the judge cost per
call before a full run.

### Question sets and who wrote them

Authorship is recorded per question in `construction_method`, because it
determines what a result can be claimed to show.

| set                                           | n                   | authored by                                                                            |
|-----------------------------------------------|---------------------|----------------------------------------------------------------------------------------|
| `questions_spiqa_native`                      | 579 (447 unflagged) | SPIQA test-A: generated by Gemini 1.5 Pro and filtered by hand by the SPIQA authors    |
| `questions_spiqa_native_primary` / `_flagged` | 150 + 132           | the screened sample and every caption-flagged item of the set above                    |
| `questions_hotpotqa_bridge` / `_comparison`   | 100 + 100           | HotpotQA annotators (human questions and human supporting facts)                       |
| `questions_spiqa_multihop_cross`              | 50                  | DeepSeek, seeded from the triple store (`graph_seeded`)                                |
| `questions_publaynet_figures`                 | 35                  | Claude Haiku, pixel-only figure questions                                              |
| other PubLayNet and SPIQA sets                | 30–35 each          | DeepSeek (text) or Claude Haiku (figures); first submission only                       |

The SPIQA items carry the `spiqa_native_human` construction label and the
configs' `question_authorship` field says "human". Both predate the correction
above and are left unchanged because they are part of each run's identity
hash.

Two consequences follow. The graph-seeded cross-document set is an in-graph
mechanism test, not evidence that graph retrieval helps in general, because
its questions were built from entities the graph already contains. The
HotpotQA and SPIQA-native sets were written outside this project, so they
carry no such construction advantage.

`spiqa-native` conversion runs the leakage screen against both the pipeline
caption and the author caption and labels each item; it does not filter the
benchmark. It also reports how many questions name their own modality (40 of
579), which the model-authored protocols forbid — a real difference between
the sets rather than something to normalise away.

### Audits and statistics

```powershell
# Check every extracted triple against its source chunk (whole graph, no sampling)
rag graph-grounding data/graphs/triples_cache_spiqa_corpus.json --corpus-dir spiqa_corpus --corpus spiqa --collisions

rag audit-figures data/questions/questions_spiqa_figures.json spiqa_images/captions.json spiqa_corpus
rag paired-analysis artifacts/runs/detail_<run>.csv --treatment +KGret
rag clean-questions data/questions/questions_spiqa_text.json

# Model review of a model-authored set, model-judged triple precision, judge calibration
rag review-questions data/questions/questions_publaynet_figures.json --author claude-haiku --reviewer gpt-6.1-sol --corpus-dir publaynet_corpus --image-dir publaynet_images --output artifacts/runs/review_questions_publaynet_figures.jsonl --dry-run
rag judge-triples --dry-run
rag judge-calibration --questions data/questions/questions_hotpotqa_bridge.json --judge deepseek-v4-pro --output artifacts/runs/calibration_hotpotqa_bridge.jsonl --dry-run
```

The leakage screen labels a clean programmatic result `screened_unflagged`,
never "verified". `graph-grounding` reports grounding, not precision: it
shows that a triple's endpoints occur in the passage it claims to come from,
which makes a low rate strong evidence of extraction error, but it cannot tell
whether the relation is correct; `judge-triples` adds a model-judged
entailment label on a sample.

Results pooled over generators come from `rag pooled-analysis`: a
question-level cluster bootstrap for the intervals and a sign-flip permutation
test on per-question mean differences for the p-values, Holm-adjusted within a
family by `rag holm-family`. The five answers to one question are not treated
as independent. `rag paired-analysis` gives the paired bootstrap and exact
McNemar test for one generator's detail file.

Every run also scores answers against the reference with `em`, `f1`, and
`contains` alongside the judge verdict. `f1` follows the official HotpotQA
scorer, including its yes/no rule, and `contains` matches whole tokens. On
HotpotQA, where the reference is a short span, exact match and F1 are the
benchmark's own metrics and carry the graph claims, because they involve no
judge model.

## Provenance rules

- Every number in the paper is read from a file in `artifacts/runs/`: a
  trace, a judgements file, or an analysis report built from them.
- A trace is never overwritten. A stopped run is continued with `--resume`,
  and a judge pass resumes from its judgements file.
- The config hash, which includes the generator token cap, is written into
  every record, and a trace is only resumed under the config that wrote it.
- Prices are frozen in `configs/pricing_<date>.json`; a model without a
  frozen price cannot be charged and the capture date is written into every
  summary row.
- The graph-seeded SPIQA cross-paper set is labelled `graph_seeded` and is
  reported separately from the independently authored sets.

## Status of the revision

The runs for the revision are complete: the HotpotQA bridge and comparison
sets on five generators with every passage arm, the HippoRAG 2 comparator and
the control arms; the SPIQA cross-paper set on the same generators with the
dense baseline, `+KG` and `+KGret`; and the SPIQA and PubLayNet figure sets
on four generators. `docs/REVISION_PLAN.md` holds the plan, each
decision, and a dated log of every run with its cost (section 17); what was
planned and not carried out is listed there and in the paper's table of
deviations. The runs under `artifacts/runs/legacy/` belong to the first
submission and none of their results is reported in the revision.

The judges, the question review and the triple labels are model judgements.
They are checked by synthetic calibration, a second judge with an adjudicator
on disagreements, and a blind audit by a third model. An author spot-check of
the samples in `artifacts/spotcheck/`, with the audit model's labels shown as
proposals, is in progress. None of this is independent human annotation, and
the paper's limitations say so.

## Development

```powershell
ruff check .
ruff format --check .
pytest
```

The test suite runs offline against a deterministic fake client and a tiny
corpus; it exercises the full evaluation loop, caches, graph expansion,
manifests, tables, and figures without provider access.
