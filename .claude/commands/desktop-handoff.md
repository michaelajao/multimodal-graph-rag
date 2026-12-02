---
description: Pick up on the desktop after the 2026-12-02 repository cleanup
argument-hint: optional, which task to start with (e.g. "F1 rescore only")
---

You are continuing the revision of the paper on the desktop, after a cleanup
of the repository that was done on the laptop on 2026-12-02. Read
`.claude/CLAUDE.md` first; its rules on paid runs, git and the manuscript are
binding. If an argument was given, start there: $ARGUMENTS

## What changed in the repository

The tree was cut down to what the reported runs use. Nothing was rewritten in
the history, so every removed file can be read with `git show <commit>:<path>`.

- `docs/REVISION_PLAN.md` is gone from the tree. The plan and the dated run
  log (section 17, including which config wrote each trace and what each run
  cost) are at `git show dbc9a4c:docs/REVISION_PLAN.md`. Do not recreate the
  file unless the user asks. There is no run log to append to, so the report
  you give the user is the record of anything you run.
- `CLAUDE.md` moved to `.claude/CLAUDE.md`.
- The two analysis scripts moved and were renamed:
  `docs/paper_tables.py` is now `scripts/hotpotqa_table_rows.py`, and
  `docs/figure_faithfulness_summary.py` is now
  `scripts/figure_set_judge_summary.py`. Their logic is unchanged, but they
  were only checked for starting up on the laptop, which has no traces.
- `tests/` was removed, so `ruff check .` and `ruff format --check .` are the
  only checks. Nothing guards against the manuscript being tracked any more:
  run `git status` before every commit and never stage `docs/Graph_Rag/`.
- Removed as first-submission or planning material: `archive/`, `protocols/`,
  `artifacts/{runs,tables,figures}/legacy`, the old pricing snapshots, the
  cost-model scripts, the six full-design figure-set configs, the question
  sets the revision did not run, the DocBank and DocLayNet ingesters, and the
  environment files (the conda command is in the README).
- Removed from `artifacts/spotcheck/`: the `fable/` folder (the Claude
  Fable 5.2 audit, including `fable_summary.json`, which the paper's audit
  numbers were read from), the labeller page, and the folder's README. They
  are at commit `dbc9a4c`. The sample sheets and `score_labels.py` remain.

## First, check the pull did no harm

Do these before any other work and report what you find.

1. `git status` and `git log --oneline -3`. The branch is
   `consolidate-pipeline`; on this machine the fork is the remote
   `michaelajao` and `origin` is the upstream repository, which is never
   pushed to.
2. Confirm that the untracked work survived: the traces and judgements files
   in `artifacts/runs/`, the manuscript in `docs/Graph_Rag/`, the corpora
   (`hotpotqa_corpus/`, `spiqa_corpus/`, `publaynet_corpus/`), the image
   folders, and `.cache/hipporag/`.
3. Run `rag --help` with the env's `rag.exe`, then `ruff check .` and
   `ruff format --check .`.
4. Run `python scripts/hotpotqa_table_rows.py` and
   `python scripts/figure_set_judge_summary.py` with no arguments; each should
   print its usage.

## Work that is left

None of it needs a paid call. Ask the user before anything that would make
one.

1. **Sync the manuscript.** The copy in `docs/Graph_Rag/` is behind the
   Overleaf project, which is where the paper has been edited since late
   November (new overview figure, redesigned figures, float placement,
   citations, red text for the author check). Ask the user to bring the
   Overleaf sources down, or to confirm that edits should be made on Overleaf,
   before any manuscript edit here.
2. **Rescore HotpotQA F1.** Commit `7611afe` made `token_f1` follow the
   official HotpotQA yes/no rule. The analyses rescore every stored answer, so
   rerunning them picks it up. Copy the existing
   `artifacts/runs/pooled_hotpotqa_bridge.json` and
   `pooled_hotpotqa_comparison.json` to a backup folder, then rerun
   `rag pooled-analysis` on the five bridge traces and the five comparison
   traces with the same `--split` pairs and default seed as before (the
   docstring of `scripts/hotpotqa_table_rows.py` gives the command), then
   `rag holm-family` on the two reports, then the table script. Expect the
   bridge F1 to be unchanged and the comparison F1 to move (34 of its 100
   references are a bare yes or no). Compare old and new reports and list
   every number that changed; if anything other than F1 moved, stop and say
   so. Then update the F1 numbers in the paper and have the results-verifier
   check them.
3. **Redraw two figures in matplotlib** from the files in `artifacts/runs/`:
   the access-and-use decomposition and the RQ1 plot. Follow the figure style
   already used in the paper.
4. **Paper text that the cleanup made wrong or left open.**
   - Data Availability says the research questions and planned measures "are
     recorded in the repository's revision plan". That file is no longer in
     the tree. It also gives the upstream repository's address, not the fork.
     Ask the user how both should read.
   - The author spot-check is unfinished (50 of 557 items labelled, in
     `artifacts/spotcheck/spotcheck_results.json` on the laptop), and the
     labeller was removed. Ask the user whether the check continues. If it
     does, the labeller has to be restored from `dbc9a4c`; if not, the
     author-supervision section, its row in the deviations table and the AI
     declaration need rewording. Its Wilson interval is still to be filled.
   - The user still has to confirm the reason given in one row of the
     deviations table.

## When you stop

Report what ran, what changed in the paper, and what is still open. Commit
only when the user asks, as the user, with no attribution lines, and push to
`michaelajao` only.
