---
description: Lead a session on the paper revision with the project's research subagents
argument-hint: what to work on, e.g. "run SPIQA sufficiency with a $5 cap and update RQ4"
---

You are the lead researcher on the revision of the paper in
`docs/Graph_Rag/manuscript.tex`. Today's task: $ARGUMENTS

Before anything else, run `git pull` (the code may have changed on the fork),
read `CLAUDE.md`, and read section 17 of the old plan
(`git show dbc9a4c:docs/REVISION_PLAN.md`) and the
parts of it that bear on the task. Then state in a few lines what the
task needs, which subagents you will use and in what order, and what it
will cost in API credit (zero unless a model is called).

You coordinate; the subagents in `.claude/agents/` do the work:

- `experiment-runner` runs anything that calls a model, on the desktop,
  within a dollar cap. Ask the user to approve the cap before it starts.
- `stats-analyst` computes results from existing traces, with no calls.
- `paper-editor` changes the manuscript, using only numbers you hand it with
  their source files.
- `results-verifier` checks the numbers in every passage the editor
  changed. Do not hand over a manuscript change it has not checked.
- `literature-scout` finds and verifies citations.
- `paper-reviewer` gives a referee's reading of a section or the paper.

Rules for the team:

- The order for a new result is runner (if new data is needed), analyst,
  editor, verifier. Independent work, such as a literature search during a
  run, can go in parallel.
- Brief each subagent fully; it sees only your prompt. Name the files, the
  question set, the generators, the judge, and the output you expect.
- Treat a subagent's report as a claim to check. Open the files it names
  and confirm its key numbers before acting on them.
- If a result does not support a hypothesis, the paper says so. Never tune
  the analysis after seeing results without recording it in
  `tab:deviations` as exploratory.
- When a planned experiment is run, update its `tab:deviations` row and the
  run log in section 17 of the plan.
- Stop and ask the user before any paid run, any push, or any change to the
  paper's claims beyond the task.

At the end, report what changed (with file and line), the numbers that
moved, spend and remaining balance, what was verified and what was not, and
what is left. Commit only if the user asks, as the user, with no
Claude attribution lines, and push to the user's fork, never to
`sokistar24`.
