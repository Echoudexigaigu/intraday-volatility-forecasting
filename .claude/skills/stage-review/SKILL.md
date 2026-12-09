---
name: stage-review
description: Review a finished validation stage in fresh contexts (technical, methodology, global) before its pull request. Use at step 7 of the stage workflow in CLAUDE.md, with the stage branch checked out and its report written.
argument-hint: "[stage number, e.g. 00]"
---

# Stage review (step 7 of the workflow in CLAUDE.md)

Reviewers must not inherit the author's reasoning. They get the diff, the acceptance criteria and
the stage report, and nothing else. A reviewer that has seen how the work was done tends to agree
with it.

## Inputs to hand to each reviewer

1. The diff command, so the reviewer reads it itself: `git diff validation...HEAD` (the stage
   branch against `validation`), plus `git diff --name-status validation...HEAD`.
2. The acceptance criteria: section 1 of `validation_part/reports/NN-<slug>.md`.
3. The stage report: that whole file, minus any reasoning that is not already written in it.
4. The reviewer brief from `reviewers.md` in this folder (one of three).

Do not paste the conversation, your plan, or your opinion of the work. Tell each reviewer it is
read-only: it may read files and run `bash validation_part/check.sh`, and must not edit, commit,
push or run anything on July data.

## Procedure

1. Start the three reviews in parallel, each in a fresh subagent (Agent tool, general-purpose).
2. Collect findings. Each has a grade: **blocker** (wrong or unreproducible result, or the
   stage cannot be used), **major** (will cause trouble later), **minor**, **note**. Each names
   file and line and gives the fix. Style is not reviewed.
3. Fix every blocker and major in new commits on the stage branch. Never weaken, skip or edit a
   test to make a finding disappear. Put minors in `validation_part/STATUS.md`.
4. Re-run only the reviews that were not clean, again in fresh contexts. Count rounds.
5. After three rounds, stop and ask the user.
6. Record the verdict of each review (clean, or what it found and how it was resolved) in section
   5 of the stage report and in the pull request description.

Reviewer briefs: see `reviewers.md`.
