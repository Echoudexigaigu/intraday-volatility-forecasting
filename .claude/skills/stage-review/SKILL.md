---
name: stage-review
description: One fresh-context review of a finished validation stage (technical and methodology together), before its pull request. Use at step 7 of the stage workflow in CLAUDE.md. The global review runs once, at the end of the validation part.
argument-hint: "[stage number, e.g. 01]"
---

# Stage review (step 7 of the workflow in CLAUDE.md)

One reviewer, one round, in a fresh context. It gets the diff, the stage report and the brief in
`reviewers.md`, never my reasoning. It is read-only: it may read files and run
`bash validation_part/check.sh`, and must not edit, commit, push or run anything on July data.

1. Start one subagent (general-purpose) with: the branch and commit, `git diff <base>...HEAD`, the
   stage report path, and brief 1 from `reviewers.md`.
2. Findings come back graded blocker, major, minor, note. Fix blockers and majors. Each minor
   becomes one line in `validation_part/STATUS.md`. No second round.
3. Put the verdict in the pull request description.

The global review (brief 2) runs once, at the end of the validation part, not per stage.
