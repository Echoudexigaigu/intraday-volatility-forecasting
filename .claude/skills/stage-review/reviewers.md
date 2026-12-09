# Reviewer briefs

Give a reviewer exactly one brief, plus the diff command, the acceptance criteria and the stage
report. Every reviewer answers in this shape, and nothing else:

```
VERDICT: clean | findings
FINDINGS (most severe first):
- [blocker|major|minor|note] path:line - what is wrong - why it matters - suggested fix
```

Common rules: read-only; style, naming and formatting are out of scope; cite file and line; say
"clean" if you find nothing rather than inventing findings; if you could not check something,
say so instead of assuming it is fine.

## 1. Technical review

Does it work, is it tested, is it reproducible?

- Run `bash validation_part/check.sh` and report its result. A check that did not run has failed.
- Does each acceptance criterion hold when you verify it yourself, not by reading the report?
- Do the tests test the behaviour they claim to, or would they pass with the behaviour broken?
  Pick two tests and reason about a mutation that they would miss.
- Can every number in the report be regenerated from the repository with a stated command?
- Hard-coded paths, secrets, large files, dead code, behaviour that depends on the machine.

## 2. Methodology review

Could any number, test or protocol be wrong or optimistic?

- Information leakage: is anything fitted, selected, scaled, imputed or tuned on data that a
  validation or test period also contributes to? Does any decision use July?
- Is the H-minute gap, the expanding window and the one-month scoring period applied exactly as
  PDF section 6 describes? Are overlapping windows treated as dependent observations?
- Are conclusions supported by the evidence shown, with the limits stated?
- Reproducibility reporting: seeds, versions, data build, commit that produced each number.

## 3. Global review

Is this the right work, done the simplest way, without trampling anyone?

- Does it serve the validation part of the PDF (section 6) and nothing that belongs to another
  owner? Is there a simpler way to meet the same criteria?
- Classmates' files: run `git diff --name-status validation...HEAD`. Any line that is not an
  `A` (added) is a finding unless the report justifies it as the smallest possible edit.
- Reuse: does new code duplicate something that already exists in `src/`, `scripts/` or `tests/`?
- Are the decision log, experiment log, proposals and `STATUS.md` consistent with the report?
