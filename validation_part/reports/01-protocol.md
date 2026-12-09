# Stage 01: one validation protocol

**Done.** `validation_part/protocol.py` is the single implementation of `intraday_project.pdf` §6. It
imports the team's `expanding_window_folds` and `temporal_inner` (no classmate file edited) and adds
the folds, the purge, one inner split, a July guard, an `audit`, coverage flags and a fold
fingerprint. The preprocessing build was regenerated (14 s; 873,210 scheduled minutes, 800,586
trades). `verify_protocol.py` runs the protocol on it and writes the tables below.

**Results.** On the real build, for H = 5, 15, 30: 0 label windows leave their session or skip a
minute, 0 audit problems, folds identical on two runs, and at least 17.5 h from the last training
label to the first scored origin. `check.sh`: lint clean, 323 tests pass without data. The tests
cover the guarded numbers only: folds and gap (continuous and session grids), no overlap, no July
row, identical folds across runs, inner split blind to the validation month.

**Decisions** (`DECISIONS.md`). Purge `t + H < start`, the team's rule (D-009); on session-only
origins it removes no row, since the overnight break already exceeds H. No embargo, because all
training precedes scoring (D-014; skfolio docs). Inner split: the last 20 % of the training days,
the rule the models already use, one cut per fold shared by all assets (D-012); the calendar-month
rule is feature selection's, and becomes proposals F1 and M3. Evidence is coverage in fold 1 only:
the month rule holds out 88k rows and trains on 60k, and leaves late starters no inner training rows
(Cawley and Talbot 2010: select inside the training sample). It does not show which rule tunes
better. An asset is scored with at least 30 training rows; `thin` (under 5 scored days) and
`short_history` (under 20 training days) only report (D-011).

**Limits.** Thresholds are conventions. Overlapping windows are dependent, so row counts are not
effective sample sizes. The inner cut depends on the label rule (P4). Fingerprints are valid for
pandas 3.1.2; the build id is random, so compare row counts. The build parses July but analysis code
never loads it. Mutation tests M14 to M72 were not re-run. Feature causality is not tested here.

## Fold table (strict labels, development rows only)

Full tables: [folds](01-protocol-folds.csv), [support per asset](01-protocol-support.csv),
[inner split](01-protocol-inner.csv). "Short" counts assets under 20 training days, COIN included in
folds 1 and 2 (no training rows there).

| Fold | H | Training period | Validation period | Training rows | Assets | Scored rows | Assets scored | Thin | Short |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 2021-01-04 to 02-26 | March | 159,158 | 16 | 118,428 | 16 | 0 | 6 |
| 2 | 5 | to 03-31 | April | 277,586 | 16 | 109,764 | 17 | 0 | 1 |
| 3 | 5 | to 04-30 | May | 387,350 | 17 | 108,590 | 17 | 0 | 1 |
| 4 | 5 | to 05-28 | June | 495,940 | 17 | 114,852 | 17 | 0 | 0 |
| 1 | 15 | to 02-26 | March | 148,022 | 16 | 108,601 | 16 | 1 | 6 |
| 2 | 15 | to 03-31 | April | 256,623 | 16 | 99,235 | 17 | 1 | 2 |
| 3 | 15 | to 04-30 | May | 355,858 | 17 | 99,735 | 17 | 1 | 2 |
| 4 | 15 | to 05-28 | June | 455,593 | 17 | 104,143 | 17 | 0 | 1 |
| 1 | 30 | to 02-26 | March | 137,501 | 15 | 99,315 | 16 | 0 | 7 |
| 2 | 30 | to 03-31 | April | 236,816 | 16 | 90,218 | 16 | 1 | 3 |
| 3 | 30 | to 04-30 | May | 327,034 | 17 | 91,140 | 16 | 1 | 3 |
| 4 | 30 | to 05-28 | June | 418,174 | 17 | 94,370 | 17 | 1 | 2 |
| Final | all | January to June | July 2021 | not computed: the final split is locked | | | | | |

Coverage: COIN starts 2021-04-14, so it has no training row in folds 1 and 2 and its April rows
(4,624 at H = 15) are scored by nobody. ABR, ASML, NFLX, TGP and UBS start 2021-02-01 (19 February
sessions in fold 1, one under the 20-day threshold). TGP is `thin` at H = 15 and never scored at
H = 30 (0 or 1 training rows per fold). In July, from `START_HERE.md` (a July count I did not
redo), TGP has no label at H = 30 and USX has 12.

## Why TGP (and USX, ASML, ABR, UBS) have few labels

Question: are targets dropped whenever a minute without trades falls in the window? **Yes.** In
`make_targets` a minute with no trade has no price, so its return and the next one are missing, and a
window needs H consecutive returns. On development rows the strict label `rv_fwd_H` exists if and
only if the origin and each of the next H minutes has a trade, for all 17 assets and H = 5, 15, 30
(`label_coverage.py`, `01-label-coverage.csv`). Share of minutes carrying a label at H = 30:

| Asset | Minutes with a trade | Strict (the build) | Carry-forward of the build | Last-trade carry, no quote condition (not in the build) |
|---|---:|---:|---:|---:|
| TGP | 0.381 | 0.000 | 0.002 | 0.329 |
| USX | 0.543 | 0.008 | 0.018 | 0.479 |
| ASML | 0.880 | 0.230 | 0.739 | 0.805 |
| ABR | 0.935 | 0.288 | 0.631 | 0.858 |
| UBS | 0.944 | 0.339 | 0.840 | 0.868 |
| TSLA | 1.000 | 0.923 | 0.923 | 0.923 |

TGP's longest run of consecutive trade minutes per session has a median of 11 and a 90th percentile
of 22; only 3 of 105 development sessions reach 31. The build's carry-forward does not help because
it fills a quiet minute only if bid and ask are both observed in it, true for 20 % of TGP's quiet
minutes (33 % of USX's).

What the PDF says: §2 defines the return from "the trade price at minute t" without saying what
that price is when a minute has no trade; §3 item 7 removes targets crossing the close or a
"nontrading interval" without defining the term. So the strict rule is one reading of the PDF
(`START_HERE.md` calls it the original definition), and the PDF does not settle it. Two
consequences: the sparse assets enter with few rows, and a label exists only if trades occur in the
next H minutes, which a forecaster at time t cannot know, so training and scoring for these assets
condition on a future event (not measured). I changed no code; proposal P4 asks the preprocessing
owner to decide what the price is at a quiet minute and state it. The last column is my own
computation, not a reviewed label; its RV is zero for 16 % of TGP's windows at H = 5.

## Review

One fresh-context review, then a second on methodology after round-1 fixes (before the new rule of
one round). Round 1: no blocker; a wording major on the PDF (fixed as above) and test gaps (fixed).
Round 2: no blocker; one major, that tuning is pooled while "tunable assets" measures per-asset
early stopping and calibration support, so "degenerate" overstated the evidence (reworded above and
in D-012). Minors are in `STATUS.md`.
