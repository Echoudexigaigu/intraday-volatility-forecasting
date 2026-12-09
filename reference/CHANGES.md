# Intentional changes to the reference

One line per change: chunk, table or number, what changed and why, size of the change.
Nothing has changed (chunks C0 to C4).

Slow checks passed after C4 (commit `28b7e1c` plus the config clean-up): the 12 grid tasks equal the stored grid (all 19 candidates and the consensus rows, relative 1e-8), and two leave-one-asset-out cells (XGBoost H = 5 fold 1, ridge H = 15 fold 1) equal the stored predictions.
