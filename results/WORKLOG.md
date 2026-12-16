# TinyEPS work log

Entries record what actually happened. Numbers are copied from the JSON files named and were not edited by hand.

## 2026-12-16 - extra experiments, README, commit

### Environment notes
- `make test` failed at first: the Makefile defaults to `cc`, which this Windows machine (MinGW) does not have.
  It ran as `make test CC=gcc`. The Makefile was not changed for this; the README now mentions the workaround.
- The system Python 3.10 could not import scikit-learn: its pandas 1.5.3 was built against an older numpy
  ("numpy.dtype size changed"). The global install was left alone. The experiments ran in a throw-away venv with
  the same versions (numpy 2.2.6, scikit-learn 1.7.2, matplotlib 3.10.8, scipy 1.15.3), without pandas.
- Not re-done: `make results` (model, metrics, golden vectors) and everything on the board. The board numbers in
  `results/hil_stm32.json` come from the user's on-board run.

### Task 1 - extra experiments (simulation)
- `python/eps_sim.py`: added test-only fault types 3 (partial shading) and 4 (gradual degradation), plus the
  `noise_pct`, `ecl_frac` and `severity` knobs. The defaults keep the original random draws in the original order.
  Check: a SHA-256 over V, I, labels, lit and eclipse arrays for 126 seeds x 4 fault settings is identical before and
  after the change (`ed66ed91...`).
- New: `python/exp_common.py` (shared helpers) and one script per experiment: `exp_baselines.py`, `exp_ablations.py`,
  `exp_sensitivity.py`, `exp_ood_faults.py` (all via `make experiments`). Outputs: `results/exp_*.json` and `.png`.
- Same 5 dataset seeds (1000..5000) and run-wise split (40 train / 20 test runs) as `train_eval.py`. Thresholds, the
  tree, the MLP and the OC-SVM `nu` were fitted or chosen on training runs only. Nothing was tuned on test runs.
- Sanity check: the LDA row reproduces the README / metrics.json values exactly (P 0.937, R 0.983, F1 0.959).
- Findings worth flagging:
  - A fixed two-number threshold (8 B) and a depth-3 tree do as well as the LDA (F1 0.958 / 0.966 vs 0.959).
  - Partial shading and gradual degradation (OOD, no retraining) are essentially not detected: window recall
    0.010 and 0.011, runs detected 2/100 and 3/100.
  - Fault severity 0.5 gives F1 0.458; severity <= 0.25 gives F1 0.018.
  - Removing the 3-window rule raises healthy runs with a false alarm from 2/61 to 15/61.
- `make test CC=gcc` after the changes: PASS (396 windows, 0 mismatches, max |diff| 4.58e-06; 512/512 flips repaired).
- Design choices to keep in mind:
  - Sensitivity and OOD runs train on nominal data and re-simulate only the test satellites.
  - The "no 3-window rule" variant has the same window F1 by definition.
  - The "no gate" F1 is computed over all windows, not just decided ones.

### Task 2 - README
- Filled the on-board table from `results/hil_stm32.json`: 792/792 windows; 180 MHz; 13,551 mean / 13,874 max cycles
  per window (`T` counter), 13,574 / 13,878 over all 792 agreement windows; `sizeof(te_state_t)` 1072 B; 63-flip sweep
  17 harmful with protection off, 0 with it on.
- RAM 3900 B / flash 20544 B are NOT in `hil_stm32.json` (its device_info carries only sizeof = 1072). They were given by
  the user from the `pio` size report and are labelled that way in the README.
- Added the extra-experiments section, a Limitations section, and an updated verification table (the 448-flip on-board
  sweep is recorded as not completed; it hung once, per the user's report).

### Task 3 - git
- Committed locally (including the previously untracked `results/hil_stm32.json`). Not pushed.
