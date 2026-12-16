# TinyEPS - on-board solar-panel health monitor for CubeSats (STM32 Nucleo-F446RE)

A tiny machine-learning "doctor" that watches a CubeSat's solar panels, spots a failed panel or
dead solar cell within minutes, says **which panel and what kind of failure**, and defends its own
model against memory bit flips. It runs on an STM32F446RE (Cortex-M4F); the detector state is ~1 KB of RAM.

> **Status: pilot / proof of concept.** Everything below is on **simulated** telemetry. Nothing here
> is flight data, and nothing has been radiation-tested. See [What is and is not verified](#what-is-and-is-not-verified)
> and [Limitations](#limitations).

Built as the pilot for a TANSCST Student Satellite Design Grant (Vetri Tamizhagam) proposal.

## Why

Small satellites have no spare parts and talk to the ground only a few minutes at a time. In the
BIRDS-3 and BIRDS-4 missions, power loss on a solar panel went unnoticed for 29 and 72 days, and one
satellite stopped transmitting after three days (Jara Cespedes et al., 2022). Telemetry thresholds
need an experienced operator. An on-board detector can notice in minutes.

## How it works

```
 5 panels x (V, I)  --every 5 s-->  ring buffer (50 samples = 250 s)
        |                                  |  every 25 samples (125 s)
        |                                  v
        |        per panel: window max V, max I, mean I   (max survives tumbling)
        |                                  v
        |        6 permutation-invariant features (min / mean across panels)
        |                                  v
        |        linear score  s = w.x + b        (LDA, trained in Python)
        |                                  v
        |   enough sunlight in window? --no--> NO DECISION (eclipse)
        |                |yes
        |                v
        |      s > 0 -> FAULT;  3 consecutive FAULTs -> ALARM
        |                v
        +--> explanation: weakest panel (+X/+Y/+Z/-X/-Z) + type
                          (PANEL FAILURE: maxV < 1.0 V,  CELL FAILURE: maxV < 3.4 V)
```

Design choices that came out of simulation (and why):
- **Window max, not window mean.** The satellite tumbles; in 250 s each healthy panel swings past the
  Sun, so its max is high, while a failed panel's max stays low.
- **Minimum across panels.** A fault can hit any one of five panels; a linear model can't say "any
  panel is low" but can threshold the minimum. (A naive "10 window means -> PCA -> LDA" baseline
  scores near zero on the simulated data for exactly this reason.)
- **No-decision gate.** Windows that are mostly eclipse caused most false alarms, so the detector
  abstains unless >= 60 % of the window is sunlit.
- **Explainable by construction.** The explanation is plain arithmetic on the weakest panel, not a
  second model.
- **Model protection.** The 7 model floats are stored twice, each copy with a CRC32. CRC32 detects every
  1-bit error; a bad copy is restored from the good one before each verdict.

## Results (simulated data)

Simulator: `python/eps_sim.py` - 1U CubeSat, 5 panels (+X +Y +Z -X -Z), free tumble, 92.6 min orbit
with random eclipse length, 5 s sampling, two injected fault types (panel failure, cell failure),
per-satellite calibration differences, sensor noise and quantisation. (Two further fault types, partial
shading and gradual degradation, exist only for the out-of-distribution test and are never used in training.) 60 simulated satellites per
dataset (3 orbits each): 40 for training, 20 **unseen** ones for testing. Results are mean +/- std over
5 independently generated datasets.

| Metric (test = unseen simulated satellites) | Value |
|---|---|
| Precision / Recall / F1 (decided windows) | 0.937 +/- 0.031 / 0.983 +/- 0.008 / **0.959 +/- 0.015** |
| Share of windows where a verdict is given | 79.6 % (rest = eclipse / not enough sun) |
| Anomalous windows in the data | 22.3 % |
| Naive baseline (10 window means -> PCA2 -> LDA), same split | F1 0.03 +/- 0.05 |
| Naive baseline (same features, One-Class SVM) | F1 0.29 +/- 0.06 |

Detailed run (dataset seed 1000, 20 test satellites, 9 of them faulty; `results/metrics.json`):

| | |
|---|---|
| Faulty runs detected | 9 / 9 |
| Time from fault onset to alarm (3 consecutive FAULT verdicts) | median 9.9 min, 90th percentile 20.0 min |
| False alarms on healthy runs | 1 of 11 healthy runs (about 51 h simulated; ~0.02 / hour) |
| Explanation correct: weakest panel / fault type | 9 / 9 and 9 / 9 (small sample) |
| Confusion matrix [[TN, FP], [FN, TP]] | [[1609, 25], [12, 457]] |

![example](results/example_run.png)

**Bit-flip robustness** (every single-bit flip of the 7 float32 parameters = 224 flips; F1 baseline 0.961):

| Flipped bits | Share causing F1 to drop by > 0.05 |
|---|---|
| mantissa low (bits 0-15) | 0 % |
| mantissa high (16-22) | 2 % |
| exponent (23-30) | 80 % |
| sign (31) | 71 % |

Unprotected, ~23 % of single-bit flips damage the detector (worst case F1 = 0). With the CRC + backup
copy, the C unit test detects and repairs **512 / 512** single-bit flips (both copies, all words incl. the
CRC field). This is a *software fault-injection proxy*; it is not a radiation test.

![bitflips](results/bitflip_f1.png)

## Extra experiments (simulated data)

One script per experiment in `python/`, all re-runnable with `make experiments`; each writes
`results/exp_*.json` and a `.png`. Same simulator, same six features, same run-wise split
(40 training / 20 unseen test satellites) and same 5 dataset seeds as above. Everything that is fitted
or chosen (weights, thresholds, tree, MLP, one-class SVM `nu`) uses the training runs only. Window
metrics are on decided test windows (mean +/- std over 5 seeds); run counts are summed over the 5 seeds
(61 healthy and 39 faulty test runs in total).

**Baselines** (`exp_baselines.py`): on these features, very simple models do just as well as the LDA.
The features carry the result, not the classifier.

| Model (same features, gate, split) | Precision | Recall | F1 | Model size | Healthy runs with false alarm |
|---|---|---|---|---|---|
| LDA (shipped) | 0.937 +/- 0.031 | 0.983 +/- 0.008 | 0.959 +/- 0.015 | 28 B | 2 / 61 |
| Fixed threshold on window min-max current / voltage | 0.938 +/- 0.033 | 0.979 +/- 0.014 | 0.958 +/- 0.022 | 8 B | 3 / 61 |
| Decision tree, depth 3 | 0.962 +/- 0.021 | 0.970 +/- 0.019 | 0.966 +/- 0.011 | 49-57 B | 2 / 61 |
| MLP, one hidden layer of 8 | 0.936 +/- 0.032 | 0.986 +/- 0.007 | 0.960 +/- 0.016 | 260 B | 3 / 61 |
| One-class SVM (trained on healthy windows only) | 0.648 +/- 0.081 | 0.940 +/- 0.023 | 0.765 +/- 0.065 | 4788-8232 B | 19 / 61 |

Model size = stored parameters (definition in the script docstring). The LDA was kept because it is as
good as the alternatives, has a fixed 28-byte footprint and is simple to protect with the CRC scheme;
the fixed threshold is an equally valid choice on this simulated data.

![baselines](results/exp_baselines.png)

**Ablations** (`exp_ablations.py`), one design choice removed at a time:

| Variant | F1 | Healthy runs with false alarm | Faulty runs detected |
|---|---|---|---|
| Full detector | 0.959 +/- 0.015 | 2 / 61 | 39 / 39 |
| No 60 %-lit gate (F1 over all windows) | 0.832 +/- 0.015 | 6 / 61 | 39 / 39 |
| No 3-window alarm rule (alarm on first FAULT) | 0.959 +/- 0.015 (window F1 unchanged by definition) | 15 / 61 | 39 / 39 |
| Per-panel features (15) instead of permutation-invariant (6) | 0.880 +/- 0.028 | 3 / 61 | 36 / 39 |

Without the 3-window rule, 9 of the 39 faulty runs also raise an alarm before the fault starts
(1 / 39 with the rule).

![ablations](results/exp_ablations.png)

**Sensitivity** (`exp_sensitivity.py`). Trained once on nominal data, then only the test satellites
are re-simulated with one condition changed (no retraining):

| Condition | Values | F1 |
|---|---|---|
| Added sensor noise (% of full scale) | 0 / 1 / 2 / 5 | 0.959 / 0.957 / 0.956 / 0.946 (std <= 0.015) |
| Eclipse fraction of the orbit | 0 / 0.1 / 0.2 / 0.3 / 0.38 | 0.957 / 0.954 / 0.956 / 0.958 / 0.960 (std <= 0.015) |
| Fault severity (1 = nominal) | 0.1 / 0.25 / 0.5 / 0.75 / 1.0 | 0.018 / 0.018 / 0.458 / 0.855 / 0.959 |

Noise and eclipse length barely matter (more eclipse only lowers the share of decided windows, from 100 % to
61 %). **Fault severity matters a lot:** faults that remove half of the nominal loss or less are mostly missed
(severity 0.5: 18 / 39 faulty runs detected; 0.25: 0 / 39).

![sensitivity](results/exp_sensitivity.png)

**Out-of-distribution faults** (`exp_ood_faults.py`). These fault types were added to the simulator as
test-only types and were **never seen in training**; the detector was not retrained. Every test run is faulty,
so only recall is reported.

| Fault type | Window recall | Faulty runs detected |
|---|---|---|
| Panel failure (trained type) | 0.986 +/- 0.002 | 100 / 100 |
| Cell failure (trained type) | 0.980 +/- 0.005 | 100 / 100 |
| **Partial shading (OOD)**: I 40-70 %, V ~unchanged | **0.010 +/- 0.003** | **2 / 100** |
| **Gradual degradation (OOD)**: I ramps down to 30-60 % | **0.011 +/- 0.002** | **3 / 100** |

The detector **does not detect** partial shading or gradual degradation: recall stays near 1 % even in windows
where the panel has lost more than half of its current. It is a detector for hard panel/cell failures only.
Mild power loss would need different features or training data that contains it.

![ood](results/exp_ood_faults.png)

## What is and is not verified

| Item | Status |
|---|---|
| Simulator, training, metrics, figures (`make results`) | Run and reproducible |
| C core matches the Python reference | **Verified on a PC**: 396 windows, 0 mismatches, max score difference 6e-6 |
| CRC detection/repair of all single-bit flips | **Verified on a PC** (512/512) |
| Serial protocol + HIL runner | **Verified on a PC** against the host build of the same protocol code: 792 windows, 0 mismatches; bit-flip sweep (63 exponent/sign flips): protection OFF -> 17 cause wrong verdicts, ON -> 0 |
| Firmware build (PlatformIO) and run on the Nucleo-F446RE | **Verified on the board**: 792 windows, 0 mismatches; cycle counts and on-board bit-flip sweep in `results/hil_stm32.json` (see [table below](#run-on-the-nucleo-f446re)) |
| Long on-board bit-flip sweep (448 flips) | **Not completed** - it hung once; only the 63-flip exponent/sign sweep completed |
| Real telemetry / flight / radiation | **Not done.** All data is simulated |

## Limitations

- **All data is simulated.** Every accuracy, latency and false-alarm number comes from `python/eps_sim.py`.
- **The simulator and the fault model were written together with the detector**, and the
  features were designed around the faults the simulator injects. Accuracy is therefore optimistic; real
  failures will not look this clean.
- **No real telemetry.** The detector has not seen a single sample of flight or lab solar-panel data, and was
  not compared against the base paper's own (unreleased) data.
- **No radiation test.** The bit-flip results are software fault injection (flipping bits in the model
  parameters), not beam or radiation testing.
- **On-board bit-flip sweep is partial.** The long 448-flip on-board sweep hung once and did not complete;
  only the 63-flip exponent/sign sweep completed on the board (protection off: 17 flips cause wrong verdicts,
  on: 0). The full 512-flip check passed only in the PC unit test.
- **Only hard faults are detected.** Partial shading and gradual degradation (out-of-distribution, see above)
  are almost never detected, and faults at half the nominal severity are mostly missed.
- **The LDA is not better than a fixed threshold** on these features; a two-number rule does as well on this
  simulated data.
- **Small test set:** 20 simulated satellites per dataset, 5 datasets.

## Reproduce

```bash
pip install -r requirements.txt        # numpy, scikit-learn, matplotlib (+ pyserial for the board)
make results                           # simulate, train, evaluate, export core/model_params.h
make test                              # C core vs Python reference + 1-bit-flip test (no `cc`? make test CC=gcc)
make experiments                       # baselines, ablations, sensitivity, OOD faults -> results/exp_*
python3 hil/hil_runner.py --host-sim build/te_host_sim     # protocol + HIL runner without hardware
```

## Run on the Nucleo-F446RE

```bash
pip install platformio
cd firmware && pio run -t upload       # flash over the Nucleo's ST-Link (USB)
cd .. && python3 hil/hil_runner.py --port /dev/ttyACM0 --baud 115200 --sweep exp   # Windows: --port COM5
```

The runner streams simulated telemetry over the ST-Link virtual COM port, compares every verdict with the
Python reference, reads the board's cycle counter, and runs the bit-flip sweep **on the board** with
protection on and off. It writes `results/hil_stm32.json`. LED LD2 lights while the alarm is active.

Measured on a Nucleo-F446RE (from `results/hil_stm32.json`, except where noted):

| On-board result | Value |
|---|---|
| Windows matching the Python reference | **792 / 792** (6 runs x 132 windows), 0 mismatches |
| CPU clock | 180 MHz |
| Cycles / time for one window verdict (mean, max) | 13,551 / 13,874 cycles = 75.3 / 77.1 us (`T` counter, one 3,333-sample run); over all 792 agreement windows: 13,574 / 13,878 cycles = 75.4 / 77.1 us |
| Cycles for a sample that does not end a window | 166 cycles (0.9 us) mean |
| RAM used by the detector (`sizeof(te_state_t)`) | 1072 B (model struct `te_model_t`: 32 B) |
| Firmware RAM / flash (`pio run` size report, whole firmware incl. Arduino core) | 3900 B / 20544 B - *from the build log; not stored in `hil_stm32.json`* |
| Bit-flip sweep on the board (63 exponent/sign flips), protection off / on | 17 / 0 flips cause wrong verdicts |
| 448-flip on-board sweep | **did not complete** (hung once) |

If the first build fails, open an issue with the compiler output; the firmware is ~30 lines of glue
around the tested core (`firmware/src/main.cpp`).

## Layout

```
python/eps_sim.py      telemetry simulator (faults, tumble, eclipse, noise)
python/features.py     window features, no-decision gate, explanation
python/train_eval.py   train LDA, evaluate, bit-flip study, figures -> results/
python/exp_*.py        extra experiments (baselines, ablations, sensitivity, OOD faults) -> results/exp_*
python/export_c.py     model.json -> core/model_params.h + golden test vectors
core/tinyeps.[ch]      detector (plain C99, no malloc, no libm)
core/te_link.[ch]      serial protocol (shared by firmware and host test)
test/                  host unit test + host protocol simulator
firmware/              PlatformIO project for the Nucleo-F446RE
hil/hil_runner.py      hardware-in-the-loop test runner
results/               metrics.json, model.json, figures, golden vectors, hil_*.json, WORKLOG.md
```

## Reference

Base paper: A. J. Jara Cespedes, B. H. B. Pangestu, A. Hanazawa, M. Cho, "Performance Evaluation of
Machine Learning Methods for Anomaly Detection in CubeSat Solar Panels", *Applied Sciences* 12(17), 8634,
2022, doi:10.3390/app12178634. This repository is an independent pilot inspired by it; it does not use
that paper's data or code.
