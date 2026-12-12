# TinyEPS - on-board solar-panel health monitor for CubeSats (STM32 Nucleo-F446RE)

A tiny machine-learning "doctor" that watches a CubeSat's solar panels, spots a failed panel or
dead solar cell within minutes, says **which panel and what kind of failure**, and defends its own
model against memory bit flips. It runs on an STM32F446RE (Cortex-M4F) using ~1 KB of RAM.

> **Status: pilot / proof of concept.** Everything below is on **simulated** telemetry. Nothing here
> is flight data, and nothing has been radiation-tested. See [What is and is not verified](#what-is-and-is-not-verified).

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
per-satellite calibration differences, sensor noise and quantisation. 60 simulated satellites per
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

## What is and is not verified

| Item | Status |
|---|---|
| Simulator, training, metrics, figures (`make results`) | Run and reproducible |
| C core matches the Python reference | **Verified on a PC**: 396 windows, 0 mismatches, max score difference 6e-6 |
| CRC detection/repair of all single-bit flips | **Verified on a PC** (512/512) |
| Serial protocol + HIL runner | **Verified on a PC** against the host build of the same protocol code: 792 windows, 0 mismatches; bit-flip sweep (63 exponent/sign flips): protection OFF -> 17 cause wrong verdicts, ON -> 0 |
| Firmware build (PlatformIO) | **Not yet built.** The sandbox it was written in could not download the toolchain |
| Run on the Nucleo-F446RE, cycle counts, RAM/flash size | **Pending - needs the board** (see below) |
| Real telemetry / flight / radiation | **Not done.** All data is simulated |

Limitations to keep in mind: the faults are injected by the same simulator the features were designed
around, so accuracy is optimistic; the test set is only 20 simulated satellites per dataset; the
detector was not compared against the base paper's own (unreleased) data.

## Reproduce

```bash
pip install -r requirements.txt        # numpy, scikit-learn, matplotlib (+ pyserial for the board)
make results                           # simulate, train, evaluate, export core/model_params.h
make test                              # C core vs Python reference + 1-bit-flip test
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

Fill this table from `results/hil_stm32.json` after your first run:

| On-board result | Value |
|---|---|
| Windows matching the Python reference | _TBD_ |
| CPU clock | _TBD_ |
| Cycles / time for one window verdict (mean, max) | _TBD_ |
| RAM used by the detector (`sizeof`) | _TBD_ (1072 B on a PC build) |
| Flash size (`pio run` size report) | _TBD_ |
| Bit-flip sweep, protection off / on | _TBD_ |

If the first build fails, open an issue with the compiler output; the firmware is ~30 lines of glue
around the tested core (`firmware/src/main.cpp`).

## Layout

```
python/eps_sim.py      telemetry simulator (faults, tumble, eclipse, noise)
python/features.py     window features, no-decision gate, explanation
python/train_eval.py   train LDA, evaluate, bit-flip study, figures -> results/
python/export_c.py     model.json -> core/model_params.h + golden test vectors
core/tinyeps.[ch]      detector (plain C99, no malloc, no libm)
core/te_link.[ch]      serial protocol (shared by firmware and host test)
test/                  host unit test + host protocol simulator
firmware/              PlatformIO project for the Nucleo-F446RE
hil/hil_runner.py      hardware-in-the-loop test runner
results/               metrics.json, model.json, figures, golden vectors
```

## Reference

Base paper: A. J. Jara Cespedes, B. H. B. Pangestu, A. Hanazawa, M. Cho, "Performance Evaluation of
Machine Learning Methods for Anomaly Detection in CubeSat Solar Panels", *Applied Sciences* 12(17), 8634,
2022, doi:10.3390/app12178634. This repository is an independent pilot inspired by it; it does not use
that paper's data or code.
