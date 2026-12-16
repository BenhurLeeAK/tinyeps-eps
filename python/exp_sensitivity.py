"""exp_sensitivity.py - Task 1c: F1 versus sensor noise, eclipse fraction and fault severity.

Protocol: the LDA detector is trained ONCE per seed on the 40 NOMINAL training runs (unchanged
simulator). Only the 20 test satellites (same seeds seed0+40..59, so the same fault draws) are
re-simulated with one knob changed; nothing is retrained or re-tuned.
  noise_pct   : extra Gaussian sensor noise, std = p % of full scale (4900 mV, 480 mA), on top of
                the built-in 25 mV / 4 mA noise. 0 = nominal.
  ecl_frac    : eclipse fraction of the orbit forced to this value (nominal: uniform 0 .. 0.38)
  severity    : fault depth scaled, multiplier m -> 1 - severity*(1 - m). 1.0 = nominal fault,
                0.25 = a fault removing a quarter of the nominal loss.
Writes results/exp_sensitivity.json and results/exp_sensitivity.png.  Simulated data only.
"""
import os
import numpy as np

from exp_common import (OUT, SEEDS, N_TRAIN, N_RUNS, make_runs, windows_full, train_ours, alarm_stats,
                        window_metrics, ms, fmt, save_json, plt_setup, C1, TEXT2)

SWEEPS = {"noise_pct": [0, 1, 2, 5],
          "ecl_frac": [0.0, 0.1, 0.2, 0.3, 0.38],
          "severity": [0.1, 0.25, 0.5, 0.75, 1.0]}
XLABEL = {"noise_pct": "added sensor noise [% of full scale]", "ecl_frac": "eclipse fraction of orbit",
          "severity": "fault severity (1 = nominal)"}


def main():
    per = {k: {str(v): [] for v in vals} for k, vals in SWEEPS.items()}
    for seed0 in SEEDS:
        train = [windows_full(r) for r in make_runs(seed0, range(N_TRAIN))]
        w, b = train_ours(train)
        for knob, vals in SWEEPS.items():
            for v in vals:
                runs = make_runs(seed0, range(N_TRAIN, N_RUNS), **{knob: v})
                wins = [windows_full(r) for r in runs]
                pos = [wi["X6"] @ w + b > 0 for wi in wins]
                r = window_metrics(wins, pos)
                r.update(alarm_stats(runs, wins, pos))
                r["seed"] = seed0
                per[knob][str(v)].append(r)
    summary = {}
    for knob, vals in SWEEPS.items():
        summary[knob] = {}
        for v in vals:
            rows = per[knob][str(v)]
            tot = lambda k: int(sum(r[k] for r in rows))
            summary[knob][str(v)] = dict(
                f1=ms([r["f1"] for r in rows]), precision=ms([r["precision"] for r in rows]),
                recall=ms([r["recall"] for r in rows]), coverage=ms([r["coverage"] for r in rows]),
                false_alarm_runs_total=tot("false_alarm_runs"), healthy_runs_total=tot("healthy_runs"),
                faulty_runs_detected_total=tot("faulty_runs_detected"), faulty_runs_total=tot("faulty_runs"))
            s = summary[knob][str(v)]
            print(f"{knob:10s} {v:5}: F1 {fmt(s['f1'])}  P {fmt(s['precision'])}  R {fmt(s['recall'])}  "
                  f"cov {s['coverage'][0]:.3f}  FA {s['false_alarm_runs_total']}/{s['healthy_runs_total']}  "
                  f"det {s['faulty_runs_detected_total']}/{s['faulty_runs_total']}")
    save_json("exp_sensitivity.json", dict(note="SIMULATED DATA. " + __doc__.split("\n", 2)[2].split("Writes")[0].strip(),
                                           seeds=SEEDS, summary=summary, per_seed=per))

    plt = plt_setup()
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.0), sharey=True)
    for a, (knob, vals) in zip(ax, SWEEPS.items()):
        m = np.array([summary[knob][str(v)]["f1"] for v in vals])
        a.errorbar(vals, m[:, 0], yerr=m[:, 1], color=C1, marker="o", ms=5, capsize=3, ecolor=TEXT2, elinewidth=1)
        a.set_xlabel(XLABEL[knob]); a.set_xticks(vals); a.set_ylim(0, 1.02)
    ax[0].set_ylabel("F1, decided test windows\n(mean +/- std, 5 seeds)")
    fig.suptitle("Sensitivity of the LDA detector; trained on nominal data, test conditions changed (simulated)",
                 fontsize=10, x=0.02, ha="left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp_sensitivity.png"), dpi=130)


if __name__ == "__main__":
    main()
