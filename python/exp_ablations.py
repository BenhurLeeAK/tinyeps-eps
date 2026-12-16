"""exp_ablations.py - Task 1b: remove one design choice at a time (LDA detector, same split).

  full            : as shipped - 6 permutation-invariant features, 60 %-lit gate, 3-window alarm rule
  no_gate         : no NO-DECISION gate; trained on ALL training windows, F1 on ALL test windows,
                    every window votes in the alarm rule
  no_3window_rule : alarm on the first FAULT window (confirm = 1). Window-level F1 is unchanged by
                    construction (the rule only acts at run level); its effect shows in the run counts
  per_panel       : 15 per-panel features (maxV, maxI, meanI of each of the 5 panels) instead of the
                    6 min/mean-across-panels features; gate and 3-window rule kept

False-alarm runs = healthy test runs with at least one alarm (definition as in README); alarms in
faulty runs BEFORE the fault onset are counted separately. Counts are summed over the 5 seeds.
Writes results/exp_ablations.json and results/exp_ablations.png.  Simulated data only.
"""
import os
import numpy as np

from exp_common import (OUT, SEEDS, N_TRAIN, nominal_dataset, windows_full, train_ours, alarm_stats,
                        window_metrics, ms, fmt, save_json, plt_setup, C1, C2, TEXT, TEXT2)

VARIANTS = ["full", "no_gate", "no_3window_rule", "per_panel"]
LABELS = {"full": "Full detector", "no_gate": "No 60%-lit gate", "no_3window_rule": "No 3-window rule",
          "per_panel": "Per-panel features (15)"}


def run_seed(seed0):
    runs, wins = nominal_dataset(seed0)
    nog = [windows_full(r, gate=False) for r in runs]
    te_r = runs[N_TRAIN:]
    res = {}
    for v in VARIANTS:
        ws = nog if v == "no_gate" else wins
        feat = "X15" if v == "per_panel" else "X6"
        w, b = train_ours(ws[:N_TRAIN], feat=feat, gate=(v != "no_gate"))
        te_w = ws[N_TRAIN:]
        pos = [wi[feat] @ w + b > 0 for wi in te_w]
        r = window_metrics(te_w, pos, gate=(v != "no_gate"))
        r.update(alarm_stats(te_r, te_w, pos, confirm=1 if v == "no_3window_rule" else 3))
        res[v] = r
    return res


def main():
    per = {s: run_seed(s) for s in SEEDS}
    summary = {}
    for v in VARIANTS:
        rows = [per[s][v] for s in SEEDS]
        tot = lambda k: int(sum(r[k] for r in rows))
        summary[v] = dict(precision=ms([r["precision"] for r in rows]), recall=ms([r["recall"] for r in rows]),
                          f1=ms([r["f1"] for r in rows]), coverage=ms([r["coverage"] for r in rows]),
                          false_alarm_runs_total=tot("false_alarm_runs"), healthy_runs_total=tot("healthy_runs"),
                          false_alarm_runs_per_seed=[r["false_alarm_runs"] for r in rows],
                          faulty_runs_alarm_before_onset_total=tot("faulty_runs_alarm_before_onset"),
                          faulty_runs_detected_total=tot("faulty_runs_detected"), faulty_runs_total=tot("faulty_runs"))
    save_json("exp_ablations.json", dict(note="SIMULATED DATA. " + __doc__.split("\n\n")[0].split(":", 1)[1].strip(),
                                         definitions=__doc__.split("\n\n", 1)[1].split("Writes")[0].strip(),
                                         seeds=SEEDS, summary=summary, per_seed={str(s): per[s] for s in SEEDS}))
    for v in VARIANTS:
        s = summary[v]
        print(f"{LABELS[v]:26s} F1 {fmt(s['f1'])}  P {fmt(s['precision'])}  R {fmt(s['recall'])}  "
              f"FA runs {s['false_alarm_runs_total']}/{s['healthy_runs_total']}  "
              f"pre-onset {s['faulty_runs_alarm_before_onset_total']}  "
              f"detected {s['faulty_runs_detected_total']}/{s['faulty_runs_total']}")

    plt = plt_setup()
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.0), sharey=True)
    yy = np.arange(len(VARIANTS))[::-1]
    f1 = np.array([summary[v]["f1"] for v in VARIANTS])
    ax[0].barh(yy, f1[:, 0], xerr=f1[:, 1], height=0.55, color=C1, error_kw=dict(ecolor=TEXT2, lw=1, capsize=3))
    for yi, val in zip(yy, f1[:, 0]):
        ax[0].text(0.02, yi, f"{val:.3f}", va="center", fontsize=8, color="white")
    ax[0].set_xlim(0, 1); ax[0].set_xlabel("window F1 (mean +/- std, 5 seeds)")
    fa = [summary[v]["false_alarm_runs_total"] for v in VARIANTS]
    n_h = summary["full"]["healthy_runs_total"]
    ax[1].barh(yy, fa, height=0.55, color=C2)
    for yi, val in zip(yy, fa):
        ax[1].text(val + 0.4, yi, f"{val} / {n_h}", va="center", fontsize=8, color=TEXT)
    ax[1].set_xlim(0, max(n_h, max(fa) + 6)); ax[1].set_xlabel("healthy test runs with a false alarm (sum, 5 seeds)")
    ax[0].set_yticks(yy, [LABELS[v] for v in VARIANTS])
    for a in ax:
        a.grid(axis="y", visible=False)
    fig.suptitle("Ablations: remove one design choice at a time (simulated data)", fontsize=10, x=0.02, ha="left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp_ablations.png"), dpi=130)


if __name__ == "__main__":
    main()
