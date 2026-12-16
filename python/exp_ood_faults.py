"""exp_ood_faults.py - Task 1d: OUT-OF-DISTRIBUTION fault types, NO retraining.

The LDA detector is trained per seed on the 40 nominal training runs (fault types 0/1/2 only).
The 20 test satellites (seeds seed0+40..59) are then re-simulated with a forced fault type:
  1 panel failure, 2 cell failure       -> in-distribution reference (same satellites, forced type)
  3 partial shading       (TEST-ONLY)   -> I 40-70 % of nominal, V 92-100 %   [out-of-distribution]
  4 gradual degradation   (TEST-ONLY)   -> I ramps to 30-60 %, V to 85-95 % by end of run [OOD]
Every test run is faulty, so only recall is meaningful (precision/F1 would need healthy runs; the
pre-onset alarm count is reported instead). For type 4 the label is 'faulty from onset', including the
early part of the ramp where the loss is still tiny, so window recall is also broken down by the mean
current loss in the window.
Writes results/exp_ood_faults.json and results/exp_ood_faults.png.  Simulated data only.
"""
import os
import numpy as np

from exp_common import (OUT, SEEDS, N_TRAIN, N_RUNS, make_runs, windows_full, train_ours, alarm_stats,
                        stack, ms, fmt, save_json, plt_setup, C1, C2, TEXT, TEXT2)

TYPES = {1: "panel failure", 2: "cell failure", 3: "partial shading (OOD)", 4: "gradual degradation (OOD)"}
LOSS_BINS = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1.01)]


def main():
    per = {t: [] for t in TYPES}
    for seed0 in SEEDS:
        w, b = train_ours([windows_full(r) for r in make_runs(seed0, range(N_TRAIN))])
        for t in TYPES:
            runs = make_runs(seed0, range(N_TRAIN, N_RUNS), fault_type=t)
            wins = [windows_full(r) for r in runs]
            pos = [wi["X6"] @ w + b > 0 for wi in wins]
            y, ok, p, depth = stack(wins, "y"), ~stack(wins, "dark"), np.concatenate(pos), stack(wins, "depth")
            m = ok & (y == 1)
            r = dict(seed=seed0, window_recall=round(float(p[m].mean()), 4), positive_decided_windows=int(m.sum()))
            r.update(alarm_stats(runs, wins, pos))
            r["recall_by_window_current_loss"] = {
                f"{lo:.1f}-{min(hi, 1.0):.1f}": [int(p[m & (depth >= lo) & (depth < hi)].sum()),
                                                  int((m & (depth >= lo) & (depth < hi)).sum())]
                for lo, hi in LOSS_BINS}
            per[t].append(r)
    summary = {}
    for t, name in TYPES.items():
        rows = per[t]
        bins = {}
        for k in rows[0]["recall_by_window_current_loss"]:
            hit = sum(r["recall_by_window_current_loss"][k][0] for r in rows)
            n = sum(r["recall_by_window_current_loss"][k][1] for r in rows)
            bins[k] = dict(detected=hit, windows=n, recall=round(hit / n, 4) if n else None)
        summary[name] = dict(
            out_of_distribution=t >= 3, window_recall=ms([r["window_recall"] for r in rows]),
            runs_detected_total=int(sum(r["faulty_runs_detected"] for r in rows)),
            runs_total=int(sum(r["faulty_runs"] for r in rows)),
            runs_with_alarm_before_onset_total=int(sum(r["faulty_runs_alarm_before_onset"] for r in rows)),
            recall_by_window_current_loss_pooled=bins)
        s = summary[name]
        print(f"{name:28s} window recall {fmt(s['window_recall'])}  runs detected {s['runs_detected_total']}/"
              f"{s['runs_total']}  pre-onset alarms {s['runs_with_alarm_before_onset_total']}")
        if t == 4:
            for k, v in bins.items():
                print(f"    current loss {k}: recall {v['recall']}  ({v['detected']}/{v['windows']})")
    save_json("exp_ood_faults.json", dict(
        note="SIMULATED DATA. Fault types 3 and 4 are OUT-OF-DISTRIBUTION: never seen in training, no "
             "retraining. " + __doc__.split("\n", 2)[2].split("Writes")[0].strip(),
        seeds=SEEDS, summary=summary, per_seed={TYPES[t]: per[t] for t in TYPES}))

    plt = plt_setup()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw=dict(width_ratios=[1.2, 1]))
    names = list(TYPES.values()); yy = np.arange(len(names))[::-1]
    rec = np.array([summary[n]["window_recall"] for n in names])
    cols = [C1 if t < 3 else C2 for t in TYPES]
    ax[0].barh(yy, rec[:, 0], xerr=rec[:, 1], height=0.55, color=cols, error_kw=dict(ecolor=TEXT2, lw=1, capsize=3))
    for yi, n, v in zip(yy, names, rec[:, 0]):
        s = summary[n]
        ax[0].text(1.03, yi, f"{v:.3f}   runs {s['runs_detected_total']}/{s['runs_total']}", va="center", fontsize=8)
    ax[0].set_yticks(yy, names); ax[0].set_xlim(0, 1.45); ax[0].set_xticks(np.linspace(0, 1, 6))
    ax[0].set_xlabel("window recall, decided windows (mean +/- std)"); ax[0].grid(axis="y", visible=False)
    ax[0].set_title("blue = trained fault types, orange = out-of-distribution", fontsize=8, loc="left", color=TEXT2)
    bins = summary[TYPES[4]]["recall_by_window_current_loss_pooled"]
    ks = list(bins); vals = [bins[k]["recall"] or 0 for k in ks]
    ax[1].bar(range(len(ks)), vals, color=C2, width=0.6)
    for i, k in enumerate(ks):
        ax[1].text(i, vals[i] + 0.02, f"{bins[k]['detected']}/{bins[k]['windows']}", ha="center", fontsize=7, color=TEXT)
    ax[1].set_xticks(range(len(ks)), [f"{k}" for k in ks]); ax[1].set_ylim(0, 1.1)
    ax[1].set_xlabel("mean current loss on the faulty panel in the window"); ax[1].set_ylabel("window recall")
    ax[1].set_title("gradual degradation (OOD), pooled over 5 seeds", fontsize=8, loc="left", color=TEXT2)
    ax[1].grid(axis="x", visible=False)
    fig.suptitle("Out-of-distribution faults, detector NOT retrained (simulated data)", fontsize=10, x=0.02, ha="left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp_ood_faults.png"), dpi=130)


if __name__ == "__main__":
    main()
