"""exp_common.py - shared helpers for the extra experiments (exp_*.py).

Protocol, identical to train_eval.py:
  * 5 independently generated datasets, seed0 in SEEDS; run k of a dataset uses seed seed0 + k
  * 60 runs per dataset, runs 0..39 = training satellites, runs 40..59 = unseen test satellites
  * everything that is fitted or chosen (weights, thresholds, nu, ...) uses training runs only
  * window metrics are on DECIDED windows (the 60 %-lit gate) unless an experiment says otherwise

ALL DATA IS SIMULATED (eps_sim.py).
"""
import json, os
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.preprocessing import StandardScaler

from eps_sim import generate_run
from features import W, STRIDE, DARK_MA, LIT_MIN_FRAC, panel_stats, aggregate
from train_eval import prf, fold_model, N_RUNS, N_TRAIN

SEEDS = [1000, 2000, 3000, 4000, 5000]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
CONFIRM = 3                     # consecutive FAULT windows needed for an alarm

# plot style (validated categorical slots 1-3 on a white surface; text in text inks)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2 = "#191919", "#666666"


def windows_full(run, gate=True):
    """One pass over a run -> dict of per-window arrays:
    X6 (n,6) permutation-invariant features (as in features.py), X15 (n,15) per-panel stats
    [maxV_k, maxI_k, meanI_k for k=0..4], y label, dark flag, start index, depth (mean i_loss)."""
    V, I, fault = run["V"], run["I"], run["fault"]
    loss = run.get("i_loss", np.zeros(len(V)))
    X6, X15, y, dark, st, depth = [], [], [], [], [], []
    for s in range(0, len(V) - W + 1, STRIDE):
        v, i = V[s:s + W], I[s:s + W]
        mV, mI, aI = panel_stats(v, i)
        X6.append(aggregate(mV, mI, aI))
        X15.append(np.concatenate([mV, mI, aI]))
        y.append(int(fault[s:s + W].mean() > 0.5))
        dark.append(bool((i.max(axis=1) > DARK_MA).mean() < LIT_MIN_FRAC) if gate else False)
        st.append(s)
        depth.append(float(loss[s:s + W].mean()))
    return dict(X6=np.array(X6), X15=np.array(X15), y=np.array(y), dark=np.array(dark),
                starts=np.array(st), depth=np.array(depth))


def make_runs(seed0, idx, **sim_kw):
    return [generate_run(seed0 + k, **sim_kw) for k in idx]


def stack(wins, key):
    return np.concatenate([w[key] for w in wins])


def nominal_dataset(seed0):
    """Same runs as train_eval.generate_dataset(60, seed0)."""
    runs = make_runs(seed0, range(N_RUNS))
    wins = [windows_full(r) for r in runs]
    return runs, wins


def train_lda(X, y):
    sc = StandardScaler().fit(X)
    lda = LDA().fit(sc.transform(X), y)
    w, b = fold_model(sc, lda)
    return w.astype(np.float64), float(b)


def train_ours(train_wins, feat="X6", gate=True):
    X, y, d = stack(train_wins, feat), stack(train_wins, "y"), stack(train_wins, "dark")
    ok = ~d if gate else np.ones(len(y), bool)
    return train_lda(X[ok], y[ok])


def alarm_stats(runs, wins, pos_list, confirm=CONFIRM):
    """Run-level outcome with the alarm rule used in train_eval.latency_and_explanations:
    `confirm` consecutive decided FAULT windows -> ALARM (dark windows neither break nor add).
    Returns counts: false-alarm runs among healthy runs, faulty runs detected after onset,
    faulty runs with an alarm before onset (also a false alarm), and totals."""
    fa = det = pre = n_h = n_f = 0
    for run, w, pos in zip(runs, wins, pos_list):
        dark = w["dark"]
        streak, alarm_pre, alarm_post = 0, False, False
        for i, flag in enumerate(pos):
            if dark[i]:
                continue
            streak = streak + 1 if flag else 0
            if streak >= confirm:
                if run["fault_type"] != 0 and w["starts"][i] + W > run["onset"]:
                    alarm_post = True
                else:
                    alarm_pre = True
        if run["fault_type"] == 0:
            n_h += 1; fa += int(alarm_pre)
        else:
            n_f += 1; det += int(alarm_post); pre += int(alarm_pre)
    return dict(healthy_runs=n_h, false_alarm_runs=fa, faulty_runs=n_f,
                faulty_runs_detected=det, faulty_runs_alarm_before_onset=pre)


def window_metrics(wins, pos_list, gate=True):
    y = stack(wins, "y"); p = np.concatenate(pos_list).astype(int)
    ok = ~stack(wins, "dark") if gate else np.ones(len(y), bool)
    out = prf(y[ok], p[ok])
    out["decided_windows"] = int(ok.sum())
    out["coverage"] = round(float(ok.mean()), 4)
    return out


def ms(vals, nd=3):
    """mean, std (population std, as train_eval.py) rounded."""
    v = np.asarray(vals, float)
    return [round(float(np.nanmean(v)), nd), round(float(np.nanstd(v)), nd)]


def fmt(m):
    return f"{m[0]:.3f} +/- {m[1]:.3f}"


def save_json(name, obj):
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print("wrote", os.path.normpath(path))


def plt_setup():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 9,
                         "lines.linewidth": 2})
    return plt
