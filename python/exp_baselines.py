"""exp_baselines.py - Task 1a: baselines on the SAME six features, gate and run-wise split.

  ours       : LDA, 7 float32 (as train_eval.py)
  threshold  : fault if min_k maxI_k < tI  or  min_k maxV_k < tV   (window max current / voltage);
               (tI, tV) chosen by grid search for best F1 on the TRAINING runs
  tree_d3    : sklearn DecisionTreeClassifier(max_depth=3, random_state=0)
  mlp_8      : StandardScaler + MLPClassifier(hidden=(8,), max_iter=2000, random_state=0), defaults otherwise
  ocsvm      : StandardScaler + OneClassSVM(rbf, gamma='scale') fitted on HEALTHY training windows;
               nu picked from {0.01,0.02,0.05,0.1,0.2} by F1 on the TRAINING runs

Model size in bytes (parameters a microcontroller would have to store; scaler folded where possible):
  ours 7 x 4 B; threshold 2 x 4 B; tree: internal node 7 B (float32 threshold + uint8 feature +
  2 x uint8 child index), leaf 1 B (class); mlp (6*8+8+8+1) x 4 B (scaler folded into layer 1);
  ocsvm (n_SV*6 + n_SV dual coefs + rho + gamma + 12 scaler floats) x 4 B.

Writes results/exp_baselines.json and results/exp_baselines.png.  Simulated data only.
"""
import os, warnings
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.exceptions import ConvergenceWarning

from exp_common import (OUT, SEEDS, N_TRAIN, nominal_dataset, stack, train_lda, prf, alarm_stats,
                        window_metrics, ms, fmt, save_json, plt_setup, C1, TEXT, TEXT2)

METHODS = ["ours_lda", "threshold_maxI_maxV", "tree_depth3", "mlp_8", "ocsvm"]
LABELS = {"ours_lda": "LDA (ours)", "threshold_maxI_maxV": "Fixed threshold (min max I / V)",
          "tree_depth3": "Decision tree, depth 3", "mlp_8": "MLP, 1 hidden layer of 8",
          "ocsvm": "One-class SVM"}


def fit_threshold(X, y):
    qi = np.unique(np.quantile(X[:, 1], np.linspace(0, 1, 81)))
    qv = np.unique(np.quantile(X[:, 0], np.linspace(0, 1, 81)))
    best = (-1, None, None)
    for ti in qi:
        for tv in np.concatenate([[-np.inf], qv]):
            f1 = prf(y, ((X[:, 1] < ti) | (X[:, 0] < tv)).astype(int))["f1"]
            if f1 > best[0]:
                best = (f1, ti, tv)
    _, ti, tv = best
    return (lambda Z: (Z[:, 1] < ti) | (Z[:, 0] < tv)), dict(t_maxI_100mA=float(ti), t_maxV_V=float(tv))


def fit_ocsvm(X, y):
    best = (-1, None, None)
    for nu in [0.01, 0.02, 0.05, 0.1, 0.2]:
        m = make_pipeline(StandardScaler(), OneClassSVM(nu=nu, gamma="scale")).fit(X[y == 0])
        f1 = prf(y, (m.predict(X) == -1).astype(int))["f1"]
        if f1 > best[0]:
            best = (f1, nu, m)
    _, nu, m = best
    n_sv = int(m[-1].support_vectors_.shape[0])
    return (lambda Z: m.predict(Z) == -1), dict(nu=nu, n_support_vectors=n_sv), (n_sv * 7 + 2 + 12) * 4


def tree_bytes(t):
    leaves = int((t.tree_.children_left == -1).sum())
    return (t.tree_.node_count - leaves) * 7 + leaves


def run_seed(seed0):
    runs, wins = nominal_dataset(seed0)
    tr_w, te_w, te_r = wins[:N_TRAIN], wins[N_TRAIN:], runs[N_TRAIN:]
    X, y, d = stack(tr_w, "X6"), stack(tr_w, "y"), stack(tr_w, "dark")
    Xtr, ytr = X[~d], y[~d]
    out = {}

    w, b = train_lda(Xtr, ytr)
    out["ours_lda"] = (lambda Z: Z @ w + b > 0), {}, 7 * 4

    f, info = fit_threshold(Xtr, ytr)
    out["threshold_maxI_maxV"] = f, info, 2 * 4

    t = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xtr, ytr)
    out["tree_depth3"] = (lambda Z, t=t: t.predict(Z) == 1), dict(n_nodes=int(t.tree_.node_count)), tree_bytes(t)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        mlp = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(8,), max_iter=2000,
                                                            random_state=0)).fit(Xtr, ytr)
    out["mlp_8"] = (lambda Z, m=mlp: m.predict(Z) == 1), dict(n_iter=int(mlp[-1].n_iter_)), (6 * 8 + 8 + 8 + 1) * 4

    f, info, nbytes = fit_ocsvm(Xtr, ytr)
    out["ocsvm"] = f, info, nbytes

    res = {}
    for name, (pred, info, nbytes) in out.items():
        pos = [pred(wi["X6"]) for wi in te_w]
        r = window_metrics(te_w, pos)
        r.update(alarm_stats(te_r, te_w, pos))
        r.update(model_bytes=nbytes, fitted=info)
        res[name] = r
    return res


def main():
    per = {s: run_seed(s) for s in SEEDS}
    summary = {}
    for m in METHODS:
        rows = [per[s][m] for s in SEEDS]
        summary[m] = dict(
            precision=ms([r["precision"] for r in rows]), recall=ms([r["recall"] for r in rows]),
            f1=ms([r["f1"] for r in rows]),
            model_bytes=sorted({r["model_bytes"] for r in rows}),
            false_alarm_runs_total=int(sum(r["false_alarm_runs"] for r in rows)),
            healthy_runs_total=int(sum(r["healthy_runs"] for r in rows)),
            faulty_runs_detected_total=int(sum(r["faulty_runs_detected"] for r in rows)),
            faulty_runs_total=int(sum(r["faulty_runs"] for r in rows)))
    save_json("exp_baselines.json", dict(
        note="SIMULATED DATA. Same six features, 60%-lit gate and run-wise split (40 train / 20 test "
             "satellites) as train_eval.py; mean +/- std over 5 dataset seeds; all fitting and "
             "hyper-parameter choices on training runs only. Window metrics on decided test windows; "
             "run-level counts use the 3-consecutive-window alarm rule, summed over the 5 seeds.",
        seeds=SEEDS, size_definition=__doc__.split("Model size in bytes")[1].split("Writes")[0].strip(),
        summary=summary, per_seed={str(s): per[s] for s in SEEDS}))
    for m in METHODS:
        s = summary[m]
        print(f"{LABELS[m]:34s} P {fmt(s['precision'])}  R {fmt(s['recall'])}  F1 {fmt(s['f1'])}  "
              f"bytes {s['model_bytes']}  FA runs {s['false_alarm_runs_total']}/{s['healthy_runs_total']}")

    plt = plt_setup()
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    yy = np.arange(len(METHODS))[::-1]
    f1 = np.array([summary[m]["f1"] for m in METHODS])
    ax.barh(yy, f1[:, 0], xerr=f1[:, 1], height=0.55, color=C1, error_kw=dict(ecolor=TEXT2, lw=1, capsize=3))
    for yi, m, v in zip(yy, METHODS, f1):
        b = summary[m]["model_bytes"]
        bs = f"{b[0]} B" if len(b) == 1 else f"{min(b)}-{max(b)} B"
        ax.text(min(v[0] + v[1] + 0.02, 1.02), yi, f"F1 {v[0]:.3f}  |  {bs}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(yy, [LABELS[m] for m in METHODS]); ax.set_xlim(0, 1.35); ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel("F1 on decided test windows (mean +/- std, 5 seeds)"); ax.grid(axis="y", visible=False)
    ax.set_title("Baselines on the same features and split (simulated data)", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp_baselines.png"), dpi=130)


if __name__ == "__main__":
    main()
