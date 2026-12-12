"""
train_eval.py - train the on-board LDA detector on simulated EPS telemetry and evaluate it.

Usage:  python train_eval.py            (writes ../results/metrics.json, model.json, figures)

All numbers are on SIMULATED data (see eps_sim.py). They show the method works in
principle and let us compare design choices; they are NOT flight performance.
"""
import json, os, struct
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

from eps_sim import generate_dataset
from features import (dataset_windows, paper_style_features, run_windows, explain,
                      W, STRIDE, FEATURE_NAMES)

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)
N_RUNS, N_TRAIN = 60, 40


def prf(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return dict(precision=round(float(pr), 4), recall=round(float(rc), 4), f1=round(float(f1), 4))


def fold_model(scaler, lda):
    """Fold StandardScaler + LDA into  score = w.x + b  (float32-friendly)."""
    w = lda.coef_[0] / scaler.scale_
    b = float(lda.intercept_[0] - np.sum(lda.coef_[0] * scaler.mean_ / scaler.scale_))
    return w.astype(np.float32), np.float32(b)


def evaluate_seed(seed0):
    runs = generate_dataset(N_RUNS, seed0=seed0)
    X, y, dark, rid, st = dataset_windows(runs)
    tr, te, ok = rid < N_TRAIN, rid >= N_TRAIN, ~dark
    sc = StandardScaler().fit(X[tr & ok])
    lda = LDA().fit(sc.transform(X[tr & ok]), y[tr & ok])
    p = lda.predict(sc.transform(X[ok & te]))
    ours = prf(y[ok & te], p)

    # naive baseline on the same simulated runs (10 window means -> PCA2 -> LDA / OC-SVM), no gating
    base = [paper_style_features(r) for r in runs]
    Xb = np.vstack([b[0] for b in base]); yb = np.concatenate([b[1] for b in base])
    rb = np.concatenate([np.full(len(b[1]), i) for i, b in enumerate(base)])
    # (a) random 70/30 split like the paper (windows from one run leak into both sets)
    rng = np.random.default_rng(0); idx = rng.permutation(len(yb)); cut = int(0.7 * len(yb))
    a, b_ = idx[:cut], idx[cut:]
    s2 = StandardScaler().fit(Xb[a]); pca = PCA(2).fit(s2.transform(Xb[a]))
    f = lambda Z: pca.transform(s2.transform(Z))
    base_rand = prf(yb[b_], LDA().fit(f(Xb[a]), yb[a]).predict(f(Xb[b_])))
    # (b) run-wise split (honest: unseen 'satellites')
    a2, b2 = rb < N_TRAIN, rb >= N_TRAIN
    s3 = StandardScaler().fit(Xb[a2]); pca3 = PCA(2).fit(s3.transform(Xb[a2]))
    f3 = lambda Z: pca3.transform(s3.transform(Z))
    base_run = prf(yb[b2], LDA().fit(f3(Xb[a2]), yb[a2]).predict(f3(Xb[b2])))
    ocsvm = OneClassSVM(nu=0.2, gamma="scale").fit(f3(Xb[a2 & (yb == 0)]))
    po = (ocsvm.predict(f3(Xb[b2])) == -1).astype(int)
    base_oc = prf(yb[b2], po)
    return runs, (X, y, dark, rid, st), (sc, lda), dict(
        ours_runwise=ours, naive_mean_lda_random_split=base_rand,
        naive_mean_lda_runwise=base_run, naive_mean_ocsvm_runwise=base_oc,
        coverage_decided_windows=round(float(ok[te].mean()), 4),
        anomalous_fraction=round(float(y.mean()), 4))


def latency_and_explanations(runs, sc, lda, w, b, confirm=3):
    """Time from fault onset to alarm (needs `confirm` consecutive decided positive windows),
    false alarms/hour on healthy runs, and explanation correctness."""
    lat, miss, fa_hours, fa_count, ex_ok, ex_n, kind_ok = [], 0, 0.0, 0, 0, 0, 0
    kinds = {1: "PANEL FAILURE", 2: "CELL FAILURE"}
    for run in runs[N_TRAIN:]:
        X, y, dark, starts = run_windows(run)
        score = X @ w + b
        pos = (score > 0) & ~dark
        alarm_idx = None; streak = 0
        for i, flag in enumerate(pos):
            streak = streak + 1 if flag else (0 if not dark[i] else streak)
            if streak >= confirm and (run["fault_type"] == 0 or starts[i] + W > run["onset"]):
                alarm_idx = i; break
        if run["fault_type"] == 0:
            fa_hours += len(run["V"]) * 5 / 3600
            fa_count += int(alarm_idx is not None)
        else:
            if alarm_idx is None:
                miss += 1
            else:
                s = starts[alarm_idx]
                lat.append((s + W - run["onset"]) * 5 / 60.0)
                e = explain(run["V"][s:s + W], run["I"][s:s + W])
                ex_n += 1
                ex_ok += int(e["panel"] == ["+X", "+Y", "+Z", "-X", "-Z"][run["bad_panel"]])
                kind_ok += int(e["kind"] == kinds[run["fault_type"]])
    return dict(
        faulty_test_runs=len(lat) + miss, missed_runs=miss,
        latency_min_median=round(float(np.median(lat)), 1) if lat else None,
        latency_min_p90=round(float(np.percentile(lat, 90)), 1) if lat else None,
        false_alarm_runs=fa_count, healthy_hours_simulated=round(fa_hours, 1),
        explanation_panel_correct=round(ex_ok / max(ex_n, 1), 3),
        explanation_kind_correct=round(kind_ok / max(ex_n, 1), 3))


def bitflip_study(X, y, dark, rid, w, b):
    """Exhaustively flip every single bit of the 7 float32 model parameters and re-score."""
    te = (rid >= N_TRAIN) & ~dark
    Xt, yt = X[te], y[te]
    params = np.concatenate([w, [b]]).astype(np.float32)
    base_f1 = prf(yt, (Xt @ params[:6] + params[6] > 0).astype(int))["f1"]
    res = []
    for pi in range(7):
        for bit in range(32):
            q = params.copy()
            u = q.view(np.uint32); u[pi] ^= np.uint32(1 << bit)
            with np.errstate(all="ignore"):
                s = Xt @ q[:6].astype(np.float64) + float(q[6])
            pred = np.where(np.isnan(s), 0, s > 0).astype(int)
            res.append((pi, bit, prf(yt, pred)["f1"]))
    f1s = np.array([r[2] for r in res]); bits = np.array([r[1] for r in res])
    groups = {"mantissa_low(0-15)": bits < 16, "mantissa_high(16-22)": (bits >= 16) & (bits < 23),
              "exponent(23-30)": (bits >= 23) & (bits < 31), "sign(31)": bits == 31}
    out = dict(baseline_f1=base_f1, n_single_bit_flips=len(res),
               frac_flips_f1_drop_gt_0p05=round(float((f1s < base_f1 - 0.05).mean()), 3),
               worst_f1=round(float(f1s.min()), 3))
    for g, m in groups.items():
        out[f"by_bit_group_{g}"] = dict(n=int(m.sum()),
                                        frac_harmful=round(float((f1s[m] < base_f1 - 0.05).mean()), 3),
                                        mean_f1=round(float(f1s[m].mean()), 3))
    return out, res


def export_model(w, b):
    d = dict(window=W, stride=STRIDE, features=FEATURE_NAMES, w=[float(x) for x in w], b=float(b),
             note="score = w.x + b ; fault if score > 0 ; x = six window features (see features.py)")
    json.dump(d, open(os.path.join(OUT, "model.json"), "w"), indent=2)


def figures(runs, sc, lda, w, b, bit_res):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # example faulty test run: min-panel max current score trace + detection
    run = next(r for r in runs[N_TRAIN:] if r["fault_type"] == 2)
    X, y, dark, st = run_windows(run)
    score = X @ w + b
    t = (st + W) * 5 / 60
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    ax[0].plot(run["t"] / 60, run["I"][:, run["bad_panel"]], lw=.5, label="faulty panel I [mA]")
    ax[0].plot(run["t"] / 60, run["I"].max(axis=1), lw=.5, alpha=.6, label="best panel I [mA]")
    ax[0].axvline(run["onset"] * 5 / 60, color="r", ls="--", label="fault onset"); ax[0].legend(fontsize=7)
    ax[0].set_ylabel("current [mA]")
    ax[1].plot(t, np.where(dark, np.nan, score), ".-", ms=3); ax[1].axhline(0, color="k", lw=.5)
    ax[1].axvline(run["onset"] * 5 / 60, color="r", ls="--"); ax[1].set_ylabel("detector score (>0 = fault)")
    ax[1].set_xlabel("time [min]"); fig.suptitle("Simulated cell-failure run (gaps = eclipse, no decision)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "example_run.png"), dpi=130); plt.close(fig)
    # bit flip F1 by bit position
    f1 = np.array([r[2] for r in bit_res]).reshape(7, 32)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.imshow(f1, aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set_xlabel("flipped bit (0 = LSB ... 31 = sign)"); ax.set_ylabel("parameter (w0..w5, b)")
    ax.set_title("F1 after a single bit flip in each model parameter (yellow = harmless)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "bitflip_f1.png"), dpi=130); plt.close(fig)


def main():
    # robustness over 5 independent simulated datasets
    seeds = [1000, 2000, 3000, 4000, 5000]
    per = [evaluate_seed(s)[3] for s in seeds]
    keys = ["ours_runwise", "naive_mean_lda_random_split", "naive_mean_lda_runwise",
            "naive_mean_ocsvm_runwise"]
    summary = {k: {m: [round(float(np.mean([p[k][m] for p in per])), 3),
                       round(float(np.std([p[k][m] for p in per])), 3)]
                   for m in ["precision", "recall", "f1"]} for k in keys}
    summary["coverage_decided_windows_mean"] = round(float(np.mean([p["coverage_decided_windows"] for p in per])), 3)
    summary["anomalous_fraction_mean"] = round(float(np.mean([p["anomalous_fraction"] for p in per])), 3)

    # detailed study on seed 1000
    runs, (X, y, dark, rid, st), (sc, lda), _ = evaluate_seed(1000)
    w, b = fold_model(sc, lda)
    te = (rid >= N_TRAIN) & ~dark
    cm = confusion_matrix(y[te], (X[te] @ w + b > 0).astype(int)).tolist()
    lat = latency_and_explanations(runs, sc, lda, w.astype(np.float64), float(b))
    bits, bit_res = bitflip_study(X, y, dark, rid, w, b)
    export_model(w, b)
    figures(runs, sc, lda, w.astype(np.float64), float(b), bit_res)

    metrics = dict(note="ALL NUMBERS ARE ON SIMULATED DATA", n_runs=N_RUNS, n_train_runs=N_TRAIN,
                   window_samples=W, stride_samples=STRIDE,
                   mean_std_over_5_datasets=summary)
    metrics["seed1000_confusion_matrix"] = dict(layout="[[TN,FP],[FN,TP]]", values=cm)
    metrics["seed1000_latency_explanations"] = lat
    metrics["seed1000_bitflip_study"] = bits
    json.dump(metrics, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
