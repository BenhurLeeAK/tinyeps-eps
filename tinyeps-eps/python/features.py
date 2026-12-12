"""Window features shared by the Python reference and the C implementation (core/tinyeps.c).

Window = W samples (50 x 5 s = 250 s), stride S samples.

Step 1 - per-panel statistics over the window (5 panels x 3 = 15 numbers):
    maxV_k [V], maxI_k [100 mA], meanI_k [100 mA]
  'max' is what makes tumbling harmless: in 250 s every healthy panel swings past the Sun,
  so its window-max is high; a failed panel's window-max stays low.

Step 2 - six permutation-invariant features fed to the linear (LDA) model:
    0 min_k maxV_k     3 mean_k maxI_k
    1 min_k maxI_k     4 min_k meanI_k
    2 mean_k maxV_k    5 mean_k meanI_k
  A fault can hit ANY one of the 5 panels, and a linear model cannot say "any one panel is
  low" - but it can threshold the minimum across panels.

No-decision gate: a sample is "sunlit" if the best panel's current exceeds DARK_MA. If fewer than
LIT_MIN_FRAC of the window's samples are sunlit (eclipse entry/exit or deep eclipse) a healthy
panel has not had time to swing into the Sun, so the detector reports NO DECISION instead of a
verdict. (Without this gate, partly-eclipsed windows caused most false alarms in simulation.)

Explanation (no ML needed, 100% traceable): the weakest panel = argmin_k maxI_k, and its
fault type: maxV below 1.0 V -> PANEL FAILURE (output collapsed);
              maxV 1.0-3.4 V  -> CELL FAILURE (one of two series cells dead);
              otherwise       -> degraded output.
"""
import numpy as np

W = 50
STRIDE = 25
DARK_MA = 40.0
LIT_MIN_FRAC = 0.6
N_FEAT = 6
FEATURE_NAMES = ["min_maxV", "min_maxI", "mean_maxV", "mean_maxI", "min_meanI", "mean_meanI"]
PANEL_NAMES = ["+X", "+Y", "+Z", "-X", "-Z"]
V_PANEL_FAIL = 1.0     # V
V_CELL_FAIL = 3.4      # V


def panel_stats(V, I):
    """V, I: (W,5) raw [mV, mA] -> maxV (V), maxI (100mA), meanI (100mA), each (5,)."""
    return V.max(axis=0) / 1000.0, I.max(axis=0) / 100.0, I.mean(axis=0) / 100.0


def aggregate(maxV, maxI, meanI):
    return np.array([maxV.min(), maxI.min(), maxV.mean(), maxI.mean(),
                     meanI.min(), meanI.mean()])


def window_features(V, I):
    maxV, maxI, meanI = panel_stats(V, I)
    dark = bool((I.max(axis=1) > DARK_MA).mean() < LIT_MIN_FRAC)
    return aggregate(maxV, maxI, meanI), dark


def explain(V, I):
    """Rule-based explanation of the weakest panel in a window."""
    maxV, maxI, meanI = panel_stats(V, I)
    k = int(np.argmin(maxI))
    v = maxV[k]
    if v < V_PANEL_FAIL:
        kind = "PANEL FAILURE"
    elif v < V_CELL_FAIL:
        kind = "CELL FAILURE"
    else:
        kind = "DEGRADED OUTPUT"
    return dict(panel=PANEL_NAMES[k], kind=kind, maxV_V=float(v), maxI_mA=float(maxI[k] * 100),
                median_maxI_mA=float(np.median(maxI) * 100))


def run_windows(run, w=W, stride=STRIDE):
    """Slide over one run -> X (n,6), y (n,), dark (n,), start index (n,)."""
    V, I, fault = run["V"], run["I"], run["fault"]
    X, y, dark, starts = [], [], [], []
    for s in range(0, len(V) - w + 1, stride):
        f, d = window_features(V[s:s + w], I[s:s + w])
        X.append(f)
        y.append(int(fault[s:s + w].mean() > 0.5))
        dark.append(d)
        starts.append(s)
    return np.array(X), np.array(y), np.array(dark), np.array(starts)


def dataset_windows(runs):
    Xs, ys, ds, rid, st = [], [], [], [], []
    for r, run in enumerate(runs):
        X, y, d, s = run_windows(run)
        Xs.append(X); ys.append(y); ds.append(d); st.append(s)
        rid.append(np.full(len(y), r))
    return (np.vstack(Xs), np.concatenate(ys), np.concatenate(ds),
            np.concatenate(rid), np.concatenate(st))


# ---- paper-style baseline features (10 window means of V and I; for comparison only) ----
def paper_style_features(run, w=W, stride=STRIDE):
    V, I, fault = run["V"], run["I"], run["fault"]
    X, y = [], []
    for s in range(0, len(V) - w + 1, stride):
        X.append(np.concatenate([V[s:s + w].mean(0), I[s:s + w].mean(0)]))
        y.append(int(fault[s:s + w].mean() > 0.5))
    return np.array(X), np.array(y)
