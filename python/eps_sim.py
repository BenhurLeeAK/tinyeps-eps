"""
eps_sim.py - Synthetic CubeSat EPS (solar-panel) telemetry generator.

This is a PHYSICS-INSPIRED SIMULATOR, not real flight data. It mimics the setup
described in Jara Cespedes et al., Applied Sciences 12(17):8634 (2022): a 1U CubeSat
with panels on +X, +Y, +Z, -X, -Z, no attitude control (slow tumble), 400 km LEO
(92.6 min period), 5 s telemetry sampling, voltage + current per panel.

Fault types (injected, permanent from a random onset):
  1 = panel failure : the panel output collapses (open/short) -> V~0, I~0 even when lit
  2 = cell failure  : one of the two series cells is dead   -> V ~ halves, I very low
Labels come from the injector (ground truth), not from thresholds.

TEST-ONLY (out-of-distribution) fault types, never drawn at random and never used for training;
they exist only for python/exp_ood_faults.py:
  3 = partial shading      : part of the panel is shadowed -> I drops to 40-70 %, V almost unchanged
  4 = gradual degradation  : I falls linearly from 100 % at onset to 30-60 % at the end of the run,
                             V to 85-95 %
Optional knobs for the sensitivity study (python/exp_sensitivity.py); defaults reproduce the
original simulator bit-for-bit (same random draws in the same order):
  noise_pct : extra Gaussian sensor noise, std = noise_pct % of full scale (4900 mV, 480 mA),
              drawn from a separate RNG stream so all other draws are unchanged
  ecl_frac  : force the eclipse fraction of the orbit (default: uniform 0 .. 0.38)
  severity  : scale fault depth; multiplier m becomes 1 - severity * (1 - m); 1.0 = nominal
"""
import numpy as np

DT_S = 5.0                      # telemetry sample period [s]
ORBIT_S = 92.6 * 60.0           # orbital period [s]
SPIN_DEG_S = np.array([3.0, 3.0, 3.0])   # ~3 deg/s on each axis (paper: free tumble)
PANEL_NORMALS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1]], float)
PANEL_NAMES = ["+X", "+Y", "+Z", "-X", "-Z"]


def _rot_matrix(axis, angle):
    """Rodrigues rotation matrices for arrays of angles (N,) about a unit axis."""
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3)[None] * c + s * K[None] + (1 - c) * np.outer(a, a)[None]


def _random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def generate_run(seed, n_orbits=3, fault_type=None, noise_pct=0.0, ecl_frac=None, severity=1.0):
    """Return dict with V [mV] (N,5), I [mA] (N,5), per-sample fault label, lit flag, meta."""
    rng = np.random.default_rng(seed)
    n = int(n_orbits * ORBIT_S / DT_S)
    t = np.arange(n) * DT_S

    # --- geometry: free tumble (independent rate about each body axis) + Sun ----
    rates = np.deg2rad(SPIN_DEG_S * rng.uniform(0.7, 1.3, size=3))
    ex, ey, ez = np.eye(3)
    R_t = np.einsum("nij,njk,nkl->nil", _rot_matrix(ex, rates[0] * t),
                    _rot_matrix(ey, rates[1] * t), _rot_matrix(ez, rates[2] * t))
    R0 = _random_rotation(rng)
    sun_inertial = rng.normal(size=3)
    sun_inertial /= np.linalg.norm(sun_inertial)
    sun_body = np.einsum("nji,j->ni", R_t, R0.T @ sun_inertial)   # (N,3)
    cosang = sun_body @ PANEL_NORMALS.T                 # (N,5)

    # --- eclipse (depends on beta angle -> fraction varies per run) -------------
    ecl_draw = rng.uniform(0.0, 0.38)          # always drawn to keep the RNG sequence fixed
    ecl_frac = ecl_draw if ecl_frac is None else float(ecl_frac)
    phase = (t / ORBIT_S + rng.uniform()) % 1.0
    eclipse = np.abs(phase - 0.5) < ecl_frac / 2
    lit = np.clip(cosang, 0, None) * (~eclipse)[:, None]          # illumination 0..1

    # --- per-satellite calibration differences + slow thermal drift -------------
    v_max = rng.normal(4900, 80)                        # mV, open-circuit-ish
    i_sc = rng.normal(480, 20)                          # mA at full illumination
    gain_i = rng.normal(1.0, 0.03, size=5)
    gain_v = rng.normal(1.0, 0.01, size=5)
    drift = 1.0 - 0.03 * np.sin(2 * np.pi * (t / ORBIT_S) + rng.uniform(0, 6.28))[:, None]

    V = v_max * gain_v * drift * (1 - np.exp(-lit / 0.05))
    I = i_sc * gain_i * lit

    # --- fault injection -------------------------------------------------------
    if fault_type is None:
        fault_type = int(rng.choice([0, 1, 2], p=[0.55, 0.225, 0.225]))
    fault = np.zeros(n, dtype=bool)
    i_loss = np.zeros(n)                # 1 - current multiplier on the bad panel (ground truth depth)
    bad_panel = -1
    onset = n
    sev = lambda m: 1.0 - severity * (1.0 - m)
    if fault_type != 0:
        bad_panel = int(rng.integers(0, 5))
        onset = int(rng.uniform(0.3, 0.75) * n)
        fault[onset:] = True
        if fault_type == 1:
            mv, mi = sev(rng.uniform(0.0, 0.05)), sev(rng.uniform(0.0, 0.03))
        elif fault_type == 2:
            mv, mi = sev(rng.uniform(0.45, 0.55)), sev(rng.uniform(0.04, 0.12))
        elif fault_type == 3:      # TEST-ONLY: partial shading
            mv, mi = sev(rng.uniform(0.92, 1.0)), sev(rng.uniform(0.4, 0.7))
        elif fault_type == 4:      # TEST-ONLY: gradual degradation (linear ramp to the end of the run)
            ramp = np.linspace(0.0, 1.0, n - onset)
            mv = 1.0 - ramp * (1.0 - sev(rng.uniform(0.85, 0.95)))
            mi = 1.0 - ramp * (1.0 - sev(rng.uniform(0.3, 0.6)))
        else:
            raise ValueError(f"unknown fault_type {fault_type}")
        V[onset:, bad_panel] *= mv
        I[onset:, bad_panel] *= mi
        i_loss[onset:] = 1.0 - mi

    # --- sensor noise + quantisation (12-bit-ish V in mV, 4 mA I steps) ---------
    V = V + rng.normal(0, 25, V.shape)
    I = I + rng.normal(0, 4, I.shape)
    if noise_pct > 0:
        rx = np.random.default_rng([seed, 7919])
        V = V + rx.normal(0, 4900 * noise_pct / 100, V.shape)
        I = I + rx.normal(0, 480 * noise_pct / 100, I.shape)
    V = np.clip(V, 0, None)
    I = np.clip(I, 0, None)
    V = np.round(V)
    I = np.round(I / 4.0) * 4.0

    return dict(V=V, I=I, fault=fault, lit=lit, eclipse=eclipse, fault_type=fault_type,
                bad_panel=bad_panel, onset=onset, seed=seed, t=t, ecl_frac=ecl_frac, i_loss=i_loss)


def generate_dataset(n_runs=60, seed0=1000, n_orbits=3):
    return [generate_run(seed0 + k, n_orbits=n_orbits) for k in range(n_runs)]
