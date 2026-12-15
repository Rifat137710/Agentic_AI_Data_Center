"""Reduced-order centre-of-inertia (COI) frequency model and secure-return region scan.

Model (all in MW, Hz, s; deviations from the pre-event operating point):

    M  d(df)/dt   = p_gov + p_agc + u_rd(t) - dP_load(t) - D * df
    Tg d(p_gov)/dt = -K * df - p_gov                         (aggregate droop governor)
       d(p_agc)/dt = -Ki * beta * df                          (AGC integral on ACE, single area)

    M    = 2 H S / f0        [MW s / Hz]   system inertia
    K    = S_gov / (R f0)    [MW / Hz]     aggregate governor gain
    beta = D + K             [MW / Hz]     frequency bias
    u_rd(t)  operator re-dispatch (base-point change), dP_load(t) DC load change.

Nonlinear options (used by ``simulate``, not by the linear transfer function):
    p_agc clipped to [-reg_dn, reg_up] (anti-windup), and
    p_gov + p_agc clipped to [-head_dn, head_up] (governor headroom).

Option ``via_gov=True`` (as in the ANDES co-simulation, where the RTED sets TGOV1 pref0 and AGC sets paux0):
the set-points pass through the governor lag instead of entering the power balance directly,

    M  d(df)/dt   = p_gov - dP_load(t) - D * df
    Tg d(p_gov)/dt = -K * df + u_rd(t) + p_agc - p_gov

This extends the COI template of Gupta & Kekatos (arXiv 2609.18888): many sites
with different delays/ramps (superposition), an AGC integral state, an operator
re-dispatch input and reserve/headroom saturation. Location effects are NOT in
this model; that is what the ANDES validation is for.

Default parameters are placeholders until they are fitted to the feasibility-study ANDES traces
with ``fit_params``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

F0 = 60.0


@dataclass
class SFRParams:
    M: float = 1450.0        # MW s/Hz  (H = 5 s on 8,700 MVA)
    D: float = 100.0         # MW/Hz    load damping
    K: float = 2900.0        # MW/Hz    8,700 MW / (0.05 * 60)
    Tg: float = 5.0          # s        aggregate governor/turbine lag
    Ki: float = 0.01         # 1/s      AGC integral gain on beta*df (time constant ~ 1/Ki)
    reg_up: float = np.inf   # MW       regulation reserve (AGC cap)
    reg_dn: float = np.inf
    head_up: float = np.inf  # MW       governor + AGC upward headroom
    head_dn: float = np.inf
    via_gov: bool = False    # set-points (u_rd, p_agc) act through the governor lag (ANDES co-sim)

    @property
    def beta(self) -> float:
        return self.D + self.K

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Linear model
# ---------------------------------------------------------------------------
def ss_matrices(p: SFRParams):
    """State x = [df, p_gov, p_agc]; inputs u = [dP_load, u_rd]; output df."""
    if p.via_gov:
        A = np.array([[-p.D / p.M, 1.0 / p.M, 0.0],
                      [-p.K / p.Tg, -1.0 / p.Tg, 1.0 / p.Tg],
                      [-p.Ki * p.beta, 0.0, 0.0]])
        B = np.array([[-1.0 / p.M, 0.0],
                      [0.0, 1.0 / p.Tg],
                      [0.0, 0.0]])
    else:
        A = np.array([[-p.D / p.M, 1.0 / p.M, 1.0 / p.M],
                      [-p.K / p.Tg, -1.0 / p.Tg, 0.0],
                      [-p.Ki * p.beta, 0.0, 0.0]])
        B = np.array([[-1.0 / p.M, 1.0 / p.M],
                      [0.0, 0.0],
                      [0.0, 0.0]])
    C = np.array([[1.0, 0.0, 0.0]])
    Dm = np.zeros((1, 2))
    return A, B, C, Dm


def lsim_linear(p: SFRParams, t: np.ndarray, dP_load: np.ndarray, u_rd: np.ndarray | None = None) -> np.ndarray:
    """Linear (no saturation) response df(t) via scipy.signal.lsim."""
    from scipy.signal import StateSpace, lsim

    u_rd = np.zeros_like(dP_load) if u_rd is None else u_rd
    sys = StateSpace(*ss_matrices(p))
    _, y, _ = lsim(sys, U=np.column_stack([dP_load, u_rd]), T=t)
    return np.asarray(y).reshape(-1)


def step_nadir_no_agc(p: SFRParams, dP: float) -> tuple[float, float]:
    """Closed form for a load STEP dP (MW) with Ki = 0, no limits.

    df(s) = -dP (1 + s Tg) / (s [M Tg s^2 + (M + D Tg) s + D + K])
    Returns (extreme df in Hz, time of extreme in s); steady state is -dP/(D+K).
    """
    a2, a1, a0 = p.M * p.Tg, p.M + p.D * p.Tg, p.D + p.K
    wn = np.sqrt(a0 / a2)
    zeta = a1 / (2.0 * np.sqrt(a0 * a2))
    dss = -dP / a0
    if zeta >= 1.0:
        return dss, np.inf          # overdamped: monotone, extreme = steady state
    wd = wn * np.sqrt(1.0 - zeta ** 2)
    # df(t) = dss * [1 - e^{-zeta wn t} (cos wd t + c sin wd t)],  c = (zeta wn - wn^2 Tg) / wd
    c = (zeta * wn - wn ** 2 * p.Tg) / wd
    # extreme = first zero of the derivative; located on a fine grid over 1.5 half-periods
    tt = np.linspace(1e-4, np.pi / wd * 1.5, 20001)
    y = dss * (1.0 - np.exp(-zeta * wn * tt) * (np.cos(wd * tt) + c * np.sin(wd * tt)))
    k = int(np.argmax(np.abs(y)))
    return float(y[k]), float(tt[k])


# ---------------------------------------------------------------------------
# Nonlinear batch simulation (RK4, vectorised over scenarios)
# ---------------------------------------------------------------------------
def simulate(p: SFRParams, t: np.ndarray, dP_load: np.ndarray, u_rd: np.ndarray | None = None) -> dict:
    """Simulate a batch. dP_load, u_rd: shape (B, T) or (T,). Fixed-step RK4 on the grid t.

    Inputs are held piecewise-linear between grid points. Returns arrays of shape (B, T):
    df, p_gov, p_agc and the boolean agc_sat.
    """
    t = np.asarray(t, dtype=float)
    L = np.atleast_2d(np.asarray(dP_load, dtype=float))
    U = np.zeros_like(L) if u_rd is None else np.atleast_2d(np.asarray(u_rd, dtype=float))
    Bn, T = L.shape
    x = np.zeros((Bn, 3))
    out = {k: np.zeros((Bn, T)) for k in ("df", "p_gov", "p_agc")}
    sat = np.zeros((Bn, T), dtype=bool)

    def clip_state(x):
        x[:, 2] = np.clip(x[:, 2], -p.reg_dn, p.reg_up)
        return x

    def f(x, l, u):
        df, pg, pa = x[:, 0], x[:, 1], x[:, 2]
        if p.via_gov:
            pm = np.clip(pg, -p.head_dn, p.head_up)
            ddf = (pm - l - p.D * df) / p.M
            dpg = (-p.K * df + u + pa - pg) / p.Tg
        else:
            pm = np.clip(pg + pa, -p.head_dn, p.head_up)
            ddf = (pm + u - l - p.D * df) / p.M
            dpg = (-p.K * df - pg) / p.Tg
        dpa = -p.Ki * p.beta * df
        # anti-windup: stop integrating into the cap
        dpa = np.where((pa >= p.reg_up) & (dpa > 0), 0.0, dpa)
        dpa = np.where((pa <= -p.reg_dn) & (dpa < 0), 0.0, dpa)
        return np.column_stack([ddf, dpg, dpa])

    for k in range(T):
        out["df"][:, k], out["p_gov"][:, k], out["p_agc"][:, k] = x[:, 0], x[:, 1], x[:, 2]
        sat[:, k] = (x[:, 2] >= p.reg_up - 1e-9) | (x[:, 2] <= -p.reg_dn + 1e-9)
        if k == T - 1:
            break
        h = t[k + 1] - t[k]
        l0, l1 = L[:, k], L[:, k + 1]
        u0, u1 = U[:, k], U[:, k + 1]
        lm, um = 0.5 * (l0 + l1), 0.5 * (u0 + u1)
        k1 = f(x, l0, u0)
        k2 = f(x + 0.5 * h * k1, lm, um)
        k3 = f(x + 0.5 * h * k2, lm, um)
        k4 = f(x + h * k3, l1, u1)
        x = clip_state(x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4))
    out["agc_sat"] = sat
    return out


def rocof(t: np.ndarray, df: np.ndarray, window_s: float = 0.5) -> np.ndarray:
    """RoCoF (Hz/s) as the slope over a sliding window (measurement-like)."""
    h = float(t[1] - t[0])
    n = max(1, int(round(window_s / h)))
    df = np.atleast_2d(df)
    r = np.zeros_like(df)
    r[:, n:] = (df[:, n:] - df[:, :-n]) / (n * h)
    return r


def metrics(t: np.ndarray, sim: dict, t_from: float = 0.0, band_hz: float = 0.036) -> dict:
    """Per-scenario metrics after time t_from."""
    m = t >= t_from
    df = sim["df"][:, m]
    r = rocof(t, sim["df"])[:, m]
    h = float(t[1] - t[0])
    return dict(
        nadir=df.min(axis=1),
        zenith=df.max(axis=1),
        max_abs_df=np.abs(df).max(axis=1),
        max_rocof=np.abs(r).max(axis=1),
        s_outside_band=(np.abs(df) > band_hz).sum(axis=1) * h,
        agc_sat_s=sim["agc_sat"][:, m].sum(axis=1) * h,
    )


# ---------------------------------------------------------------------------
# Event inputs
# ---------------------------------------------------------------------------
def ramp01(t: np.ndarray, t0: float, dur: float) -> np.ndarray:
    if dur <= 0:
        return (t >= t0).astype(float)
    return np.clip((t - t0) / dur, 0.0, 1.0)


def trip_return_inputs(t: np.ndarray, sites: list[dict], t_rd: float | None, rd_mw: float | None = None,
                       rd_ramp_s: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    """dP_load and u_rd for a trip-and-return event.

    sites: dicts with mw, t_trip, t_ret, ramp_s. dP_load is relative to pre-trip load
    (negative while sites are out). The operator removes ``rd_mw`` of generation
    (default: all tripped MW) starting at t_rd over rd_ramp_s; t_rd=None means no re-dispatch.
    """
    dP = np.zeros_like(t)
    for s in sites:
        out_ = (t >= s["t_trip"]).astype(float)
        back = ramp01(t, s["t_ret"], s["ramp_s"])
        dP -= s["mw"] * out_ * (1.0 - back)
    u = np.zeros_like(t)
    if t_rd is not None:
        mw = sum(s["mw"] for s in sites) if rd_mw is None else rd_mw
        u = -mw * ramp01(t, t_rd, rd_ramp_s)
    return dP, u


def rted_tracking(t: np.ndarray, dP_load: np.ndarray, interval: float = 300.0, ramp_s: float = 60.0,
                  announced: bool = False, known_from: float = np.inf, t0: float = 0.0) -> np.ndarray:
    """Operator re-dispatch u_rd(t) that follows the load every ``interval`` s (RTED-like).

    At each dispatch time t_k (t0, t0+interval, ...) the base points move to the load change
    measured at t_k, ramped over ``ramp_s``. With ``announced=True`` and t_k >= ``known_from``
    (e.g. the trip time: returns are scheduled only after the sites have left), the target is
    instead the mean PLANNED load over the coming interval: the shared-schedule case.
    The trip itself is never forecast.
    """
    t = np.asarray(t, dtype=float)
    dP_load = np.asarray(dP_load, dtype=float)
    u = np.zeros_like(t)
    prev = 0.0
    tk = t0
    while tk <= t[-1]:
        if announced and tk >= known_from:
            m = (t >= tk) & (t < tk + interval)
            target = float(dP_load[m].mean()) if m.any() else prev
        else:
            target = float(np.interp(tk, t, dP_load))
        if target != prev:
            u += (target - prev) * ramp01(t, tk, ramp_s)
            prev = target
        tk += interval
    return u


# ---------------------------------------------------------------------------
# Secure-return region: grid scan of (delay, ramp) per aggregate block
# ---------------------------------------------------------------------------
@dataclass
class Limits:
    df_hz: float = 0.3        # re-trip threshold used in the feasibility study (UPS +/-0.2-0.3 Hz)
    rocof_hz_s: float = 0.5
    band_s: float | None = None   # optional: max seconds outside band_hz
    band_hz: float = 0.036


def scan_region(p: SFRParams, mw: float, delays: np.ndarray, ramps: np.ndarray, *, t_trip: float = 100.0,
                rted_interval: float = 300.0, rd_ramp_s: float = 60.0, announced: bool = False,
                n_blocks: int = 1, gap_s: float = 0.0,
                limits: Limits = Limits(), t_end: float | None = None, dt: float = 0.05) -> dict:
    """Evaluate every (return delay, ramp duration) pair for ``mw`` returning in ``n_blocks``
    equal blocks spaced by ``gap_s`` (staggering). Delay is measured from the trip.

    The operator re-dispatches every ``rted_interval`` s to the measured load (``announced=False``)
    or to the announced return schedule (``announced=True``), see ``rted_tracking``.

    Returns dict of 2-D arrays (len(delays), len(ramps)): metrics and a boolean ``secure``.
    Only the return phase (t >= first return) is judged, so the trip itself does not count.
    """
    delays = np.asarray(delays, dtype=float)
    ramps = np.asarray(ramps, dtype=float)
    t_last = t_trip + delays.max() + ramps.max() + (n_blocks - 1) * gap_s
    t_end = t_end or (t_last + 240.0)
    t = np.arange(0.0, t_end + dt, dt)
    L, U, tret = [], [], []
    for d in delays:
        for r in ramps:
            sites = [dict(mw=mw / n_blocks, t_trip=t_trip, t_ret=t_trip + d + b * gap_s, ramp_s=r)
                     for b in range(n_blocks)]
            dP, _ = trip_return_inputs(t, sites, None)
            u = rted_tracking(t, dP, rted_interval, rd_ramp_s, announced=announced, known_from=t_trip)
            L.append(dP)
            U.append(u)
            tret.append(t_trip + d)
    sim = simulate(p, t, np.array(L), np.array(U))
    # judge only from the first return onward (per scenario)
    out = {k: np.zeros(len(L)) for k in ("max_abs_df", "max_rocof", "s_outside_band", "agc_sat_s")}
    r_all = rocof(t, sim["df"])
    for i, t0 in enumerate(tret):
        m = t >= t0
        out["max_abs_df"][i] = np.abs(sim["df"][i, m]).max()
        out["max_rocof"][i] = np.abs(r_all[i, m]).max()
        out["s_outside_band"][i] = (np.abs(sim["df"][i, m]) > limits.band_hz).sum() * dt
        out["agc_sat_s"][i] = sim["agc_sat"][i, m].sum() * dt
    shape = (len(delays), len(ramps))
    res = {k: v.reshape(shape) for k, v in out.items()}
    ok = (res["max_abs_df"] <= limits.df_hz) & (res["max_rocof"] <= limits.rocof_hz_s)
    if limits.band_s is not None:
        ok &= res["s_outside_band"] <= limits.band_s
    res["secure"] = ok
    res["delays"], res["ramps"] = delays, ramps
    return res


def min_secure_ramp(region: dict) -> np.ndarray:
    """For each delay, the shortest ramp (s) that is secure (NaN if none on the grid)."""
    ramps = region["ramps"]
    out = np.full(len(region["delays"]), np.nan)
    for i, row in enumerate(region["secure"]):
        idx = np.where(row)[0]
        if idx.size:
            out[i] = ramps[idx[0]]
    return out


# ---------------------------------------------------------------------------
# Fitting to ANDES traces (feasibility-study raw npz: freq_mean, pd_dc, pg_ams, ...)
# ---------------------------------------------------------------------------
def fit_params(t: np.ndarray, df_hz: np.ndarray, dP_load: np.ndarray, u_rd: np.ndarray | None = None,
               p0: SFRParams | None = None, fit=("M", "D", "K", "Tg", "Ki"), weights: np.ndarray | None = None):
    """Least-squares fit of the LINEAR model to an observed df trace (Hz).

    Fits log-parameters so they stay positive. Returns (SFRParams, scipy result).
    Use on a window without AGC saturation, or fit Ki separately.
    """
    from scipy.optimize import least_squares

    p0 = p0 or SFRParams()
    names = list(fit)
    x0 = np.log([getattr(p0, n) for n in names])
    w = np.ones_like(df_hz) if weights is None else weights

    def resid(x):
        p = replace(p0, **{n: float(np.exp(v)) for n, v in zip(names, x)})
        try:
            y = lsim_linear(p, t, dP_load, u_rd)
        except Exception:  # noqa: BLE001
            return 1e3 * np.ones_like(df_hz)
        return w * (y - df_hz)

    res = least_squares(resid, x0, method="trf", x_scale="jac", max_nfev=400)
    p = replace(p0, **{n: float(np.exp(v)) for n, v in zip(names, res.x)})
    return p, res


def fit_params_nl(t: np.ndarray, df_hz: np.ndarray, dP_load: np.ndarray, u_rd: np.ndarray,
                  p0: SFRParams, fit=("M", "D", "K", "Tg", "Ki"), mask: np.ndarray | None = None,
                  every: int = 5, max_nfev: int = 60):
    """Least-squares fit of the NONLINEAR model (``simulate``: AGC caps, headroom) to a batch of traces.

    df_hz, dP_load, u_rd: shape (B, T) on the grid t. ``mask`` (B, T) selects the samples that count (e.g. up
    to each run's own end); ``every`` thins the residual. Per-run AGC caps can be given as arrays in p0.reg_up /
    p0.reg_dn (shape (B,)). Fits log-parameters. Returns (SFRParams, scipy result).
    """
    from scipy.optimize import least_squares

    names = list(fit)
    x0 = np.log([getattr(p0, n) for n in names])
    m = np.ones_like(df_hz, dtype=bool) if mask is None else mask
    m = m[:, ::every]
    y = df_hz[:, ::every]

    def resid(x):
        p = replace(p0, **{n: float(np.exp(v)) for n, v in zip(names, x)})
        s = simulate_fast(p, t, dP_load, u_rd)[:, ::every]
        r = np.where(m, s - y, 0.0)
        r = np.where(np.isfinite(r), r, 10.0)
        return r.ravel()

    res = least_squares(resid, x0, method="trf", x_scale="jac", diff_step=0.02, max_nfev=max_nfev)
    p = replace(p0, **{n: float(np.exp(v)) for n, v in zip(names, res.x)})
    return p, res


# ---------------------------------------------------------------------------
# Fast batch simulation (numba if available): same equations and limits as ``simulate``
# ---------------------------------------------------------------------------
def _kernel_py(t, L, U, M, D, K, Tg, Ki, beta, rup, rdn, hup, hdn, via_gov, out):
    Bn, T = L.shape
    for b in range(Bn):
        x0 = 0.0
        x1 = 0.0
        x2 = 0.0
        for k in range(T):
            out[b, k] = x0
            if k == T - 1:
                break
            h = t[k + 1] - t[k]
            l0 = L[b, k]
            l1 = L[b, k + 1]
            u0 = U[b, k]
            u1 = U[b, k + 1]
            acc0 = 0.0
            acc1 = 0.0
            acc2 = 0.0
            y0, y1, y2 = x0, x1, x2
            for stage in range(4):
                if stage == 0:
                    lv, uv, w = l0, u0, 1.0
                elif stage == 3:
                    lv, uv, w = l1, u1, 1.0
                else:
                    lv, uv, w = 0.5 * (l0 + l1), 0.5 * (u0 + u1), 2.0
                if via_gov:
                    pm = min(max(y1, -hdn), hup)
                    d0 = (pm - lv - D * y0) / M
                    d1 = (-K * y0 + uv + y2 - y1) / Tg
                else:
                    pm = min(max(y1 + y2, -hdn), hup)
                    d0 = (pm + uv - lv - D * y0) / M
                    d1 = (-K * y0 - y1) / Tg
                d2 = -Ki * beta * y0
                if y2 >= rup[b] and d2 > 0:
                    d2 = 0.0
                if y2 <= -rdn[b] and d2 < 0:
                    d2 = 0.0
                acc0 += w * d0
                acc1 += w * d1
                acc2 += w * d2
                if stage < 2:
                    f = 0.5 * h
                else:
                    f = h
                if stage < 3:
                    y0, y1, y2 = x0 + f * d0, x1 + f * d1, x2 + f * d2
            x0 += h / 6.0 * acc0
            x1 += h / 6.0 * acc1
            x2 += h / 6.0 * acc2
            x2 = min(max(x2, -rdn[b]), rup[b])


try:  # pragma: no cover - depends on the environment
    from numba import njit as _njit

    _kernel = _njit(cache=False)(_kernel_py)
    HAVE_NUMBA = True
except Exception:  # noqa: BLE001
    _kernel = _kernel_py
    HAVE_NUMBA = False


def simulate_fast(p: SFRParams, t: np.ndarray, dP_load: np.ndarray, u_rd: np.ndarray | None = None) -> np.ndarray:
    """df only, shape (B, T). Same model as ``simulate``; compiled with numba when available."""
    t = np.ascontiguousarray(t, dtype=float)
    L = np.ascontiguousarray(np.atleast_2d(np.asarray(dP_load, dtype=float)))
    U = np.zeros_like(L) if u_rd is None else np.ascontiguousarray(np.atleast_2d(np.asarray(u_rd, dtype=float)))
    Bn = L.shape[0]
    rup = np.broadcast_to(np.asarray(p.reg_up, dtype=float), (Bn,)).copy()
    rdn = np.broadcast_to(np.asarray(p.reg_dn, dtype=float), (Bn,)).copy()
    out = np.zeros_like(L)
    _kernel(t, L, U, float(p.M), float(p.D), float(p.K), float(p.Tg), float(p.Ki), float(p.beta), rup, rdn,
            float(p.head_up), float(p.head_dn), bool(p.via_gov), out)
    return out
