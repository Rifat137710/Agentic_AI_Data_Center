# %% [markdown]
# # Module verification: scenario generator, reduced-order frequency model and data-center return load model
# Independent of the feasibility-study run. Module sources are embedded below and written to
# /kaggle/working/src/dcreturn. Source of truth: src/dcreturn/ in the repo
# (this file is generated from them; do not edit the embedded copies).

# %%
import os

SRC = {}
SRC["__init__.py"] = r''''''

SRC["scenarios.py"] = r'''"""Scenario generator: multi-site data-center (DC) loss-and-return scenarios.

A scenario is a list of sites. Each site has a bus, a size, a backup type and a
return plan (delay after the trip, ramp duration). The three backup archetypes
follow the NERC 1,500 MW incident review (Jan 2025) and Jimenez-Ruiz & Milano
(arXiv 2505.16575):

* ``static_ups``  - battery UPS, returns automatically after voltage recovery,
                    after a short delay (typ. 10-50 s), often near-step.
* ``drups``       - rotary UPS + diesel; transfer back is manual (minutes-hours).
* ``dip_count``   - dip-counting protection (e.g. 3 dips in 60 s) locks the site
                    on backup until a manual transfer back (minutes-hours).

All distribution parameters below are ASSUMPTIONS for the risk study: they are
ranges consistent with the sources above, not measured values. They live in
``BACKUP_TYPES`` so a sensitivity run can change them in one place.

Usage
-----
>>> rng = np.random.default_rng(2026)
>>> sc = sample_scenario(rng, n_sites=5, total_mw=1500)
>>> frac = connection_fraction(sc, t=np.arange(0, 3600.0))   # (T, n_sites) in [0, 1]
>>> design = factorial_design(n=64, seed=2026)               # space-filling risk-assessment design
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np

# Load buses of the IEEE 39-bus case (MATPOWER/ANDES numbering) that carry load.
IEEE39_LOAD_BUSES = (3, 4, 7, 8, 12, 15, 16, 18, 20, 21, 23, 24, 25, 26, 27, 28, 29, 31, 39)

# Return-delay distributions per backup type, seconds after the trip.
#   kind "uniform": U(lo, hi); kind "lognormal": median, sigma (of log), clipped to [lo, hi].
# Ramp: duration (s) for the site to go from 0 to full load once it starts returning.
BACKUP_TYPES = {
    "static_ups": dict(delay=dict(kind="uniform", lo=10.0, hi=50.0),
                       ramp=dict(kind="uniform", lo=0.0, hi=10.0),
                       manual=False),
    "drups":      dict(delay=dict(kind="lognormal", median=1200.0, sigma=0.8, lo=300.0, hi=7200.0),
                       ramp=dict(kind="uniform", lo=60.0, hi=900.0),
                       manual=True),
    "dip_count":  dict(delay=dict(kind="lognormal", median=1800.0, sigma=0.8, lo=300.0, hi=10800.0),
                       ramp=dict(kind="uniform", lo=0.0, hi=600.0),
                       manual=True),
}


@dataclass
class Site:
    name: str
    bus: int
    mw: float
    backup: str
    t_trip: float      # s, when the site leaves the grid
    delay: float       # s after t_trip when it starts returning
    ramp_s: float      # s to go from 0 to full load (0 = step)
    pf: float = 0.98

    @property
    def t_ret(self) -> float:
        return self.t_trip + self.delay


@dataclass
class Scenario:
    sites: list[Site]
    t_redispatch: float = 300.0       # operator re-dispatch time (s)
    seed: int | None = None
    meta: dict = field(default_factory=dict)

    @property
    def total_mw(self) -> float:
        return float(sum(s.mw for s in self.sites))

    def to_records(self) -> list[dict]:
        return [dict(asdict(s), t_ret=s.t_ret) for s in self.sites]


def _draw(rng: np.random.Generator, spec: dict) -> float:
    if spec["kind"] == "uniform":
        return float(rng.uniform(spec["lo"], spec["hi"]))
    if spec["kind"] == "lognormal":
        x = float(rng.lognormal(np.log(spec["median"]), spec["sigma"]))
        return float(np.clip(x, spec.get("lo", 0.0), spec.get("hi", np.inf)))
    raise ValueError(f"unknown distribution kind {spec['kind']!r}")


def split_mw(rng: np.random.Generator, total_mw: float, n: int, min_mw: float = 50.0,
             concentration: float = 2.0) -> np.ndarray:
    """Random site sizes summing to ``total_mw`` (Dirichlet), each >= ``min_mw``."""
    if n * min_mw > total_mw:
        raise ValueError("total_mw too small for n sites at min_mw")
    w = rng.dirichlet(concentration * np.ones(n))
    return min_mw + w * (total_mw - n * min_mw)


def sample_scenario(rng: np.random.Generator, n_sites: int = 3, total_mw: float = 900.0,
                    mix: dict[str, float] | None = None, buses: Sequence[int] = IEEE39_LOAD_BUSES,
                    t_trip: float = 100.0, trip_spread_s: float = 0.0,
                    t_redispatch: float = 300.0, backup_types: dict | None = None) -> Scenario:
    """Draw one scenario.

    mix: probabilities of each backup type (default: 0.6 static UPS, 0.2 DRUPS, 0.2 dip-counting).
    trip_spread_s: sites leave within [t_trip, t_trip + spread] (reclosing sequence); 0 = simultaneous.
    """
    bt = backup_types or BACKUP_TYPES
    mix = mix or {"static_ups": 0.6, "drups": 0.2, "dip_count": 0.2}
    kinds = list(mix)
    p = np.array([mix[k] for k in kinds], dtype=float)
    p /= p.sum()
    chosen_buses = rng.choice(np.asarray(buses), size=n_sites, replace=n_sites > len(buses))
    sizes = split_mw(rng, total_mw, n_sites, min_mw=min(50.0, 0.5 * total_mw / n_sites))
    sites = []
    for i in range(n_sites):
        kind = str(rng.choice(kinds, p=p))
        tt = t_trip + (rng.uniform(0.0, trip_spread_s) if trip_spread_s > 0 else 0.0)
        sites.append(Site(name=f"DC{i + 1}", bus=int(chosen_buses[i]), mw=float(sizes[i]), backup=kind,
                          t_trip=float(tt), delay=_draw(rng, bt[kind]["delay"]),
                          ramp_s=_draw(rng, bt[kind]["ramp"])))
    return Scenario(sites=sites, t_redispatch=t_redispatch)


def connection_fraction(sc: Scenario, t: np.ndarray) -> np.ndarray:
    """Planned connection fraction l_i(t) in [0, 1], shape (len(t), n_sites). No re-trips."""
    t = np.asarray(t, dtype=float)[:, None]
    tt = np.array([s.t_trip for s in sc.sites])[None, :]
    tr = np.array([s.t_ret for s in sc.sites])[None, :]
    rs = np.array([s.ramp_s for s in sc.sites])[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        ramp = np.where(rs > 0, np.clip((t - tr) / np.where(rs > 0, rs, 1.0), 0.0, 1.0),
                        (t >= tr).astype(float))
    return np.where(t < tt, 1.0, ramp)


def load_mw(sc: Scenario, t: np.ndarray) -> np.ndarray:
    """Aggregate planned DC load (MW) at times t."""
    mw = np.array([s.mw for s in sc.sites])
    return connection_fraction(sc, t) @ mw


# ---------------------------------------------------------------------------
# Space-filling factorial design for the risk maps.
# ---------------------------------------------------------------------------
FACTORS = {
    # name: (low, high, kind)   kind: "int" | "float" | "log"
    "n_sites":      (3, 10, "int"),
    "total_mw":     (300.0, 1500.0, "float"),
    "share_static": (0.0, 1.0, "float"),    # fraction of sites that are static UPS; rest split DRUPS/dip
    "ramp_scale":   (0.1, 10.0, "log"),     # multiplies every drawn ramp duration
    "t_redispatch": (120.0, 600.0, "float"),
    "native_scale": (0.6, 1.0, "float"),    # system load level (inertia/headroom proxy)
}


def factorial_design(n: int = 64, seed: int = 2026, factors: dict | None = None) -> list[dict]:
    """Scrambled Sobol design over ``FACTORS`` (falls back to Latin hypercube if Sobol is unavailable)."""
    from scipy.stats import qmc

    fac = factors or FACTORS
    names = list(fac)
    try:
        u = qmc.Sobol(d=len(names), scramble=True, seed=seed).random(n)
    except Exception:  # noqa: BLE001
        u = qmc.LatinHypercube(d=len(names), seed=seed).random(n)
    rows = []
    for k in range(n):
        r = {}
        for j, name in enumerate(names):
            lo, hi, kind = fac[name]
            x = u[k, j]
            if kind == "log":
                r[name] = float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo))))
            elif kind == "int":
                r[name] = int(np.floor(lo + x * (hi - lo + 1 - 1e-9)))
            else:
                r[name] = float(lo + x * (hi - lo))
        r["design_id"] = k
        r["seed"] = seed * 1000 + k
        rows.append(r)
    return rows


def scenario_from_design(row: dict, buses: Sequence[int] = IEEE39_LOAD_BUSES) -> Scenario:
    """Turn one design row into a Scenario (deterministic given row['seed'])."""
    rng = np.random.default_rng(row["seed"])
    s = row["share_static"]
    mix = {"static_ups": s, "drups": (1 - s) / 2, "dip_count": (1 - s) / 2}
    if s >= 1.0:
        mix = {"static_ups": 1.0}
    sc = sample_scenario(rng, n_sites=row["n_sites"], total_mw=row["total_mw"], mix=mix,
                         buses=buses, t_redispatch=row["t_redispatch"])
    for site in sc.sites:
        site.ramp_s *= row["ramp_scale"]
    sc.seed = row["seed"]
    sc.meta = dict(row)
    return sc
'''

SRC["sfr.py"] = r'''"""Reduced-order centre-of-inertia (COI) frequency model and secure-return region scan.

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
'''

SRC["dc_load.py"] = r'''"""Return-transient load model of one data-center facility (for the risk assessment; the feasibility study uses constant power).

Grid-side active and reactive power, as fractions of the facility's rated IT+cooling load:

    p(t) = (1 + beta) * l(t) + p_rech(t) + p_mot(t)
    q(t) = tan(acos(pf)) * (1 + beta) * l(t) + q_mot(t)

* l(t)       planned connection fraction (0 while on backup, ramp/step on return,
             optionally split into UPS blocks reconnecting at staggered times).
* beta       UPS conversion losses (online/double-conversion UPS), ~0.03-0.06.
* p_rech(t)  battery RECHARGE demand after return (Jimenez-Ruiz & Milano, arXiv
             2505.16575, "CHARGING" mode: p_grid = (1+beta) p_DC + p_UPS until the
             stored energy is back to e_max). The battery only bridges the gap until
             the backup generator picks up (``t_bridge_s``), so the energy to restore
             is p_rated * min(t_out, t_bridge). Recharge runs at ``k_rech`` of rated
             power until that energy is restored, then stops.
* p_mot, q_mot  optional cooling-motor re-acceleration transient (motors ~30 % of
             load per Jimenez-Ruiz & Milano). Only matters when motors coasted down
             (no seamless transfer). Modelled as a decaying pulse on the RMS time scale.

The NUMBERS in ``DCLoadParams`` are assumptions to be calibrated against open EMT
data-center models (e.g. the Dartmouth generic EMT model, arXiv 2611.10179). They
are deliberately kept in one dataclass so sensitivity runs can sweep them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DCLoadParams:
    pf: float = 0.98
    beta: float = 0.04             # UPS losses (fraction of IT load)
    k_rech: float = 0.10           # recharge power, fraction of rated power
    t_bridge_s: float = 30.0       # battery carries load until backup gens start
    n_blocks: int = 1              # UPS blocks inside the facility
    block_gap_s: float = 0.0       # stagger between blocks (Jimenez-Ruiz fix: ~1 s steps)
    motor_frac: float = 0.30       # cooling share of load
    motor_reaccel: bool = False    # True if motors coast down and re-accelerate on return
    k_acc_p: float = 0.5           # extra P during re-acceleration, per unit of motor load
    k_acc_q: float = 2.0           # extra Q during re-acceleration, per unit of motor load
    tau_acc_s: float = 2.0         # decay time of the re-acceleration pulse


def _ramp(t: np.ndarray, t0: float, dur: float) -> np.ndarray:
    if dur <= 0:
        return (t >= t0).astype(float)
    return np.clip((t - t0) / dur, 0.0, 1.0)


def connection(t: np.ndarray, t_trip: float, t_conn: float, ramp_s: float, prm: DCLoadParams) -> np.ndarray:
    """l(t): 1 before the trip, 0 on backup, then blocks return (each with its own ramp)."""
    t = np.asarray(t, dtype=float)
    n = max(1, int(prm.n_blocks))
    back = np.zeros_like(t)
    for b in range(n):
        back += _ramp(t, t_conn + b * prm.block_gap_s, ramp_s) / n
    return np.where(t < t_trip, 1.0, back)


def facility_profile(t: np.ndarray, t_trip: float, t_conn: float, ramp_s: float = 0.0,
                     prm: DCLoadParams | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Grid-side (p, q) fractions of rated load for one trip-and-return of one facility."""
    prm = prm or DCLoadParams()
    t = np.asarray(t, dtype=float)
    l = connection(t, t_trip, t_conn, ramp_s, prm)
    p = (1.0 + prm.beta) * l
    q = np.tan(np.arccos(prm.pf)) * (1.0 + prm.beta) * l

    # battery recharge: energy (in rated-power seconds) used while bridging
    t_out = max(0.0, t_conn - t_trip)
    e_used = min(t_out, prm.t_bridge_s)
    if prm.k_rech > 0 and e_used > 0:
        # recharge starts per block as it reconnects; each block restores its share
        n = max(1, int(prm.n_blocks))
        dur = e_used / prm.k_rech
        for b in range(n):
            t0 = t_conn + b * prm.block_gap_s
            on = (t >= t0) & (t < t0 + dur)
            p = p + on * prm.k_rech / n

    if prm.motor_reaccel and prm.motor_frac > 0:
        n = max(1, int(prm.n_blocks))
        for b in range(n):
            t0 = t_conn + b * prm.block_gap_s
            env = np.where(t >= t0, np.exp(-(t - t0) / prm.tau_acc_s), 0.0) / n
            p = p + prm.motor_frac * prm.k_acc_p * env
            q = q + prm.motor_frac * prm.k_acc_q * env
    return p, q


def recharge_energy_mwh(mw: float, t_out_s: float, prm: DCLoadParams | None = None) -> float:
    """Extra energy drawn after return for battery recharge (MWh), ignoring charger losses."""
    prm = prm or DCLoadParams()
    return mw * min(t_out_s, prm.t_bridge_s) / 3600.0


def peak_overshoot(prm: DCLoadParams | None = None) -> float:
    """Peak grid demand right after full return, as a fraction of pre-trip demand (1 + beta)."""
    prm = prm or DCLoadParams()
    extra = prm.k_rech + (prm.motor_frac * prm.k_acc_p if prm.motor_reaccel else 0.0)
    return (1.0 + prm.beta + extra) / (1.0 + prm.beta)
'''

os.makedirs("/kaggle/working/src/dcreturn", exist_ok=True)
for name, code in SRC.items():
    with open(os.path.join("/kaggle/working/src/dcreturn", name), "w") as fh:
        fh.write(code)
print("wrote", list(SRC))

# %%
import sys
import time

import numpy as np

sys.path.insert(0, "/kaggle/working/src")
for _m in [m for m in sys.modules if m == "dcreturn" or m.startswith("dcreturn.")]:
    del sys.modules[_m]   # re-import fresh copies on re-runs
from dcreturn import dc_load, scenarios, sfr  # noqa: E402

OUT = "/kaggle/working/module_verification"
import os  # noqa: E402

os.makedirs(OUT, exist_ok=True)
RESULTS = {}


def check(name, cond, info=""):
    RESULTS[name] = bool(cond)
    print(("PASS " if cond else "FAIL ") + name, info)


# %% [markdown]
# ## 1. Scenario generator

# %%
rng = np.random.default_rng(2026)
sc = scenarios.sample_scenario(rng, n_sites=5, total_mw=1500.0)
for r in sc.to_records():
    print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()})
check("sizes sum to total", abs(sc.total_mw - 1500.0) < 1e-6, sc.total_mw)
t = np.arange(0.0, 4 * 3600.0, 1.0)
fr = scenarios.connection_fraction(sc, t)
check("fraction in [0,1]", (fr.min() >= 0) and (fr.max() <= 1))
check("all on before trip", np.all(fr[t < 100.0] == 1.0))
check("all off right after trip", np.all(fr[(t > 100.0) & (t < 105.0)] == 0.0))
design = scenarios.factorial_design(n=64, seed=2026)
sc_a = scenarios.scenario_from_design(design[7])
sc_b = scenarios.scenario_from_design(design[7])
check("design size", len(design) == 64)
check("design deterministic", sc_a.to_records() == sc_b.to_records())
check("n_sites in range", all(3 <= d["n_sites"] <= 10 for d in design))
kinds = [s.backup for d in design for s in scenarios.scenario_from_design(d).sites]
print("backup counts:", {k: kinds.count(k) for k in set(kinds)})

# %% [markdown]
# ## 2. Reduced-order frequency model

# %%
p = sfr.SFRParams()
dt = 0.05
t = np.arange(0.0, 300.0, dt)
dP = 900.0 * (t >= 10.0)           # +900 MW load step at 10 s
# (a) linear: RK4 batch simulation vs scipy lsim (with AGC, no limits)
y_rk = sfr.simulate(p, t, dP)["df"][0]
y_ls = sfr.lsim_linear(p, t, dP)
err = np.abs(y_rk - y_ls).max()
check("RK4 == lsim (linear, AGC on)", err < 2e-3, f"max err {err:.2e} Hz")
# (b) closed-form step nadir (no AGC)
p0 = sfr.SFRParams(Ki=0.0)
y0 = sfr.lsim_linear(p0, t, dP)
nad_cf, t_cf = sfr.step_nadir_no_agc(p0, 900.0)
nad_sim = y0.min()
check("closed-form nadir == simulation", abs(nad_cf - nad_sim) < 2e-3, f"cf {nad_cf:.4f} sim {nad_sim:.4f} Hz at {t_cf:.1f} s")
check("steady state -dP/(D+K) (no AGC)", abs(y0[-1] + 900.0 / p0.beta) < 2e-3, f"{y0[-1]:.4f} vs {-900 / p0.beta:.4f}")
# (c) AGC restores frequency
t6 = np.arange(0.0, 600.0, dt)
y6 = sfr.lsim_linear(p, t6, 900.0 * (t6 >= 10.0))
check("AGC restores df -> 0", abs(y6[-1]) < 0.01, f"df(600 s) = {y6[-1]:.4f} Hz (Ki={p.Ki})")
# (d) saturation: AGC capped
ps = sfr.SFRParams(reg_up=46.0, reg_dn=46.0)
sim_s = sfr.simulate(ps, t, -dP)
check("AGC cap respected", np.abs(sim_s["p_agc"]).max() <= 46.0 + 1e-6, f"max |p_agc| {np.abs(sim_s['p_agc']).max():.2f}")
check("capped AGC leaves offset", sim_s["df"][0, -1] > 0.05, f"df end {sim_s['df'][0, -1]:.3f} Hz")

# %% [markdown]
# ## 3. Fit test (recover known parameters from a noisy synthetic trace)

# %%
true = sfr.SFRParams(M=1200.0, D=150.0, K=3300.0, Tg=6.0, Ki=0.0008)
ysyn = sfr.lsim_linear(true, t, dP) + np.random.default_rng(1).normal(0, 2e-4, t.size)
fit, res = sfr.fit_params(t, ysyn, dP, p0=sfr.SFRParams())
for n in ("M", "D", "K", "Tg", "Ki"):
    print(n, round(getattr(true, n), 5), "->", round(getattr(fit, n), 5))
rel = max(abs(getattr(fit, n) / getattr(true, n) - 1) for n in ("M", "K", "Tg"))
check("fit recovers M, K, Tg within 10%", rel < 0.10, f"max rel err {rel:.3f}")

# %% [markdown]
# ## 4. Secure-return region (900 MW, reference event: trip at 100 s, re-dispatch at 300 s)

# %%
pe = sfr.SFRParams(reg_up=46.0, reg_dn=46.0)
delays = np.array([30, 60, 120, 180, 230, 260, 300, 330, 400, 500, 600, 900], dtype=float)
ramps = np.array([0, 5, 10, 30, 60, 120, 300, 600], dtype=float)
t0 = time.time()
reg = sfr.scan_region(pe, 900.0, delays, ramps, t_trip=100.0, rted_interval=300.0, rd_ramp_s=60.0,
                      limits=sfr.Limits(df_hz=0.3, rocof_hz_s=0.5))
print(f"scan of {delays.size * ramps.size} cases in {time.time() - t0:.1f} s")
import pandas as pd  # noqa: E402

print("max |df| (Hz) on return; rows = delay after trip (s), cols = ramp (s)")
print(pd.DataFrame(reg["max_abs_df"].round(3), index=delays.astype(int), columns=ramps.astype(int)).to_string())
print("secure (|df| <= 0.3 Hz, RoCoF <= 0.5 Hz/s):")
print(pd.DataFrame(reg["secure"].astype(int), index=delays.astype(int), columns=ramps.astype(int)).to_string())
print("min secure ramp per delay:", dict(zip(delays.astype(int), sfr.min_secure_ramp(reg))))
check("slowest ramp never worse than a step", np.all(reg["max_abs_df"][:, -1] <= reg["max_abs_df"][:, 0] + 1e-6))
# stagger: same 900 MW as 3 blocks 60 s apart
reg3 = sfr.scan_region(pe, 900.0, delays, ramps, t_trip=100.0, n_blocks=3, gap_s=60.0)
check("3-block stagger beats one step block", np.all(reg3["max_abs_df"][:, 0] <= reg["max_abs_df"][:, 0] + 1e-6))
# value of information: same scan with the return schedule announced to the operator
rega = sfr.scan_region(pe, 900.0, delays, ramps, t_trip=100.0, announced=True)
print("secure cells: measured", int(reg["secure"].sum()), "| 3 blocks", int(reg3["secure"].sum()),
      "| announced", int(rega["secure"].sum()), "of", reg["secure"].size)
print("announced, max |df|:")
print(pd.DataFrame(rega["max_abs_df"].round(3), index=delays.astype(int), columns=ramps.astype(int)).to_string())
np.savez_compressed(os.path.join(OUT, "region_900mw.npz"), **{k: v for k, v in reg.items()})

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(1, 2, figsize=(11, 4), dpi=110)
for a, r, ttl in ((ax[0], reg, "one block"), (ax[1], reg3, "3 blocks, 60 s apart")):
    im = a.imshow(r["max_abs_df"], origin="lower", aspect="auto", cmap="viridis")
    a.contour(r["secure"].astype(float), levels=[0.5], colors="w")
    a.set_xticks(range(ramps.size), ramps.astype(int))
    a.set_yticks(range(delays.size), delays.astype(int))
    a.set_xlabel("ramp duration (s)")
    a.set_ylabel("return delay after trip (s)")
    a.set_title(f"max |df| on return, 900 MW, {ttl}")
    fig.colorbar(im, ax=a, label="Hz")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "region_900mw.png"))
print("saved", os.path.join(OUT, "region_900mw.png"))

# %% [markdown]
# ## 5. DC return load model

# %%
prm = dc_load.DCLoadParams()
t = np.arange(0.0, 1200.0, 0.1)
pp, qq = dc_load.facility_profile(t, t_trip=100.0, t_conn=400.0, ramp_s=0.0, prm=prm)
_trap = getattr(np, "trapezoid", None) or np.trapz
extra = _trap(pp - (1 + prm.beta) * dc_load.connection(t, 100.0, 400.0, 0.0, prm), t) * 300.0 / 3600.0
check("recharge energy matches", abs(extra - dc_load.recharge_energy_mwh(300.0, 300.0, prm)) < 0.01,
      f"{extra:.3f} vs {dc_load.recharge_energy_mwh(300.0, 300.0, prm):.3f} MWh for 300 MW")
check("peak overshoot", abs(pp.max() / (1 + prm.beta) - dc_load.peak_overshoot(prm)) < 1e-9, f"{dc_load.peak_overshoot(prm):.3f}")
prm2 = dc_load.DCLoadParams(n_blocks=10, block_gap_s=1.0, motor_reaccel=True)
p2, q2 = dc_load.facility_profile(t, 100.0, 400.0, 0.0, prm2)
l2 = dc_load.connection(t, 100.0, 400.0, 0.0, prm2)
after = t >= 400.0
t_full = t[after][np.argmax(l2[after] >= 1.0 - 1e-9)] - 400.0
check("blocks spread the return over ~9 s", 8.9 <= t_full <= 9.1, f"{t_full:.1f} s")
print("max p, q with motor re-acceleration:", round(p2.max(), 3), round(q2.max(), 3))

# %%
print("\nSUMMARY:", sum(RESULTS.values()), "/", len(RESULTS), "passed")
for k, v in RESULTS.items():
    if not v:
        print("  FAILED:", k)
