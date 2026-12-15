"""Secure-return guard: accept or reject a data-center return plan with the fitted reduced-order model (``sfr``).

A plan is a list of sites, each dict(mw, t_trip, t_ret, ramp_s) (same keys as ``cosim`` sites). The grid side is
the operator re-dispatch (RTED every ``rted_interval`` s from ``rted_first``, tracking the measured load, base
points through the governors) and AGC with a regulation cap.

Rule (validation-based, see docs/secure_return_region.md): accept if, from the first return on,
    model max |df|   <= df_limit_hz   - model_err_hz - bus_spread_hz
    model max RoCoF  <= rocof_limit   - rocof_err
The margins are the largest held-out errors of the model against ANDES (frequency-model fit). This is not a formal proof; it is
only as good as the validation it rests on, and must be re-validated per system.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import sfr


@dataclass
class GuardConfig:
    df_limit_hz: float = 0.3          # DC re-trip threshold used in all studies (UPS logic)
    model_err_hz: float = 0.026       # Frequency-model fit: largest held-out |error| of return-window max |df| (IEEE 39)
    bus_spread_hz: float = 0.047      # Frequency-model fit: largest worst-bus minus mean-bus |df| in the return window
    rocof_limit_hz_s: float = 0.5
    rocof_err_hz_s: float = 0.051     # Frequency-model fit: largest held-out |error| of return-window RoCoF
    rted_interval: float = 300.0
    agc_cap_mw: float = 43.0          # Frequency-model fit: median per-run AGC cap on IEEE 39 (1 % of load)
    dt: float = 0.2
    tail_s: float = 300.0             # simulate this long after the last return ends
    rocof_window_s: float = 0.5

    @property
    def df_accept_hz(self) -> float:
        return self.df_limit_hz - self.model_err_hz - self.bus_spread_hz

    @property
    def rocof_accept_hz_s(self) -> float:
        return self.rocof_limit_hz_s - self.rocof_err_hz_s


def plan_inputs(t: np.ndarray, sites: list[dict], rted_first: float, rted_interval: float):
    """dP_load (MW, vs pre-trip) and the RTED base-point change u_rd for a plan (re-trips not modelled)."""
    dP, _ = sfr.trip_return_inputs(t, sites, None)
    dt = float(t[1] - t[0])
    u = sfr.rted_tracking(t, dP, interval=rted_interval, ramp_s=dt, t0=rted_first)
    return dP, u


def evaluate(plans: list[list[dict]], p: "sfr.SFRParams", cfg: GuardConfig = GuardConfig(),
             rted_first: float | list[float] = 460.0, chunk: int = 400,
             horizon: float | None = None, t_from: float | list[float] | None = None) -> dict:
    """Batch-evaluate plans. ``rted_first``: first re-dispatch after the trip (absolute s), one or per plan.
    Plans are simulated ``chunk`` at a time to bound memory. ``horizon`` caps the simulated time (a site whose
    return starts after it stays tripped). ``t_from`` overrides the start of the checked window (default: the
    plan's first return).

    Returns arrays: df_max_return, rocof_max_return, accept, and the thresholds used.
    """
    n = len(plans)
    rf = np.broadcast_to(np.asarray(rted_first, dtype=float), (n,))
    t_end = max(max(s["t_ret"] + s["ramp_s"] for s in pl) for pl in plans) + cfg.tail_s
    if horizon is not None:
        t_end = min(t_end, float(horizon))
    tf = None if t_from is None else np.broadcast_to(np.asarray(t_from, dtype=float), (n,))
    t = np.arange(0.0, t_end + cfg.dt / 2, cfg.dt)
    pc = sfr.SFRParams(**{**p.as_dict(), "reg_up": cfg.agc_cap_mw, "reg_dn": cfg.agc_cap_mw})
    k = max(1, int(round(cfg.rocof_window_s / cfg.dt)))
    dfm = np.zeros(n)
    rcm = np.zeros(n)
    for a in range(0, n, chunk):
        idx = range(a, min(n, a + chunk))
        L = np.zeros((len(idx), t.size))
        U = np.zeros_like(L)
        t_from = np.zeros(len(idx))
        for j, i in enumerate(idx):
            L[j], U[j] = plan_inputs(t, plans[i], rf[i], cfg.rted_interval)
            t_from[j] = min(s["t_ret"] for s in plans[i]) if tf is None else tf[i]
        df = sfr.simulate_fast(pc, t, L, U)
        r = np.zeros_like(df)
        r[:, k:] = (df[:, k:] - df[:, :-k]) / (k * cfg.dt)
        m = t[None, :] >= t_from[:, None]
        dfm[a:a + len(idx)] = np.where(m, np.abs(df), 0.0).max(axis=1)
        rcm[a:a + len(idx)] = np.where(m, np.abs(r), 0.0).max(axis=1)
    accept = (dfm <= cfg.df_accept_hz) & (rcm <= cfg.rocof_accept_hz_s)
    return dict(df_max_return=dfm, rocof_max_return=rcm, accept=accept, df_accept_hz=cfg.df_accept_hz,
                rocof_accept_hz_s=cfg.rocof_accept_hz_s)


def check(plan: list[dict], p: "sfr.SFRParams", cfg: GuardConfig = GuardConfig(), rted_first: float = 460.0) -> dict:
    """Single plan: dict(accept, df_max_return, rocof_max_return, reason)."""
    e = evaluate([plan], p, cfg, rted_first)
    out = {k: (v[0].item() if isinstance(v, np.ndarray) else v) for k, v in e.items()}
    reasons = []
    if out["df_max_return"] > cfg.df_accept_hz:
        reasons.append(f"predicted |df| {out['df_max_return']:.3f} Hz > {cfg.df_accept_hz:.3f} Hz")
    if out["rocof_max_return"] > cfg.rocof_accept_hz_s:
        reasons.append(f"predicted RoCoF {out['rocof_max_return']:.3f} Hz/s > {cfg.rocof_accept_hz_s:.3f} Hz/s")
    out["reason"] = "; ".join(reasons) if reasons else "within limits"
    return out
