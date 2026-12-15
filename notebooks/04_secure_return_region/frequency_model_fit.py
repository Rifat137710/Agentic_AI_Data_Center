# %% [markdown]
# # Secure-return region: fit the reduced-order COI frequency model to IEEE 39 ANDES runs, test on held-out runs
# Self-contained notebook: the required src/dcreturn modules are embedded below, followed by the study itself.
# The embedded copies are the module versions used for this run; the current versions are in src/dcreturn/. Intended for a Kaggle session with internet access.

# %%
import os
import subprocess
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"     # one thread per worker process
# Pinned: ltbams 1.3.0 + andes 2.0.0 fail even the plain AMS demo_AGC flow.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ltbams==1.1.1", "andes==1.10.1", "pypower"], check=True)

# %%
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

# NPCC 140-bus (AMS npcc_uced.xlsx): buses carrying >= 100 MW of load (65 buses;
# total load 30,350 MW, installed capacity 47,323 MW).
NPCC_LOAD_BUSES = (6, 7, 9, 11, 12, 14, 15, 16, 17, 18, 19, 20, 30, 31, 34, 35, 41, 42, 45, 47, 49, 51, 53, 55,
                   56, 57, 59, 61, 64, 65, 68, 71, 74, 78, 80, 88, 89, 90, 91, 93, 97, 101, 104, 105, 110, 111,
                   113, 115, 116, 117, 118, 119, 120, 124, 125, 126, 127, 128, 129, 130, 131, 132, 135, 136, 138)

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


# NPCC 140 (30.4 GW load): DC total scaled to a similar share of system load as the IEEE 39 range
# (IEEE 39: 300-1,500 MW of ~4.6 GW). Per-site size capped at 1,000 MW in scenario_from_design (study range).
FACTORS_NPCC = dict(FACTORS, total_mw=(1000.0, 7000.0, "float"))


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


def scenario_from_design(row: dict, buses: Sequence[int] = IEEE39_LOAD_BUSES,
                         max_site_mw: float = np.inf) -> Scenario:
    """Turn one design row into a Scenario (deterministic given row['seed']).

    max_site_mw: cap on the average site size; the total is reduced to n_sites * max_site_mw if needed
    (the reduced total is stored in sc.meta['total_mw_used'])."""
    rng = np.random.default_rng(row["seed"])
    s = row["share_static"]
    mix = {"static_ups": s, "drups": (1 - s) / 2, "dip_count": (1 - s) / 2}
    if s >= 1.0:
        mix = {"static_ups": 1.0}
    total = float(min(row["total_mw"], row["n_sites"] * max_site_mw))
    sc = sample_scenario(rng, n_sites=row["n_sites"], total_mw=total, mix=mix,
                         buses=buses, t_redispatch=row["t_redispatch"])
    for site in sc.sites:
        site.ramp_s *= row["ramp_scale"]
    sc.seed = row["seed"]
    sc.meta = dict(row, total_mw_used=total)
    return sc
'''

SRC["cosim.py"] = r'''"""Co-simulation harness: AMS RTED + AGC + ANDES TDS with N data-center (DC) sites.

Refactored from notebooks/01_feasibility_study/feasibility_study.py, with these changes:
* sites: any number of DC sites, each with its own bus, MW, trip time, return time and ramp
  (``cfg["sites"]``, list of dicts; see ``sites_from_scenario`` and ``sites_from_policy``).
* announced schedules are used by the RTED only once the trip has happened (the feasibility study leaked the
  planned trajectory into the t = 0 dispatch, before the trip).
* re-dispatch timing: RTED at t = 0 and then every ``rted_interval`` s from ``rted_first``
  (feasibility study: multiples of 300 s, i.e. rted_first = 300).
* PSS option ``pss="proper_filters"``: IEEEST kept on, its zero time constants A1..A6 replaced by
  small proper ones (docs/pss_diagnostics.md). ``"off"`` = feasibility-study setting, ``"case"`` = case data.
* metrics: base metrics + return-window metrics, per-DC re-trip counts, bus voltage range and an
  approximate (DC-flow) line loading.

Pinned: ltbams==1.1.1, andes==1.10.1 (newer versions fail the plain AMS demo_AGC flow).
Co-simulation skeleton adapted from LTB AMS examples/demonstration/demo_AGC.ipynb (GPL-3.0).
"""
from __future__ import annotations

import json
import os
import time
import traceback
from itertools import chain

import numpy as np
import pandas as pd

BASE = dict(
    case="ieee39",            # key of CASES
    seed=2026,
    total_time=1200,
    rted_interval=300,
    rted_first=300.0,         # first RTED after t = 0 (absolute s); then every rted_interval
    agc_interval=4,
    kp=0.1,
    ki=0.05,
    reg_frac=0.01,            # RegUp/RegDn requirement as fraction of load
    native_scale=0.8,         # native load = scale * case load (constant)
    sites=None,               # list of dict(name, bus, mw, t_trip, t_ret, ramp_s, pf)
    announced=False,          # RTED uses the planned DC trajectory (only after the trip) or measurement
    retrip=True,
    retrip_hz=0.3,
    retrip_delay=30.0,
    lockout_n=3,
    lockout_window=60.0,
    pss="off",                # "off" | "proper_filters" | "case"
    gov_limits="original",    # "original" or "removed" (demo setting)
    ftl_hz=0.054,             # EI-style frequency trigger limit for BAAL indicator
    eps1_hz=0.018,
    save_raw=True,
)

PSS_PROPER = dict(A1=0.02, A2=1e-4, A3=0.02, A4=1e-4, A5=0.02, A6=1e-4)


# --------------------------------------------------------------------------- cases
def _ams_patch_npcc(sp):
    """npcc_uced.xlsx (AMS 1.1.1) has an empty Area table while Bus.area points to 1..6 and SFR/SR/NSR
    have area None, so the RTED reserve constraints fail. One balancing area (as in ieee39_uced, where all
    buses are in AREA1 and the second SFR/SR row points to an empty AREA2)."""
    sp.add("Area", dict(idx="AREA1", name="AREA1"))
    sp.add("Area", dict(idx="AREA2", name="AREA2"))
    sp.Bus.area.v = ["AREA1"] * sp.Bus.n
    for m in (sp.SFR, sp.SR, sp.NSR):
        if m.n:
            m.area.v = (["AREA1", "AREA2"] * m.n)[:m.n]


def _andes_patch_npcc(sa, sp, pmax_mw):
    """andes npcc.xlsx: disable the scripted Line_2 trip/reclose (Toggle at 1.0/1.1 s); add frequency
    measurement at every generator bus and one ACEc. ACEc bias scaled from ieee39_full (-1.0 at 8,700 MW)
    by installed capacity (an assumption; NPCC data has no ACE model)."""
    if sa.Toggle.n:
        sa.Toggle.u.v = [0] * sa.Toggle.n
    have = set(sa.BusFreq.bus.v)
    gen_bus = sorted(set(sp.StaticGen.get(src="bus", attr="v", idx=sp.StaticGen.get_all_idxes())))
    for b in gen_bus:
        if b not in have:
            sa.add("BusFreq", dict(idx=f"BF_G{b}", bus=b))
            have.add(b)
    b0 = gen_bus[0]
    sa.add("ACEc", dict(idx="ACE_1", bus=b0, bias=-1.0 * pmax_mw / 8700.0, busf=f"BF_G{b0}"))


def _sync_npcc(sp, sa):
    """Make the dispatch limits of governed units match their TGOV1 limits (called after sa.setup()).

    AMS npcc_uced.xlsx has pmin = 0 and pmax up to 2.5x the machine rating (e.g. PV_8: pmax 1,536 MW on a
    600 MVA GENROU whose TGOV1 allows 180-600 MW), so the RTED dispatch cannot initialise the ANDES governors.
    For each StaticGen linked to a TGOV1 (sp.dyn.link): pmax <- VMAX, pmin <- VMIN (system-base pu after setup).
    Units without a governor are held at their t = 0 dispatch later (see _hold_ungoverned)."""
    link = sp.dyn.link
    rows = link[link["gov_idx"].notna() & link["gov_idx"].astype(bool)]
    gov = sa.TGOV1
    pos = {g: k for k, g in enumerate(gov.idx.v)}
    stg, lo_l, hi_l = [], [], []
    for s, g in zip(rows["stg_idx"], rows["gov_idx"]):
        if g in pos and gov.u.v[pos[g]]:
            stg.append(s)
            lo_l.append(float(gov.VMIN.v[pos[g]]))
            hi_l.append(float(gov.VMAX.v[pos[g]]))
    if not stg:
        return dict(n_governed=0)
    pmax0 = np.array(sp.StaticGen.get(src="pmax", attr="v", idx=stg), float)
    pmin0 = np.array(sp.StaticGen.get(src="pmin", attr="v", idx=stg), float)
    hi = np.minimum(pmax0, hi_l)
    # Three small units (PV_12 40 MW, PV_20 58 MW, PV_34 103 MW pmax) sit on 350-650 MVA machines whose TGOV1
    # VMIN (0.3 Sn) is above their whole dispatch range. For those, relax the governor VMIN to 0 instead.
    small = [k for k in range(len(stg)) if hi[k] < lo_l[k]]
    gov_small = [g for (s, g) in zip(rows["stg_idx"], rows["gov_idx"]) if s in {stg[k] for k in small}]
    if gov_small:
        gov.set(src="VMIN", idx=gov_small, attr="v", value=np.zeros(len(gov_small)))
        for k in small:
            lo_l[k] = 0.0
    lo = np.minimum(np.maximum(pmin0, lo_l), hi)
    sp.StaticGen.set(src="pmax", idx=stg, attr="v", value=hi)
    sp.StaticGen.set(src="pmin", idx=stg, attr="v", value=lo)
    pmax_all = float(np.sum(sp.StaticGen.get(src="pmax", attr="v", idx=sp.StaticGen.get_all_idxes()))) * 100
    return dict(n_governed=len(stg), vmin_relaxed=gov_small, pmax_cut_mw=round(float(np.sum(pmax0 - hi)) * 100),
                pmin_governed_mw=round(float(np.sum(lo)) * 100), pmax_total_after_mw=round(pmax_all))


def _hold_ungoverned(sp, maptab):
    """Fix units with no governor / DG / RenGen model at their t = 0 dispatch (pmin = pmax = pg).

    Their mechanical power cannot change in ANDES, so a later RTED that moves them (NPCC: PV_42 960 -> 0 MW at
    t = 300 s) never reaches the dynamics and breaks the AMS/ANDES power balance. Holding them at the t = 0 dispatch
    (the point ANDES was initialised from) leaves only units that can follow the dispatch to be re-dispatched."""
    free = (maptab["has_gov"].astype(bool) | maptab["has_dg"].astype(bool) | maptab["has_rg"].astype(bool))
    held = maptab.loc[~free, "stg_idx"].tolist()
    if held:
        pg = np.asarray(sp.RTED.get(src="pg", attr="v", idx=held), float)
        sp.StaticGen.set(src="pmin", idx=held, attr="v", value=pg)
        sp.StaticGen.set(src="pmax", idx=held, attr="v", value=pg)
    return held, float(np.sum(pg)) * 100 if held else 0.0


CASES = {
    "ieee39": dict(ams="ieee39/ieee39_uced.xlsx", andes="ieee39/ieee39_full.xlsx",
                   ams_patch=None, andes_patch=None, sync=None, load_model="const_power"),
    "npcc": dict(ams="npcc/npcc_uced.xlsx", andes="npcc/npcc.xlsx",
                 ams_patch=_ams_patch_npcc, andes_patch=_andes_patch_npcc, sync=_sync_npcc,
                 # constant power collapses the weak area near bus 126 at t ~ 30 s under the economic dispatch
                 # (no PSS data in NPCC); constant impedance (the ANDES default) runs stable. See docs/risk_assessment.md.
                 load_model="const_impedance", hold_ungoverned=True),
}


# --------------------------------------------------------------------------- sites
def sites_from_policy(policy: str, buses=(4, 16, 26), mw=300.0, t_trip=100.0, t_ret=420.0,
                         stagger_gap=60.0, ramp_s=0.0, pf=0.98) -> list[dict]:
    """Feasibility-study policies as site lists: R0 (no trip), step, stagger, ramp."""
    out = []
    for i, b in enumerate(buses):
        if policy == "R0":
            tt, tr, rs = np.inf, np.inf, 0.0
        elif policy == "step":
            tt, tr, rs = t_trip, t_ret, 0.0
        elif policy == "stagger":
            tt, tr, rs = t_trip, t_ret + i * stagger_gap, ramp_s
        elif policy == "ramp":
            tt, tr, rs = t_trip, t_ret, ramp_s
        else:
            raise ValueError(policy)
        out.append(dict(name=f"DC{i + 1}", bus=int(b), mw=float(mw), t_trip=float(tt), t_ret=float(tr),
                        ramp_s=float(rs), pf=pf))
    return out


def sites_from_scenario(sc) -> list[dict]:
    """dcreturn.scenarios.Scenario -> site list."""
    return [dict(name=s.name, bus=int(s.bus), mw=float(s.mw), t_trip=float(s.t_trip), t_ret=float(s.t_ret),
                 ramp_s=float(s.ramp_s), pf=float(s.pf)) for s in sc.sites]


def planned_fraction(sites, t):
    """Planned connection fraction per site at time t (no re-trips)."""
    out = np.ones(len(sites))
    for i, s in enumerate(sites):
        if t < s["t_trip"]:
            continue
        if t < s["t_ret"]:
            out[i] = 0.0
        elif s["ramp_s"] <= 0:
            out[i] = 1.0
        else:
            out[i] = min(1.0, (t - s["t_ret"]) / s["ramp_s"])
    return out


class ReturnWrapper:
    """Planned trajectory + Milano-style UPS re-trip / delayed auto return / dip-count lockout."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.sites = cfg["sites"]
        n = len(self.sites)
        self.trip_until = np.full(n, -np.inf)
        self.trip_log = [[] for _ in range(n)]
        self.locked = np.zeros(n, dtype=bool)
        self.events = []

    def fraction(self, t):
        f = planned_fraction(self.sites, t)
        for i in range(len(f)):
            if self.locked[i] or t < self.trip_until[i]:
                f[i] = 0.0
        return f

    def check(self, t, frac_now, df_hz):
        if not self.cfg["retrip"]:
            return
        for i, dfi in enumerate(df_hz):
            if frac_now[i] > 0 and abs(dfi) > self.cfg["retrip_hz"]:
                self.trip_until[i] = t + self.cfg["retrip_delay"]
                self.trip_log[i].append(t)
                recent = [x for x in self.trip_log[i] if t - x <= self.cfg["lockout_window"]]
                if len(recent) >= self.cfg["lockout_n"]:
                    self.locked[i] = True
                self.events.append(dict(t=t, dc=i, df=float(dfi), locked=bool(self.locked[i])))


# --------------------------------------------------------------------------- build
def build(cfg):
    import ams
    import andes

    sites = cfg["sites"]
    case = CASES[cfg.get("case", "ieee39")]
    sp = ams.load(ams.get_case(case["ams"]), setup=False, no_output=True)
    if case["ams_patch"]:
        case["ams_patch"](sp)
    mva = 100.0
    dc_idx = []
    for s in sites:
        q_ratio = np.tan(np.arccos(s["pf"]))
        sp.add("PQ", dict(idx=s["name"], name=s["name"], bus=s["bus"], p0=s["mw"] / mva,
                          q0=s["mw"] * q_ratio / mva))
        dc_idx.append(s["name"])
    sp.setup()
    sp.SFR.set(src="du", idx=sp.SFR.idx.v, attr="v", value=cfg["reg_frac"] * np.ones(sp.SFR.n))
    sp.SFR.set(src="dd", idx=sp.SFR.idx.v, attr="v", value=cfg["reg_frac"] * np.ones(sp.SFR.n))

    sa = sp.to_andes(addfile=andes.get_case(case["andes"]),
                     setup=False, no_output=True, default_config=True)
    if case["andes_patch"]:
        pmax_mw = float(np.sum(sp.StaticGen.get(src="pmax", attr="v", idx=sp.StaticGen.get_all_idxes()))) * mva
        case["andes_patch"](sa, sp, pmax_mw)
    bf_bus = list(sa.BusFreq.bus.v)
    for b in sorted({s["bus"] for s in sites}):
        if b not in bf_bus:
            sa.add("BusFreq", dict(idx=f"BF_B{b}", bus=b))
    sa.setup()
    if case.get("sync"):
        print("case sync:", case["sync"](sp, sa))
    sa.TDS.config.no_tqdm = True
    sa.TDS.config.criteria = 0
    if cfg["gov_limits"] == "removed":
        gov_idx = list(chain.from_iterable(m.idx.v for m in sa.TurbineGov.models.values()))
        sa.TurbineGov.set(src="VMAX", idx=gov_idx, attr="v", value=9999 * np.ones(sa.TurbineGov.n))
        sa.TurbineGov.set(src="VMIN", idx=gov_idx, attr="v", value=np.zeros(sa.TurbineGov.n))
    if sa.IEEEST.n > 0:
        if cfg["pss"] == "off":
            sa.IEEEST.set(src="u", idx=sa.IEEEST.idx.v, attr="v", value=np.zeros(sa.IEEEST.n))
        elif cfg["pss"] == "proper_filters":
            for k, v in PSS_PROPER.items():
                sa.IEEEST.set(src=k, idx=sa.IEEEST.idx.v, attr="v", value=np.full(sa.IEEEST.n, float(v)))
        elif cfg["pss"] != "case":
            raise ValueError(cfg["pss"])
    syg_idx = list(chain.from_iterable(m.idx.v for m in sa.SynGen.models.values()))
    sa.SynGen.set(src="ra", idx=syg_idx, attr="v", value=np.zeros(sa.SynGen.n))
    if case.get("load_model", "const_power") == "const_power":   # as AMS demo_AGC (all IEEE 39 runs)
        sa.PQ.config.p2p, sa.PQ.config.q2q, sa.PQ.config.p2z, sa.PQ.config.q2z = 1, 1, 0, 0
    else:                                                       # constant impedance (ANDES default)
        sa.PQ.config.p2p, sa.PQ.config.q2q, sa.PQ.config.p2z, sa.PQ.config.q2z = 0, 0, 1, 1
    sa.PQ.pq2z = 0
    return sp, sa, dc_idx


def _pq_z_names(sa):
    """Names of the PQ equivalent-impedance constants. ANDES computes them once at TDS init (p2z*Ppf/v0^2,
    q2z*Qpf/v0^2), so changing Ppf/Qpf later does not change a constant-impedance load by itself."""
    def pick(cands):
        return next((c for c in cands if hasattr(sa.PQ, c)), None)
    rn, xn = pick(("Req", "Rpeq", "Rz")), pick(("Xeq", "Xqeq", "Xz"))
    if rn is None or xn is None:
        raise RuntimeError("PQ impedance constants not found; PQ services: " + str(list(sa.PQ.services)))
    return rn, xn


def _set_pq_tds(sa, idx, p, q, zinfo):
    """Change PQ loads during TDS. zinfo is None (constant power) or (R name, X name, {idx: 1/v0^2})."""
    sa.PQ.set(src="Ppf", idx=idx, attr="v", value=p)
    sa.PQ.set(src="Qpf", idx=idx, attr="v", value=q)
    if zinfo is not None:
        rn, xn, kz = zinfo
        k = np.array([kz[i] for i in idx])
        sa.PQ.set(src=rn, idx=idx, attr="v", value=np.asarray(p) * k)
        sa.PQ.set(src=xn, idx=idx, attr="v", value=np.asarray(q) * k)


def _drain_ts(sa, buf_t, buf_f):
    """Move the stored ANDES steps (time, BusFreq f) into our buffers and clear ANDES's store.

    ANDES keeps a copy of all x and y at every accepted step, and every TDS.run() call unpacks the
    whole history into several arrays. With one run() call per simulated second that is quadratic in
    time and runs a 3600 s case out of memory (initial IEEE 39 sweep: BrokenProcessPool). Only BusFreq f is
    used afterwards, so keep that and drop the rest; the kept data are the same steps as before.
    """
    ts = sa.dae.ts
    fa = np.asarray(sa.BusFreq.f.a)
    for tk, yv in ts._ys.items():
        buf_t.append(float(tk))
        buf_f.append(np.asarray(yv)[fa])
    sa.dae.clear_ts()


def _line_tables(sa):
    """Bus positions and 1/x of each in-service line for an approximate DC-flow loading (pu)."""
    bus_idx = list(sa.Bus.idx.v)
    pos = {b: k for k, b in enumerate(bus_idx)}
    b1 = np.array([pos[b] for b in sa.Line.bus1.v])
    b2 = np.array([pos[b] for b in sa.Line.bus2.v])
    x = np.asarray(sa.Line.x.v, float)
    u = np.asarray(sa.Line.u.v, float)
    # rate_a in ieee39_full is in MVA (600, 1000, ...); convert to pu on the system base
    rate = np.asarray(sa.Line.rate_a.v, float) / sa.config.mva if hasattr(sa.Line, "rate_a") else np.zeros_like(x)
    ok = (u > 0) & (np.abs(x) > 1e-6) & (rate > 0)
    return b1[ok], b2[ok], x[ok], rate[ok]


# --------------------------------------------------------------------------- run
def run_case(name, cfg, out_dir):
    import ams
    import andes

    andes.config_logger(stream_level=40)
    ams.config_logger(stream_level=40)
    t0 = time.time()
    np.random.seed(cfg["seed"])
    sites = cfg["sites"]
    sp, sa, dc_idx = build(cfg)
    mva = sa.config.mva
    f0 = sa.config.freq

    pq_all = list(sp.PQ.idx.v)
    nat_idx = [i for i in pq_all if i not in dc_idx]
    p0_nat_sp = np.array(sp.PQ.get(src="p0", attr="v", idx=nat_idx))
    q0_nat_sp = np.array(sp.PQ.get(src="q0", attr="v", idx=nat_idx))
    p0_nat_sa = np.array(sa.PQ.get(src="p0", attr="v", idx=nat_idx))
    q0_nat_sa = np.array(sa.PQ.get(src="q0", attr="v", idx=nat_idx))
    p_dc = np.array([s["mw"] for s in sites]) / mva
    q_dc = p_dc * np.tan(np.arccos(np.array([s["pf"] for s in sites])))
    dc_total_mw = float(p_dc.sum() * mva)

    pmax_total = float(np.sum(sp.StaticGen.get(src="pmax", attr="v", idx=sp.StaticGen.get_all_idxes()))) * mva
    load_total = (cfg["native_scale"] * p0_nat_sp.sum() + p_dc.sum()) * mva
    bias_mw = -(pmax_total / (0.05 * f0)) * 0.1     # B [MW/0.1 Hz], capacity + 5% droop estimate

    bf_bus = list(sa.BusFreq.bus.v)
    dc_bf_pos = [bf_bus.index(s["bus"]) for s in sites]
    lb1, lb2, lx, lrate = _line_tables(sa)

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        maptab = sp.dyn.link.copy().fillna(False)   # same as AMS demo_AGC
        for c, src in (("has_gov", "gov_idx"), ("has_dg", "dg_idx"), ("has_rg", "rg_idx")):
            maptab[c] = maptab[src].fillna(0, inplace=False).astype(bool).astype(int)
    for c in ["pg", "pru", "prd", "pgov", "prg", "pdg", "bu", "bd", "agov", "adg", "arg"]:
        maptab[c] = 0.0

    wrap = ReturnWrapper(cfg)
    T = int(cfg["total_time"])
    keys = ["freq_mean", "freq_min", "freq_max", "ace_andes", "agc", "agc_cap", "pd_dc", "pd_total",
            "pg_ams", "pru_ams", "v_min", "v_max", "line_load_max"]
    rec = {k: np.full(T, np.nan) for k in keys}
    frac_log = np.full((T, len(sites)), np.nan)
    rted_fail, dc2ac_fail, rted_times = [], [], []
    ac_ok = False
    ace_int = 0.0
    ace_raw = 0.0
    exit_msg = "ok"
    t_trip_first = min(s["t_trip"] for s in sites)
    ts_buf_t, ts_buf_f = [], []
    n_split = 0
    # RTED times are whole seconds. The initial sweep passed rted_first = 100 + t_redispatch (e.g. 462.39 s): the modulo test
    # below was then never true, so no run re-dispatched after t = 0. Round to the nearest second.
    rted_first = int(round(float(cfg["rted_first"])))
    rted_interval = int(round(float(cfg["rted_interval"])))

    for t in range(T):
        frac = wrap.fraction(float(t))
        frac_log[t] = frac

        # ---- dispatch ----
        is_rted = t == 0 or (t >= rted_first and (t - rted_first) % rted_interval == 0)
        if is_rted:
            rted_times.append(t)
            if cfg["announced"] and t >= t_trip_first:
                tt = np.arange(t, t + cfg["rted_interval"])
                dc_fore = np.mean([planned_fraction(sites, float(x)) for x in tt], axis=0)
                dc_fore = np.where(wrap.locked, 0.0, dc_fore)
            else:
                dc_fore = frac
            sp.PQ.set(src="p0", idx=nat_idx, attr="v", value=cfg["native_scale"] * p0_nat_sp)
            sp.PQ.set(src="q0", idx=nat_idx, attr="v", value=cfg["native_scale"] * q0_nat_sp)
            sp.PQ.set(src="p0", idx=dc_idx, attr="v", value=dc_fore * p_dc)
            sp.PQ.set(src="q0", idx=dc_idx, attr="v", value=dc_fore * q_dc)
            if t > 0:
                sp.dyn.receive(adsys=sa, routine="RTED", no_update=True)
            sp.RTED.update()
            sp.RTED.run(solver="CLARABEL")
            if sp.RTED.exit_code != 0:
                rted_fail.append(t)
                try:
                    sp.RTED.disable(["rru", "rrd"])
                    sp.RTED.update()
                    sp.RTED.run(solver="CLARABEL")
                except Exception as e:  # noqa: BLE001
                    print(name, "RTED retry error:", e)
            if sp.RTED.exit_code != 0:
                exit_msg = f"RTED failed at t={t}"
                break
            ac_ok = False
            try:
                ac_ok = bool(sp.RTED.dc2ac(kloss=1.02 if t == 0 else 1))
            except Exception as e:  # noqa: BLE001
                print(name, "dc2ac error:", repr(e)[:120])
            if not ac_ok:
                dc2ac_fail.append(t)
                sp.RTED.run(solver="CLARABEL")
            maptab["pg"] = sp.RTED.get(src="pg", attr="v", idx=maptab["stg_idx"])
            maptab["pru"] = sp.RTED.get(src="pru", attr="v", idx=maptab["stg_idx"])
            maptab["prd"] = sp.RTED.get(src="prd", attr="v", idx=maptab["stg_idx"])
            maptab["bu"] = maptab["pru"] / max(maptab["pru"].sum(), 1e-9)
            maptab["bd"] = maptab["prd"] / max(maptab["prd"].sum(), 1e-9)
            maptab["pgov"] = maptab["pg"] * maptab["has_gov"] * maptab["gammap"]
            maptab["pdg"] = maptab["pg"] * maptab["has_dg"] * maptab["gammap"]
            maptab["prg"] = maptab["pg"] * maptab["has_rg"] * maptab["gammap"]
            if t == 0 and CASES[cfg.get("case", "ieee39")].get("hold_ungoverned"):
                held, held_mw = _hold_ungoverned(sp, maptab)
                print(f"{name}: {len(held)} ungoverned units held at their t=0 dispatch ({held_mw:.0f} MW)")
            for col, model, src in (("pgov", sa.TurbineGov, "pref0"), ("pdg", sa.DG, "pref0"),
                                    ("prg", sa.RenGen, "Pref")):
                key = {"pgov": "gov_idx", "pdg": "dg_idx", "prg": "rg_idx"}[col]
                g = {k: v for k, v in zip(maptab[key], maptab[col]) if bool(k)}
                if g:
                    model.set(src=src, idx=list(g), attr="v", value=list(g.values()))

        # ---- AGC ----
        if t % cfg["agc_interval"] == 0:
            if ace_raw >= 0:
                cap = maptab["pru"].sum()
                ace_in = min(ace_raw, cap)
                bf = maptab["bu"]
            else:
                cap = maptab["prd"].sum()
                ace_in = -min(-ace_raw, cap)
                bf = maptab["bd"]
            rec["agc"][t:t + cfg["agc_interval"]] = ace_in * mva
            rec["agc_cap"][t:t + cfg["agc_interval"]] = cap * mva
            maptab["agov"] = ace_in * bf * maptab["has_gov"] * maptab["gammap"]
            maptab["adg"] = ace_in * bf * maptab["has_dg"] * maptab["gammap"]
            maptab["arg"] = ace_in * bf * maptab["has_rg"] * maptab["gammap"]
            g = {k: v for k, v in zip(maptab["gov_idx"], maptab["agov"]) if bool(k)}
            if g:
                sa.TurbineGov.set(src="paux0", idx=list(g), attr="v", value=list(g.values()))
            g = {k: v for k, v in zip(maptab["dg_idx"], maptab["adg"]) if bool(k)}
            if g:
                sa.DG.set(src="Pext0", idx=list(g), attr="v", value=list(g.values()))
            g = {k: a + p for k, a, p in zip(maptab["rg_idx"], maptab["arg"], maptab["prg"]) if bool(k)}
            if g:
                sa.RenGen.set(src="Pref", idx=list(g), attr="v", value=list(g.values()))

        # ---- dynamics ----
        if t == 0:
            sa.StaticGen.set(src="p0", idx=sp.RTED.pg.get_all_idxes(), attr="v", value=sp.RTED.pg.v)
            if ac_ok:
                bus_stg = sp.StaticGen.get(src="bus", attr="v", idx=sp.StaticGen.get_all_idxes())
                sa.StaticGen.set(src="v0", idx=sp.StaticGen.get_all_idxes(), attr="v",
                                 value=sp.Bus.get(src="v", attr="v", idx=bus_stg))
                sa.Bus.set(src="v0", idx=sp.RTED.vBus.get_all_idxes(), attr="v", value=sp.RTED.vBus.v)
            sa.PQ.set(src="p0", idx=nat_idx, attr="v", value=cfg["native_scale"] * p0_nat_sa)
            sa.PQ.set(src="q0", idx=nat_idx, attr="v", value=cfg["native_scale"] * q0_nat_sa)
            sa.PQ.set(src="p0", idx=dc_idx, attr="v", value=frac * p_dc)
            sa.PQ.set(src="q0", idx=dc_idx, attr="v", value=frac * q_dc)
            sa.PFlow.run()
            v0min = float(np.min(sa.Bus.v.v))
            if not sa.PFlow.converged or v0min < cfg.get("vmin_pretrip", 0.90):
                # No acceptable AC operating point before any event (risk sweep: a 250-370 MW DC on IEEE 39 bus 12,
                # fed by two transformers, gave Vmin 0.73 pu or a negative-voltage solution and a TDS error at t=1).
                # Screened out, not a dynamic result (docs/risk_assessment.md).
                exit_msg = f"pre-trip AC infeasible (PF converged={bool(sa.PFlow.converged)}, Vmin={v0min:.3f})"
                break
            sa.TDS.init()
            if sa.exit_code != 0:
                exit_msg = "TDS init failed"
                break
            zinfo = None
            if sa.PQ.config.p2z:          # constant impedance: keep the Z constants in step with Ppf/Qpf
                rn, xn = _pq_z_names(sa)
                vb = np.asarray(sa.Bus.get(src="v", attr="v", idx=sa.PQ.bus.v), dtype=float)
                kz = dict(zip(sa.PQ.idx.v, 1.0 / vb ** 2))
                chk = float(np.abs(np.asarray(getattr(sa.PQ, rn).v) - np.asarray(sa.PQ.Ppf.v) / vb ** 2).max())
                print(f"const-Z loads: {rn}/{xn} tracked; init check max|R - P/v^2| = {chk:.2e}")
                zinfo = (rn, xn, kz)
        else:
            _set_pq_tds(sa, nat_idx, cfg["native_scale"] * p0_nat_sa, cfg["native_scale"] * q0_nat_sa, zinfo)
            _set_pq_tds(sa, dc_idx, frac * p_dc, frac * q_dc, zinfo)
            sa.TDS.config.tf = t
            sa.TDS.run()
            _drain_ts(sa, ts_buf_t, ts_buf_f)
            if sa.exit_code != 0:
                exit_msg = f"TDS error at t={t}: {sa.exit_code}"
                break
            ace_now = sa.ACEc.ace.v.sum()
            ace_raw = -(cfg["kp"] * ace_now + cfg["ki"] * ace_int)
            ace_int += ace_now

        fbus = np.array(sa.BusFreq.f.v) * f0
        wrap.check(float(t), frac, fbus[dc_bf_pos] - f0)
        vb = np.asarray(sa.Bus.v.v, float)
        ab = np.asarray(sa.Bus.a.v, float)
        rec["freq_mean"][t] = fbus.mean()
        rec["freq_min"][t] = fbus.min()
        rec["freq_max"][t] = fbus.max()
        rec["ace_andes"][t] = sa.ACEc.ace.v.sum() * mva
        rec["pd_dc"][t] = (frac * p_dc).sum() * mva
        rec["pd_total"][t] = sa.PQ.Ppf.v.sum() * mva if t > 0 else load_total
        rec["pg_ams"][t] = sp.RTED.pg.v.sum() * mva
        rec["pru_ams"][t] = sp.RTED.pru.v.sum() * mva
        rec["v_min"][t] = vb.min()
        rec["v_max"][t] = vb.max()
        if lx.size:
            rec["line_load_max"][t] = float(np.max(np.abs((ab[lb1] - ab[lb2]) / lx) / lrate))

        # Loss of synchronism: bus frequencies split apart and stay apart. Scenario S011 of the initial sweep ran on to its end as "ok"
        # after the machines separated at t = 2332 s (bus f 59.5-63.3 Hz, angle-based line loading 100-400x).
        # A spread > sync_spread_hz for sync_hold_s consecutive seconds ends the run as a dynamic failure.
        if fbus.max() - fbus.min() > cfg.get("sync_spread_hz", 1.5):
            n_split += 1
            if n_split >= cfg.get("sync_hold_s", 3):
                exit_msg = f"loss of synchronism at t={t - n_split + 1}"
                break
        else:
            n_split = 0

    try:
        _drain_ts(sa, ts_buf_t, ts_buf_f)
        ts_t = np.asarray(ts_buf_t, float)
        ts_f = np.vstack(ts_buf_f) * f0
    except Exception:  # noqa: BLE001
        ts_t, ts_f = np.array([]), np.array([])
    if ts_t.size < 2 or ts_f.size == 0 or ts_f.shape[0] != ts_t.size:
        keep = ~np.isnan(rec["freq_mean"])
        ts_t = np.arange(T, dtype=float)[keep]
        ts_f = np.column_stack([rec["freq_min"][keep], rec["freq_max"][keep]])

    if cfg.get("save_raw", True):
        os.makedirs(os.path.join(out_dir, "raw"), exist_ok=True)
        np.savez_compressed(os.path.join(out_dir, "raw", f"{name}.npz"), ts_t=ts_t, ts_f=ts_f,
                            frac=frac_log, **rec)
    m = metrics(name, cfg, rec, frac_log, ts_t, ts_f, f0, bias_mw, wrap, dc_total_mw)
    m.update(exit=exit_msg, rted_fail=str(rted_fail), dc2ac_fail=str(dc2ac_fail), rted_times=str(rted_times),
             wall_s=round(time.time() - t0, 1), pmax_total_mw=round(pmax_total), load_total_mw=round(load_total),
             bias_mw_0p1hz=round(bias_mw, 1), n_sites=len(sites), dc_total_mw=round(dc_total_mw, 1),
             pss=cfg["pss"], retrip_hz=cfg["retrip_hz"], announced=cfg["announced"],
             sites=json.dumps(sites))
    return m


# --------------------------------------------------------------------------- metrics
def _baal_minutes(f1, f0, bias_mw, ftl_hz, t_from=0.0):
    n = 0
    for k in range(len(f1) // 60):
        if (k + 1) * 60 <= t_from:
            continue
        fa = np.nanmean(f1[k * 60:(k + 1) * 60])
        dfa = fa - f0
        if not np.isfinite(fa) or abs(dfa) < 1e-6:
            continue
        ace = -10 * bias_mw * dfa
        ftl = f0 - ftl_hz if dfa < 0 else f0 + ftl_hz
        lim = -10 * bias_mw * (ftl - f0) ** 2 / dfa
        n += (dfa < 0 and ace < lim) or (dfa > 0 and ace > lim)
    return int(n)


def _rocof_max(tt, fm, mask=None, w=10, dt=0.05):
    if tt.size < 3:
        return 0.0
    grid = np.arange(tt.min(), tt.max(), dt)
    fg = np.interp(grid, tt, fm)
    r = np.abs(fg[w:] - fg[:-w]) / (w * dt)
    if mask is not None:
        r = r[mask(grid[w:])]
    return float(r.max()) if r.size else 0.0


def metrics(name, cfg, rec, frac_log, ts_t, ts_f, f0, bias_mw, wrap, dc_total_mw):
    sites = cfg["sites"]
    ok = ~np.isnan(rec["freq_mean"])
    base = dict(case=name)
    if np.asarray(ts_f).size == 0 or ok.sum() < 2:
        return dict(base, sim_end=int(ok.sum()))
    tt = np.asarray(ts_t, float)
    good = np.isfinite(tt)
    tt = tt[good]
    ff = np.asarray(ts_f, float)[good]
    fm = ff.mean(axis=1)
    f1 = rec["freq_mean"][ok]
    t_trip = min(s["t_trip"] for s in sites)
    t_ret = min(s["t_ret"] for s in sites)            # first planned return start
    ret = tt >= t_ret
    r1 = np.arange(f1.size) >= t_ret
    pd_dc = rec["pd_dc"][ok]
    agc, cap = rec["agc"][ok], rec["agc_cap"][ok]
    sat = float(np.mean(np.abs(np.abs(agc) - cap) < 1e-3 * np.maximum(cap, 1))) if agc.size else np.nan
    back = pd_dc >= 0.999 * dc_total_mw
    after = np.where(back & (np.arange(back.size) > t_trip))[0]
    n_tr = np.array([len(x) for x in wrap.trip_log])
    fr = frac_log[ok]
    on_after = (fr[np.arange(fr.shape[0]) >= t_ret] > 0).mean(axis=0) if np.isfinite(t_ret) else np.ones(len(sites))

    def mx(mask, arr):
        return round(float(np.max(np.abs(arr[mask] - f0))), 4) if mask.any() else np.nan

    return dict(
        base,
        t_trip_first=t_trip, t_ret_first=t_ret,
        max_abs_df_mean=mx(np.ones_like(tt, bool), fm),
        f_min=round(float(ff.min()), 4), f_max=round(float(ff.max()), 4),
        max_rocof=round(_rocof_max(tt, fm), 4),
        # return window (from first planned return start)
        max_df_return=mx(ret, fm),
        f_min_return=round(float(ff[ret].min()), 4) if ret.any() else np.nan,
        f_max_return=round(float(ff[ret].max()), 4) if ret.any() else np.nan,
        max_rocof_return=round(_rocof_max(tt, fm, mask=lambda g: g >= t_ret), 4),
        baal_minutes=_baal_minutes(f1, f0, bias_mw, cfg["ftl_hz"]),
        baal_min_return=_baal_minutes(f1, f0, bias_mw, cfg["ftl_hz"], t_from=t_ret) if np.isfinite(t_ret) else 0,
        s_outside_2eps1=int(np.sum(np.abs(f1 - f0) > 2 * cfg["eps1_hz"])),
        s_outside_2eps1_return=int(np.sum(np.abs(f1[r1] - f0) > 2 * cfg["eps1_hz"])),
        agc_sat_frac=round(sat, 3),
        retrips=int(n_tr.sum()), retrips_max_per_dc=int(n_tr.max()) if n_tr.size else 0,
        n_dc_retripped=int((n_tr > 0).sum()), n_dc_locked=int(wrap.locked.sum()),
        on_frac_after_return_min=round(float(np.min(on_after)), 3),
        dc_energy_not_served_mwh=round(float(np.sum(dc_total_mw - pd_dc) / 3600.0), 2),
        t_all_back=int(after[0]) if after.size else -1,
        v_min=round(float(np.nanmin(rec["v_min"])), 4), v_max=round(float(np.nanmax(rec["v_max"])), 4),
        line_load_max_dcflow=round(float(np.nanmax(rec["line_load_max"])), 3),
        sim_end=int(np.sum(ok)),
    )


# --------------------------------------------------------------------------- pool worker
def run_job(job):
    """job = dict(name, cfg, out_dir). Never raises; returns a metrics dict (exit says what happened)."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    name = job["name"]
    cfg = dict(BASE)
    cfg.update(job["cfg"])
    try:
        return run_case(name, cfg, job["out_dir"])
    except Exception as e:  # noqa: BLE001
        return dict(case=name, exit=f"exception: {e!r}"[:300], trace=traceback.format_exc()[-1500:])


def run_pool(jobs, out_dir, workers=None, summary_name="summary.csv"):
    """Run jobs in parallel (fork), print one JSON line per finished job, keep a running CSV."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    workers = workers or os.cpu_count() or 1
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        futs = {ex.submit(run_job, dict(j, out_dir=out_dir)): j["name"] for j in jobs}
        for k, fu in enumerate(as_completed(futs), 1):
            m = fu.result()
            rows.append(m)
            short = {kk: m.get(kk) for kk in ("case", "exit", "f_min", "f_max", "max_df_return", "retrips",
                                               "dc_energy_not_served_mwh", "wall_s")}
            print(f"[{k}/{len(jobs)} {time.time() - t0:.0f}s]", json.dumps(short), flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, summary_name), index=False)
    return pd.DataFrame(rows)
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
'''

os.makedirs("/kaggle/working/src/dcreturn", exist_ok=True)
for name, code in SRC.items():
    with open(os.path.join("/kaggle/working/src/dcreturn", name), "w") as fh:
        fh.write(code)
print("wrote", list(SRC))

# %%
import glob
import json
import os
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

sys.path.insert(0, "/kaggle/working/src")
from dcreturn import cosim, sfr

OUT = "/kaggle/working/frequency_model_fit"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
F0 = 60.0
DT = 0.2          # s, model grid
T_TRIP = 100.0

# %% [markdown]
# ## Frequency model: fit the reduced-order COI model to the IEEE 39 ANDES runs and test it on held-out runs
# Model: `src/dcreturn/sfr.py` (inertia + damping + aggregate droop governor + AGC integral with a cap; re-dispatch
# and AGC set-points through the governor lag, as in the co-simulation). Inputs taken from each ANDES run:
# DC load actually connected (pd_dc, includes re-trips) and the RTED base points (pg_ams). Target: mean bus frequency.
# Even-numbered runs (by design id) fit the parameters; odd-numbered runs test them.

# %%
# Starting values from the ANDES case data (IEEE 39 as built by cosim)
cfg0 = dict(cosim.BASE, case="ieee39", sites=cosim.sites_from_policy("R0"))
sp, sa, _ = cosim.build(cfg0)


def grp_sum(group, fn):
    tot = 0.0
    for mdl in getattr(sa, group).models.values():
        if mdl.n:
            tot += fn(mdl)
    return tot


M_sys = grp_sum("SynGen", lambda m: float(np.sum(np.asarray(m.M.v) * np.asarray(m.Sn.v)))) / F0
gov_rows = []
for mdl in sa.TurbineGov.models.values():
    if not mdl.n:
        continue
    syn = mdl.syn.v
    sn = np.asarray(sa.SynGen.get(src="Sn", attr="v", idx=syn), float)
    R = np.asarray(mdl.R.v, float)
    tc = [np.asarray(getattr(mdl, k).v, float) for k in ("T1", "T2", "T3") if hasattr(mdl, k)]
    gov_rows.append(pd.DataFrame(dict(model=mdl.class_name, syn=syn, Sn=sn, R=R,
                                      **{f"T{i+1}": v for i, v in enumerate(tc)})))
gov = pd.concat(gov_rows, ignore_index=True)
print(gov.to_string(index=False))
K_sys = float(np.sum(gov.Sn / gov.R)) / F0
load_mw = float(np.sum(sa.PQ.p0.v)) * sa.config.mva
print(f"M = {M_sys:.0f} MW s/Hz (H_sys = {M_sys * F0 / 2 / grp_sum('SynGen', lambda m: float(np.sum(m.Sn.v))):.2f} s) | "
      f"K = {K_sys:.0f} MW/Hz | load {load_mw:.0f} MW")
P0 = sfr.SFRParams(M=M_sys, D=1.0 * load_mw / F0, K=K_sys, Tg=5.0, Ki=0.01, via_gov=True)   # D: 1 %/% load damping
print("numba:", sfr.HAVE_NUMBA)
print("start:", P0)

# %%
# Load the sweep runs
SWEEP = "ieee39_sweep_part"
summ = pd.concat([pd.read_csv(f) for f in glob.glob("/kaggle/input/**/*_summary.csv", recursive=True) if SWEEP in f],
                 ignore_index=True)
ok = summ[summ.exit == "ok"].copy()
raw = {os.path.basename(p)[:-4]: p for p in glob.glob("/kaggle/input/**/raw/*.npz", recursive=True) if SWEEP in p}
ok = ok[ok.case.isin(raw)].sort_values("case").reset_index(drop=True)
print("ok runs with raw records:", len(ok))

Tmax = int(ok["T"].max()) if "T" in ok.columns else 3600
t = np.arange(0.0, Tmax + DT / 2, DT)
B = len(ok)
Y = np.zeros((B, t.size)); L = np.zeros_like(Y); U = np.zeros_like(Y); MASK = np.zeros_like(Y, dtype=bool)
Ybus_max = np.zeros_like(Y)
caps, t_ret0 = np.zeros(B), np.zeros(B)
for i, r in ok.iterrows():
    z = np.load(raw[r.case])
    T = int(np.sum(np.isfinite(z["freq_mean"])))
    ts_t, ts_f = z["ts_t"], z["ts_f"]
    fm = ts_f.mean(axis=1) - F0
    Y[i] = np.interp(t, ts_t, fm)
    Ybus_max[i] = np.interp(t, ts_t, np.abs(ts_f - F0).max(axis=1))
    sec = np.arange(len(z["pd_dc"]))
    pd_dc = np.nan_to_num(z["pd_dc"], nan=z["pd_dc"][np.isfinite(z["pd_dc"])][-1])
    pg = np.nan_to_num(z["pg_ams"], nan=z["pg_ams"][np.isfinite(z["pg_ams"])][-1])
    # 1-s records hold the value applied during [k, k+1): step-hold onto the grid
    kk = np.clip(np.floor(t).astype(int), 0, len(sec) - 1)
    L[i] = pd_dc[kk] - pd_dc[0]
    U[i] = pg[kk] - pg[0]
    MASK[i] = t <= T - 1
    caps[i] = float(np.nanmedian(z["agc_cap"]))
    sites = json.loads(r["sites"])
    t_ret0[i] = min(s["t_ret"] for s in sites)
print("AGC cap MW: median", np.median(caps), "| range", caps.min(), caps.max())
ids = ok.case.str[1:].astype(int).values
train, test = ids % 2 == 0, ids % 2 == 1
print("train", train.sum(), "| test", test.sum())

# %%
# Fit on the training runs (nonlinear model, per-run AGC caps)
Ptr = replace(P0, reg_up=caps[train], reg_dn=caps[train])
pfit, res = sfr.fit_params_nl(t, Y[train], L[train], U[train], Ptr, mask=MASK[train], every=5, max_nfev=60)
PF = replace(pfit, reg_up=np.inf, reg_dn=np.inf)
print("fit status", res.status, "| nfev", res.nfev, "| cost", round(float(res.cost), 3))
fitted = {k: float(getattr(pfit, k)) for k in ("M", "D", "K", "Tg", "Ki")}
print("fitted:", {k: round(v, 4) for k, v in fitted.items()},
      f"| H_sys equiv {fitted['M'] * F0 / 2 / 1e4:.2f} s per 10 GVA")
json.dump(dict(fitted=fitted, start={k: float(getattr(P0, k)) for k in fitted}, via_gov=True, dt=DT,
               n_train=int(train.sum())), open(os.path.join(OUT, "sfr_params_ieee39.json"), "w"), indent=1)

# %%
# Predict every run with the fitted parameters (own AGC cap), compare metrics
Pall = replace(pfit, reg_up=caps, reg_dn=caps)
S = sfr.simulate_fast(Pall, t, L, U)
_chk = sfr.simulate(replace(Pall, reg_up=caps[:2], reg_dn=caps[:2]), t, L[:2], U[:2])["df"]
print("fast vs reference simulator, max abs diff (Hz):", float(np.abs(_chk - S[:2]).max()))


def rocof_max(y, m, w=0.5):
    n = max(1, int(round(w / DT)))
    r = np.zeros_like(y)
    r[n:] = (y[n:] - y[:-n]) / (n * DT)
    return float(np.abs(r[m]).max())


rows = []
for i, r in ok.iterrows():
    m_all = MASK[i]
    m_ret = m_all & (t >= t_ret0[i])
    rows.append(dict(case=r.case, set="train" if train[i] else "test",
                     rmse_hz=float(np.sqrt(np.mean((S[i, m_all] - Y[i, m_all]) ** 2))),
                     andes_fmax=float(Y[i, m_all].max()), sfr_fmax=float(S[i, m_all].max()),
                     andes_fmin=float(Y[i, m_all].min()), sfr_fmin=float(S[i, m_all].min()),
                     andes_dfret=float(np.abs(Y[i, m_ret]).max()), sfr_dfret=float(np.abs(S[i, m_ret]).max()),
                     andes_busmax_dfret=float(Ybus_max[i, m_ret].max()),
                     andes_rocof_ret=rocof_max(Y[i], m_ret), sfr_rocof_ret=rocof_max(S[i], m_ret),
                     max_df_return_logged=r.get("max_df_return", np.nan)))
cmp_ = pd.DataFrame(rows)
cmp_.to_csv(os.path.join(OUT, "sfr_vs_andes.csv"), index=False)
for st in ("train", "test"):
    c = cmp_[cmp_.set == st]
    print(f"\n== {st} ({len(c)} runs) ==")
    print("trajectory RMSE Hz: median", round(c.rmse_hz.median(), 4), "| max", round(c.rmse_hz.max(), 4))
    for a, b in (("andes_fmax", "sfr_fmax"), ("andes_dfret", "sfr_dfret"), ("andes_rocof_ret", "sfr_rocof_ret")):
        e = c[b] - c[a]
        rho = spearmanr(c[a], c[b])[0]
        print(f"{a:>16} vs model: mean err {e.mean():+.4f} | median |err| {e.abs().median():.4f} | "
              f"max |err| {e.abs().max():.4f} | Spearman {rho:.2f} | model >= ANDES in {np.mean(e >= 0):.0%}")
# location spread: COI (mean bus) vs worst bus in the return window
sp_ = (cmp_.andes_busmax_dfret - cmp_.andes_dfret)
print("\nworst-bus minus mean-bus |df| in return window (Hz): median", round(sp_.median(), 4), "| 90th",
      round(sp_.quantile(0.9), 4), "| max", round(sp_.max(), 4))
print(cmp_.sort_values("andes_dfret", ascending=False).head(8).round(4).to_string(index=False))

# %%
# Overlays: 4 test runs (largest return-window |df| first)
pick = cmp_[cmp_.set == "test"].sort_values("andes_dfret", ascending=False).case.tolist()[:4]
fig, axs = plt.subplots(len(pick), 1, figsize=(9, 2.3 * len(pick)), sharex=False)
for ax, c in zip(np.atleast_1d(axs), pick):
    i = int(np.where(ok.case == c)[0][0])
    m = MASK[i]
    ax.plot(t[m], Y[i, m], lw=0.9, label="ANDES mean bus f")
    ax.plot(t[m], S[i, m], lw=0.9, ls="--", label="reduced-order model")
    ax.axvline(t_ret0[i], color="0.6", lw=0.6)
    ax.set_ylabel("Δf (Hz)"); ax.set_title(c, fontsize=8); ax.grid(alpha=0.25, lw=0.5)
np.atleast_1d(axs)[0].legend(fontsize=7)
np.atleast_1d(axs)[-1].set_xlabel("t (s)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "sfr_overlay_test.png"), dpi=130); plt.close(fig)
print("saved", os.listdir(OUT))
