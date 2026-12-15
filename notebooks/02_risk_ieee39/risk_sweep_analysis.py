# %% [markdown]
# # IEEE 39-bus risk assessment: analysis (merged outputs, pre-trip screen, Spearman, flags, risk maps)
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

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

sys.path.insert(0, "/kaggle/working/src")
from dcreturn import scenarios

OUT = "/kaggle/working/ieee39_analysis"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 200)

# %% [markdown]
# ## Risk-sweep analysis (IEEE 39-bus): merge the outputs, Spearman screening, flags, risk maps
# Inputs: the three IEEE 39 sweep notebooks (all 64 rows rerun with the re-dispatch timing fix, the pre-trip AC screen
# and the loss-of-synchronism stop). Older shard/redo outputs may still be attached; they are ignored: they ran
# without any re-dispatch after t = 0.

# %%
SWEEP = "ieee39_sweep_part"
files = sorted(f for f in glob.glob("/kaggle/input/**/*_summary.csv", recursive=True) if SWEEP in f)
print("\n".join(files))
PRIO = {"shard": 0, "redo": 1, "fix": 2}


def prio(path):
    b = os.path.basename(path)
    return max([v for k, v in PRIO.items() if k in b] or [0])


design = pd.read_csv(sorted(f for f in glob.glob("/kaggle/input/**/design.csv", recursive=True) if SWEEP in f)[0])
FACT = list(scenarios.FACTORS)
dcols = set(design.columns) - {"case"}
frames = []
for f in files:
    d = pd.read_csv(f)
    d = d[[c for c in d.columns if c not in dcols]]
    d["source"] = os.path.basename(f)
    d["prio"] = prio(f)
    frames.append(d)
allr = pd.concat(frames, ignore_index=True)

# duplicates: report whether repeated runs of the same case agree
dup = allr[allr.duplicated("case", keep=False)].sort_values(["case", "prio"])
show = ["case", "source", "exit", "f_min", "f_max", "max_df_return", "retrips", "dc_energy_not_served_mwh", "wall_s"]
if len(dup):
    print("cases run more than once:")
    print(dup[[c for c in show if c in dup.columns]].to_string(index=False))

res = allr.sort_values("prio").drop_duplicates("case", keep="last")
df = design.merge(res, on="case", how="left")
df["exit"] = df["exit"].fillna("missing")

# Pre-trip AC screen (see pretrip_feasibility_check): these 4 rows put a 248-369 MW DC on bus 12 (fed by two
# transformers, ~8.5 MW of native load). The AC dispatch (dc2ac) fails at t=0 and the ANDES power flow lands at
# Vmin 0.73-0.75 pu or a non-physical solution, so TDS stops at t=1 with or without PSS. No valid operating point
# before any event: flagged and excluded (docs/risk_assessment.md), not counted as dynamic failures.
PRETRIP_INFEASIBLE = {"S025": "DC4 248 MW at bus 12", "S041": "DC2 267 MW at bus 12",
                      "S045": "DC6 358 MW at bus 12", "S053": "DC1 369 MW at bus 12"}
m_inf = df["exit"].astype(str).str.startswith("pre-trip AC infeasible")
df.loc[m_inf, "screen_note"] = df.loc[m_inf, "exit"] + "; " + df.loc[m_inf, "case"].map(PRETRIP_INFEASIBLE).fillna("")
df.loc[m_inf, "exit"] = "pre-trip AC infeasible"
print("pre-trip AC infeasible (cosim screen):")
print(df.loc[m_inf, ["case", "screen_note"]].to_string(index=False))

# Evidence for the bus-12 explanation: DC MW placed on bus 12 in every row, by outcome
def bus_mw(sites_json, bus):
    try:
        return sum(s["mw"] for s in json.loads(sites_json) if int(s["bus"]) == bus)
    except Exception:  # noqa: BLE001
        return np.nan

if "sites" in df.columns:
    df["bus12_mw"] = df["sites"].apply(lambda s: bus_mw(s, 12))
    print("DC MW on bus 12, by exit:")
    print(df.groupby("exit")["bus12_mw"].describe().to_string())
    print("ok rows with a DC on bus 12:", df[(df.exit == "ok") & (df.bus12_mw > 0)][["case", "bus12_mw"]].to_string(index=False))
if "dc2ac_fail" in df.columns:
    print("ok rows whose t=0 dc2ac failed:",
          df[(df.exit == "ok") & df.dc2ac_fail.astype(str).str.match(r"\[0[,\]]")]["case"].tolist())
df.to_csv(os.path.join(OUT, "ieee39_merged.csv"), index=False)

# Same pre-trip screen as cosim now applies (Vmin < 0.90 pu right after the t=0 power flow / TDS init),
# applied to every finished row from its saved per-second record (raw/<case>.npz, rec v_min[0]).
VMIN_PRETRIP = 0.90   # emergency low-voltage limit; same as cosim cfg vmin_pretrip
raw = {os.path.basename(p)[:-4]: p for p in glob.glob("/kaggle/input/**/raw/*.npz", recursive=True) if SWEEP in p}


def _return_window(z, t_ret):
    """Bus-voltage and DC-flow line-loading extremes from the first return to the end of the run."""
    k = int(np.ceil(t_ret))
    return dict(v_min_return=float(np.nanmin(z["v_min"][k:])), v_max_return=float(np.nanmax(z["v_max"][k:])),
                line_max_return=float(np.nanmax(z["line_load_max"][k:])))


print(f"raw records found: {len(raw)}")
early = []
for case in df.loc[df.exit == "ok", "case"]:
    if case not in raw:
        early.append(dict(case=case, v_min_t0=np.nan))
        continue
    z = np.load(raw[case])
    vm, fx, fn = z["v_min"], z["freq_max"], z["freq_min"]
    t_trip = 100
    early.append(dict(case=case, v_min_t0=float(vm[0]), v_min_pre_trip=float(np.nanmin(vm[:t_trip])),
                      f_max_pre_trip=float(np.nanmax(fx[:t_trip])), f_min_pre_trip=float(np.nanmin(fn[:t_trip])),
                      t_of_f_max=int(np.nanargmax(fx)), t_of_v_min=int(np.nanargmin(vm)),
                      line_max_pre_trip=float(np.nanmax(z["line_load_max"][:t_trip])),
                      v_max_t0=float(z["v_max"][0]),
                      **_return_window(z, df.loc[df.case == case, "first_return_s"].iloc[0] + t_trip)))
early = pd.DataFrame(early)
early.to_csv(os.path.join(OUT, "ieee39_pretrip_check.csv"), index=False)
df = df.merge(early, on="case", how="left")
print("pre-trip state of ok rows (worst 8 by v_min before the trip):")
print(early.sort_values("v_min_pre_trip").head(8).to_string(index=False))
print("ok rows with no raw record:", early[early.v_min_t0.isna()]["case"].tolist())
_dc2ac0 = df[df.dc2ac_fail.astype(str).str.match(r"\[0[,\]]")]["case"].tolist() if "dc2ac_fail" in df.columns else []
print("pre-trip state of S011 and of the ok rows whose t=0 dc2ac failed:")
print(early[early.case.isin(_dc2ac0 + ["S011"])].to_string(index=False))
bad = early[early.v_min_t0 < VMIN_PRETRIP]["case"].tolist()
print(f"ok rows failing the pre-trip screen (v_min at t=0 < {VMIN_PRETRIP}):", bad)
m_bad = df["case"].isin(bad)
df.loc[m_bad, "exit"] = "pre-trip AC infeasible"
df.loc[m_bad, "screen_note"] = "screened post hoc: v_min at t=0 < 0.90 pu (outside the emergency voltage range before any event)"
df.to_csv(os.path.join(OUT, "ieee39_merged.csv"), index=False)

print("\nexit status over the 64 design rows:")
print(df["exit"].value_counts().to_string())
ok = df[df["exit"] == "ok"].copy()
print("ok rows:", len(ok))

# %% [markdown]
# ### Metrics
# Loss of DC load is an over-frequency event on IEEE 39, so f_max / max_df_return carry the frequency risk;
# f_min stays near 60 Hz. Return-window metrics start at the first return.

# %%
METRICS = [m for m in ["f_max", "max_df_return", "max_rocof_return", "retrips", "n_dc_retripped", "n_dc_locked",
                       "dc_energy_not_served_mwh", "baal_min_return", "s_outside_2eps1_return", "v_min", "v_max",
                       "line_load_max_dcflow", "v_min_return", "v_max_return", "line_max_return",
                       "agc_sat_frac", "t_all_back", "f_min"] if m in ok.columns]
for m in METRICS:
    ok[m] = pd.to_numeric(ok[m], errors="coerce")
print(ok[METRICS].describe(percentiles=[0.1, 0.5, 0.9]).T.to_string())
# the new pre-trip screen in cosim (Vmin < 0.90 pu after the t=0 power flow): whole-run minimum, for reference
print("lowest whole-run v_min among ok rows:", ok["v_min"].min(), "(screen threshold 0.90 pu applies at t=0 only)")

# %% [markdown]
# ### Spearman screening (factor vs metric over the ok rows)
# Screening only: 6 factors, ~60 runs, no correction for multiple tests. Marked: |rho| >= 0.3 and p < 0.05.

# %%
DERIVED = [c for c in ["max_site_mw", "max_step_mw", "first_return_s", "n_static", "n_drups", "n_dip"] if c in ok.columns]
XS = FACT + DERIVED
rho = pd.DataFrame(index=XS, columns=METRICS, dtype=float)
pv = rho.copy()
for x in XS:
    for m in METRICS:
        d = ok[[x, m]].dropna()
        if len(d) > 5 and d[m].nunique() > 1:
            r, p = spearmanr(d[x], d[m])
            rho.loc[x, m], pv.loc[x, m] = r, p
rho.round(3).to_csv(os.path.join(OUT, "ieee39_spearman_rho.csv"))
pv.to_csv(os.path.join(OUT, "ieee39_spearman_p.csv"))
mark = rho.round(2).astype(str) + np.where((rho.abs() >= 0.3) & (pv < 0.05), "*", "")
print(mark.to_string())

fig, ax = plt.subplots(figsize=(13, 5.5))
im = ax.imshow(rho.values.astype(float), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(METRICS)), METRICS, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(XS)), XS, fontsize=8)
for i in range(len(XS)):
    for j in range(len(METRICS)):
        v = rho.values[i, j]
        if np.isfinite(v) and abs(v) >= 0.3 and pv.values[i, j] < 0.05:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="#1a1a1a")
ax.axhline(len(FACT) - 0.5, color="#666", lw=0.8)
fig.colorbar(im, ax=ax, label="Spearman rho")
ax.set_title(f"IEEE 39: factor vs metric, Spearman rho (n={len(ok)}; numbers shown where |rho|>=0.3, p<0.05)\n"
             "above the line: design factors; below: derived scenario features", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "ieee39_spearman.png"), dpi=150)
plt.close(fig)

# %% [markdown]
# ### Flags per run
# Thresholds: re-trip threshold of the harness (0.3 Hz), 0.5 Hz (over-frequency generator-protection region, indicative),
# bus voltage outside 0.9-1.1 pu, DC-flow line loading above 100 % rating, any DC locked out.

# %%
RETRIP_HZ = 0.3
flags = pd.DataFrame({
    "case": ok["case"],
    "df_return_ge_0p3": ok["max_df_return"] >= RETRIP_HZ,
    "df_return_ge_0p5": ok["max_df_return"] >= 0.5,
    "any_retrip": ok["retrips"] > 0,
    "dc_locked": ok.get("n_dc_locked", pd.Series(0, index=ok.index)) > 0,
    "v_out_0p9_1p1_whole_run": (ok["v_min"] < 0.9) | (ok["v_max"] > 1.1),
    "v_out_0p9_1p1_return": (ok["v_min_return"] < 0.9) | (ok["v_max_return"] > 1.1),
    "line_over_100pct_whole_run": ok["line_load_max_dcflow"] > 1.0,
    "line_over_100pct_return": ok["line_max_return"] > 1.0,
})
flags["any_flag"] = flags.drop(columns="case").any(axis=1)
flags.to_csv(os.path.join(OUT, "ieee39_flags.csv"), index=False)
print("runs flagged (of", len(flags), "):")
print(flags.drop(columns="case").sum().to_string())

# %% [markdown]
# ### Risk maps
# Each dot is one scenario; colour = metric (one-hue scale); x/y = the two factors that matter most for it.

# %%
def top2(metric):
    r = rho.loc[FACT, metric].abs().sort_values(ascending=False)
    return list(r.index[:2])


def risk_map(metric, label, fname, x=None, y=None):
    x, y = (x, y) if x else top2(metric)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    d = ok[[x, y, metric, "case"]].dropna()
    sc = ax.scatter(d[x], d[y], c=d[metric], cmap="Blues", s=46, edgecolors="#333", linewidths=0.5)
    if scenarios.FACTORS.get(x, (0, 0, ""))[2] == "log":
        ax.set_xscale("log")
    if scenarios.FACTORS.get(y, (0, 0, ""))[2] == "log":
        ax.set_yscale("log")
    worst = d.nlargest(3, metric)
    for _, r in worst.iterrows():
        ax.annotate(r["case"], (r[x], r[y]), textcoords="offset points", xytext=(5, 4), fontsize=7, color="#333")
    fig.colorbar(sc, ax=ax, label=label)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_title(f"IEEE 39: {label} (n={len(d)}; 3 worst labelled)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)
    return x, y


for m, lab in [("max_df_return", "max |df| after first return (Hz)"), ("retrips", "re-trips (count)"),
               ("dc_energy_not_served_mwh", "DC energy not served (MWh)"), ("max_rocof_return", "max RoCoF after return (Hz/s)")]:
    if m in ok.columns:
        print(m, "map axes:", risk_map(m, lab, f"ieee39_map_{m}.png"))
# fixed axes used in the plan: size x ramp
risk_map("max_df_return", "max |df| after first return (Hz)", "ieee39_map_total_mw_x_ramp.png", "total_mw", "ramp_scale")

# %%
# Worst runs by each key metric
for m in ["max_df_return", "retrips", "dc_energy_not_served_mwh"]:
    print(f"\nworst 5 by {m}:")
    print(ok.nlargest(5, m)[["case"] + FACT + [m]].to_string(index=False))

# %%
summary = dict(n_rows=int(len(df)), n_ok=int(len(ok)), exits=df["exit"].value_counts().to_dict(),
               flags=flags.drop(columns="case").sum().astype(int).to_dict(),
               top_factor_per_metric={m: rho.loc[FACT, m].abs().idxmax() for m in METRICS if rho[m].notna().any()})
with open(os.path.join(OUT, "ieee39_analysis_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=1, default=str)
print(json.dumps(summary, indent=1, default=str))
print("saved", sorted(os.listdir(OUT)))

# %% [markdown]
# ### S011 check: in the initial sweep (no re-dispatch after t = 0) its machines lost synchronism at t = 2332 s

# %%
_c = "S011"
z = np.load(raw[_c])
_r = df[df.case == _c].iloc[0]
print({k: _r.get(k) for k in ["exit", "rted_fail", "dc2ac_fail", "rted_times", "T", "n_sites", "total_mw",
                              "retrips", "n_dc_retripped", "n_dc_locked", "max_df_return", "t_all_back"]})
_sites = json.loads(_r["sites"])
for s in _sites:
    print("  ", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in s.items()})
frac = z["frac"]
cols = ["freq_min", "freq_max", "v_min", "v_max", "line_load_max", "pd_dc", "pd_total", "pg_ams", "agc", "agc_cap"]
T = len(z["freq_max"])
fx = z["freq_max"]
dev = np.where(np.abs(fx - 60) > 0.5)[0]
print("first second with |f_max-60| > 0.5 Hz:", dev[:1], "| seconds with it:", len(dev))
lv = np.where(z["v_min"] < 0.85)[0]
print("first second with v_min < 0.85:", lv[:1], "| seconds with it:", len(lv))
t_a = int(max(0, min(list(dev[:1]) + list(lv[:1]) + [T]) - 60))
rows = list(range(t_a, min(T, t_a + 240), 5))
tab = pd.DataFrame({c: z[c][rows] for c in cols}, index=rows).round(4)
for i in range(frac.shape[1]):
    tab[f"frac_{_sites[i]['name']}"] = np.round(frac[rows, i], 3)
print(tab.to_string())
fig, axs = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
tt = np.arange(T)
axs[0].plot(tt, z["freq_min"], lw=1, label="f min over buses")
axs[0].plot(tt, z["freq_max"], lw=1, label="f max over buses")
axs[0].set_ylabel("Hz"); axs[0].legend(fontsize=7)
axs[1].plot(tt, z["v_min"], lw=1, label="V min"); axs[1].plot(tt, z["v_max"], lw=1, label="V max")
axs[1].set_ylabel("pu"); axs[1].legend(fontsize=7)
axs[2].plot(tt, z["pd_dc"], lw=1, label="DC load MW"); axs[2].set_ylabel("MW"); axs[2].set_xlabel("t (s)")
for a in axs:
    a.grid(alpha=0.25, lw=0.5)
axs[0].set_title("S011 timeline (initial sweep lost synchronism at 2332 s)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "ieee39_S011_timeline.png"), dpi=130); plt.close(fig)
