"""Scenario generator: multi-site data-center (DC) loss-and-return scenarios.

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

# NPCC sweep range (after the bus-capacity screening, docs/risk_assessment.md): in this NPCC setup the AC power flow fails at system load level
# 1.0 with even one 200 MW DC at any bus, and bus 49 is too weak at 0.6; the first sweep's normal runs all had load
# level <= 0.75 and loss of synchronism came with large single sites. Adopted range: total 500-3,000 MW, average site <= 300 MW
# (scenario_from_design max_site_mw), load level 0.60-0.75, bus 49 excluded.
FACTORS_NPCC_SWEEP = dict(FACTORS, total_mw=(500.0, 3000.0, "float"), native_scale=(0.60, 0.75, "float"))
NPCC_DC_BUSES = tuple(b for b in NPCC_LOAD_BUSES if b != 49)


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
