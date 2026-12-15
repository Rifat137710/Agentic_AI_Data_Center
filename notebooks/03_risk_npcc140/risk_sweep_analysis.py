# %% [markdown]
# # NPCC 140-bus risk assessment: analysis of the sweep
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

OUT = "/kaggle/working/npcc140_analysis"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 200)

# %% [markdown]
# ## Risk-sweep analysis (NPCC 140-bus): merge parts 0-3, exits by factor, Spearman screening, flags, risk maps
# Inputs: the four NPCC sweep notebooks (64 rows, total DC 0.5-3 GW, load level 0.60-0.75, bus 49 excluded).
# Same harness and screens as the IEEE 39 sweep.


# %%
SWEEP = "npcc140_sweep_part"
files = sorted(f for f in glob.glob("/kaggle/input/**/*_summary.csv", recursive=True) if SWEEP in f)
print("\n".join(files))
PRIO = {"shard": 0, "redo": 1, "fix": 2}


def prio(path):
    b = os.path.basename(path)
    return max([v for k, v in PRIO.items() if k in b] or [0])


design = pd.read_csv(sorted(f for f in glob.glob("/kaggle/input/**/design.csv", recursive=True) if SWEEP in f)[0])
FACT = list(scenarios.FACTORS_NPCC_SWEEP)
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

df.to_csv(os.path.join(OUT, "npcc140_merged.csv"), index=False)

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
early = pd.DataFrame(early) if early else pd.DataFrame(columns=["case", "v_min_t0", "v_min_pre_trip"])
early.to_csv(os.path.join(OUT, "npcc140_pretrip_check.csv"), index=False)
df = df.merge(early, on="case", how="left")
print("pre-trip state of ok rows (worst 8 by v_min before the trip):")
print(early.sort_values("v_min_pre_trip").head(8).to_string(index=False))
print("ok rows with no raw record:", early[early.v_min_t0.isna()]["case"].tolist())
bad = early[early.v_min_t0 < VMIN_PRETRIP]["case"].tolist()
print(f"ok rows failing the pre-trip screen (v_min at t=0 < {VMIN_PRETRIP}):", bad)
m_bad = df["case"].isin(bad)
df.loc[m_bad, "exit"] = "pre-trip AC infeasible"
df.loc[m_bad, "screen_note"] = "screened post hoc: v_min at t=0 < 0.90 pu (outside the emergency voltage range before any event)"
df.to_csv(os.path.join(OUT, "npcc140_merged.csv"), index=False)

print("\nexit status over the 64 design rows:")
print(df["exit"].value_counts().to_string())
ok = df[df["exit"] == "ok"].copy()
print("ok rows:", len(ok))

# %% [markdown]
# ### Metrics
# Loss of DC load is an over-frequency event, so f_max / max_df_return carry the frequency risk;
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
rho.round(3).to_csv(os.path.join(OUT, "npcc140_spearman_rho.csv"))
pv.to_csv(os.path.join(OUT, "npcc140_spearman_p.csv"))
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
ax.set_title(f"NPCC 140: factor vs metric, Spearman rho (n={len(ok)}; numbers shown where |rho|>=0.3, p<0.05)\n"
             "above the line: design factors; below: derived scenario features", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "npcc140_spearman.png"), dpi=150)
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
flags.to_csv(os.path.join(OUT, "npcc140_flags.csv"), index=False)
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
    if scenarios.FACTORS_NPCC_SWEEP.get(x, (0, 0, ""))[2] == "log":
        ax.set_xscale("log")
    if scenarios.FACTORS_NPCC_SWEEP.get(y, (0, 0, ""))[2] == "log":
        ax.set_yscale("log")
    worst = d.nlargest(3, metric)
    for _, r in worst.iterrows():
        ax.annotate(r["case"], (r[x], r[y]), textcoords="offset points", xytext=(5, 4), fontsize=7, color="#333")
    fig.colorbar(sc, ax=ax, label=label)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_title(f"NPCC 140: {label} (n={len(d)}; 3 worst labelled)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)
    return x, y


for m, lab in [("max_df_return", "max |df| after first return (Hz)"), ("retrips", "re-trips (count)"),
               ("dc_energy_not_served_mwh", "DC energy not served (MWh)"), ("max_rocof_return", "max RoCoF after return (Hz/s)")]:
    if m in ok.columns:
        print(m, "map axes:", risk_map(m, lab, f"npcc140_map_{m}.png"))
# fixed axes used in the plan: size x ramp
risk_map("max_df_return", "max |df| after first return (Hz)", "npcc140_map_total_mw_x_ramp.png", "total_mw", "ramp_scale")

# %%
# Worst runs by each key metric
for m in ["max_df_return", "retrips", "dc_energy_not_served_mwh"]:
    print(f"\nworst 5 by {m}:")
    print(ok.nlargest(5, m)[["case"] + FACT + [m]].to_string(index=False))

# %%
summary = dict(n_rows=int(len(df)), n_ok=int(len(ok)), exits=df["exit"].value_counts().to_dict(),
               flags=flags.drop(columns="case").sum().astype(int).to_dict(),
               top_factor_per_metric={m: rho.loc[FACT, m].abs().idxmax() for m in METRICS if rho[m].notna().any()})
with open(os.path.join(OUT, "npcc140_analysis_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=1, default=str)
print(json.dumps(summary, indent=1, default=str))
print("saved", sorted(os.listdir(OUT)))


# %% [markdown]
# ### Which factors separate ok runs from failed ones (pre-trip screen, loss of synchronism)

# %%
df["exit_group"] = np.where(df["exit"] == "ok", "ok",
                   np.where(df["exit"].astype(str).str.startswith("pre-trip"), "pre-trip screen",
                   np.where(df["exit"].astype(str).str.contains("synchron"), "loss of synchronism", "other")))
cols = [c for c in FACT + ["max_site_mw", "max_step_mw", "first_return_s"] if c in df.columns]
print(df.groupby("exit_group")[cols].median().T.round(3).to_string())
print(df.groupby("exit_group").size().to_string())
lost = df[df.exit_group == "loss of synchronism"]
if len(lost):
    print("loss-of-synchronism rows:")
    print(lost[["case", "exit"] + cols].to_string(index=False))
df.to_csv(os.path.join(OUT, "npcc140_merged.csv"), index=False)
