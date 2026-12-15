# %% [markdown]
# # Feasibility study, re-evaluation: frequency metrics over the return window only
# **Declared post-hoc deviation from the pre-registered rule in `docs/feasibility_study.md`.**
# The pre-registered max|Δf| was taken over the whole run, so it is set by the over-frequency spike of the
# trip itself (≈0.337 Hz in every tripped case, before any return). That makes the gap 0 by construction.
# Here the same rule is applied with Δf, BAAL and |Δf|>2ε1 counted only after each case's return starts.
# Inputs: the saved raw traces of the feasibility-study run (Kaggle notebook output `feasibility_study`).
# No simulation is re-run.

# %%
import glob
import json
import os

import numpy as np
import pandas as pd

F0 = 60.0
T_TRIP = 100.0
DC_TOTAL = 900.0
BIAS_MW = -290.0     # MW / 0.1 Hz, from the feasibility study log
FTL = 0.054
EPS1 = 0.018

cands = glob.glob("/kaggle/input/**/raw/*.npz", recursive=True) or glob.glob("results/feasibility_study/raw/*.npz")
RAW = os.path.dirname(sorted(cands)[0])
SUMMARY = glob.glob(os.path.join(os.path.dirname(RAW), "feasibility_summary.csv"))
print("raw dir:", RAW, "| files:", len(cands))
OUT = "/kaggle/working/return_window_rescore" if os.path.isdir("/kaggle/working") else os.path.join("results", "return_window_rescore")
os.makedirs(OUT, exist_ok=True)


# %%
def return_start(pd_dc):
    """First second after the trip at which DC load rises 1 MW above its post-trip minimum."""
    t = np.arange(pd_dc.size)
    post = (t > T_TRIP) & np.isfinite(pd_dc)
    if not post.any():
        return np.nan
    pmin = np.nanmin(pd_dc[post])
    idx = np.where(post & (pd_dc > pmin + 1.0))[0]
    return float(idx[0]) if idx.size else np.nan


def baal_minutes(f1, t_from):
    """Clock minutes (ending after t_from) that violate BAAL; same formula as feasibility_study.metrics."""
    n = 0
    for k in range(len(f1) // 60):
        if (k + 1) * 60 <= t_from:
            continue
        fa = np.nanmean(f1[k * 60:(k + 1) * 60])
        dfa = fa - F0
        if not np.isfinite(fa) or abs(dfa) < 1e-6:
            continue
        ace = -10 * BIAS_MW * dfa
        ftl = F0 - FTL if dfa < 0 else F0 + FTL
        lim = -10 * BIAS_MW * (ftl - F0) ** 2 / dfa
        n += (dfa < 0 and ace < lim) or (dfa > 0 and ace > lim)
    return int(n)


def score(name, z):
    tt = np.asarray(z["ts_t"], float)
    ff = np.asarray(z["ts_f"], float)
    good = np.isfinite(tt)
    tt, ff = tt[good], ff[good]
    fm = ff.mean(axis=1)
    f1 = np.asarray(z["freq_mean"], float)
    pd_dc = np.asarray(z["pd_dc"], float)
    tr = return_start(pd_dc)
    pre = (tt >= T_TRIP) & (tt < (tr if np.isfinite(tr) else np.inf))
    ret = tt >= tr if np.isfinite(tr) else np.zeros_like(tt, bool)
    t1 = np.arange(f1.size)
    r1 = (t1 >= tr) & np.isfinite(f1) if np.isfinite(tr) else np.zeros_like(f1, bool)

    def mx(mask, arr):
        return round(float(np.max(np.abs(arr[mask] - F0))), 4) if mask.any() else np.nan

    agc = np.asarray(z["agc"], float)
    cap = np.asarray(z["agc_cap"], float)
    return dict(
        case=name, t_return_start=tr,
        max_df_whole=mx(np.ones_like(tt, bool), fm),
        max_df_trip_to_return=mx(pre, fm),
        max_df_return=mx(ret, fm),
        max_df_bus_return=round(float(np.max(np.abs(ff[ret] - F0))), 4) if ret.any() else np.nan,
        f_min_return=round(float(ff[ret].min()), 4) if ret.any() else np.nan,
        f_max_return=round(float(ff[ret].max()), 4) if ret.any() else np.nan,
        df_at_return_start=round(float(np.interp(tr, tt, fm) - F0), 4) if np.isfinite(tr) else np.nan,
        baal_min_return=baal_minutes(f1, tr) if np.isfinite(tr) else 0,
        s_outside_2eps1_return=int(np.sum(np.abs(f1[r1] - F0) > 2 * EPS1)),
        agc_mean_abs_mw=round(float(np.nanmean(np.abs(agc))), 1),
        agc_cap_mean_mw=round(float(np.nanmean(cap)), 1),
    )


rows = []
for fn in sorted(glob.glob(os.path.join(RAW, "*.npz"))):
    name = os.path.basename(fn)[:-4]
    if name == "probe":
        continue
    rows.append(score(name, np.load(fn)))
rs = pd.DataFrame(rows)
if SUMMARY:
    old = pd.read_csv(SUMMARY[0])[["case", "policy", "retrips", "lockout", "dc_energy_not_served_mwh",
                                   "baal_minutes", "max_abs_df_mean"]]
    rs = old.merge(rs, on="case", how="right")
pd.set_option("display.width", 250)
print(rs.to_string())
rs.to_csv(os.path.join(OUT, "return_window_rescore.csv"), index=False)


# %%
# Same rule as the pre-registered one, with the return-window metrics (declared deviation).
def flags(r):
    return dict(df=r["max_df_return"] >= 0.2, baal=r["baal_min_return"] > 0, retrip=r.get("retrips", 0) > 0)


def verdict(sub):
    a = sub[sub.case == "A_late"]
    coord = sub[sub.case.isin(["B_late", "C_late", "D_ann"])]
    if a.empty or coord.empty:
        return "INCOMPLETE"
    ar = a.iloc[0].to_dict()
    best = coord.sort_values("max_df_return").iloc[0].to_dict()
    gap = ar["max_df_return"] - best["max_df_return"]
    ok = any(flags(ar).values()) and not any(flags(best).values()) and gap >= 0.1
    return (f"{'SEPARATES' if ok else 'no'} | A_late {flags(ar)} df={ar['max_df_return']} vs best={best['case']} "
            f"{flags(best)} df={best['max_df_return']} | gap={gap:.3f} Hz")


lines = []
base = rs[~rs.case.str.contains("__")]
vb = verdict(base)
lines.append("BASE: " + vb)
n_sep = 0
for tag in ["reg0.5", "reg2", "nat0.7", "nat0.85"]:
    v = verdict(rs[rs.case.str.endswith("__" + tag)].assign(case=lambda d: d.case.str.replace("__" + tag, "", regex=False)))
    n_sep += v.startswith("SEPARATES")
    lines.append(f"{tag}: {v}")
lines.append("RESCORE VERDICT (post-hoc, return window): " +
             ("GO" if vb.startswith("SEPARATES") and n_sep >= 3 else "PARTIAL/NO-GO"))
print("\n".join(lines))
with open(os.path.join(OUT, "verdict.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")

# %%
# Was the trip transient over before the return? (residual |Δf| just before return start)
print(rs[["case", "t_return_start", "max_df_trip_to_return", "df_at_return_start", "max_df_return"]].to_string())
print(json.dumps({"n_cases": len(rs)}))

# %%
# Trace check at fixed seconds (base cases): Δf [Hz], DC load [MW], AMS dispatch [MW], AGC [MW]
fq = {c: np.load(os.path.join(RAW, c + ".npz")) for c in ["R0", "A_early", "A_late", "B_late", "C_late", "D_ann"]}
TS = [99, 110, 150, 250, 299, 305, 330, 360, 419, 450, 500, 599, 650, 900, 1199]
for key, fn in [("freq_mean", lambda v: round(float(v) - F0, 3)), ("pd_dc", lambda v: round(float(v))),
                ("pg_ams", lambda v: round(float(v))), ("agc", lambda v: round(float(v), 1))]:
    print(key)
    print(pd.DataFrame({c: [fn(z[key][s]) for s in TS] for c, z in fq.items()}, index=TS).to_string())
