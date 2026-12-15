# %% [markdown]
# # Feasibility study: uncoordinated vs coordinated return of 3 x 300 MW data centers (IEEE 39)
# Design: docs/feasibility_study.md. Intended for a Kaggle session with internet access. Co-simulation skeleton adapted from
# LTB AMS examples/demonstration/demo_AGC.ipynb (GPL-3.0).

# %%
import subprocess
import sys

# Pinned: ltbams 1.3.0 + andes 2.0.0 fail even the plain AMS demo_AGC flow (TDS step -> 0 at t=1 s).
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ltbams==1.1.1", "andes==1.10.1", "pypower"], check=True)  # pypower: AMS dc2ac ACOPF

# %%
import json
import os
import time
from itertools import chain

import numpy as np
import pandas as pd

import ams
import andes

andes.config_logger(stream_level=40)
ams.config_logger(stream_level=40)
print("ams", ams.__version__, "| andes", andes.__version__)

OUT = "/kaggle/working/feasibility_study" if os.path.isdir("/kaggle/working") else os.path.join("results", "feasibility_study")
os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)

QUICK = False          # True: short smoke test (one policy, 360 s)
RUN_SENSITIVITY = True

BASE = dict(
    seed=2026,
    total_time=1200,
    rted_interval=300,
    agc_interval=4,
    kp=0.1,
    ki=0.05,
    reg_frac=0.01,            # RegUp/RegDn requirement as fraction of load
    native_scale=0.8,         # native load = scale * case load (constant)
    dc_buses=[4, 16, 26],
    dc_mw=300.0,
    dc_pf=0.98,
    t_trip=100.0,
    policy="R0",
    t_ret=420.0,
    stagger_gap=60.0,
    ramp_s=0.0,               # per-DC ramp duration (0 = step)
    announced=False,          # RTED uses planned DC trajectory (True) or current measurement (False)
    retrip=True,
    retrip_hz=0.3,
    retrip_delay=30.0,
    lockout_n=3,
    lockout_window=60.0,
    pss="off",                # "off" (IEEEST disabled, see build) or "on"
    gov_limits="original",    # "original" or "removed" (demo setting)
    ftl_hz=0.054,             # EI-style frequency trigger limit for BAAL indicator
    eps1_hz=0.018,
)

POLICIES = {
    "R0":      dict(policy="R0"),
    "A_early": dict(policy="step", t_ret=BASE["t_trip"] + 30.0),
    "A_late":  dict(policy="step", t_ret=420.0),
    "B_late":  dict(policy="stagger", t_ret=420.0, stagger_gap=60.0, ramp_s=60.0),
    "C_late":  dict(policy="ramp", t_ret=420.0, ramp_s=600.0),
    "D_ann":   dict(policy="step", t_ret=600.0, announced=True),
}


# %%
def planned_fraction(cfg, t):
    """Planned DC connection fraction l_i(t) in [0,1] for each DC (no re-trip)."""
    n = len(cfg["dc_buses"])
    if cfg["policy"] == "R0" or t < cfg["t_trip"]:
        return np.ones(n)
    out = np.zeros(n)
    for i in range(n):
        start = cfg["t_ret"] + (i * cfg["stagger_gap"] if cfg["policy"] == "stagger" else 0.0)
        ramp = cfg["ramp_s"] if cfg["policy"] in ("stagger", "ramp") else 0.0
        if t < start:
            out[i] = 0.0
        elif ramp <= 0:
            out[i] = 1.0
        else:
            out[i] = min(1.0, (t - start) / ramp)
    return out


class ReturnWrapper:
    """Planned trajectory + Milano-style UPS re-trip / delayed auto return / dip-count lockout."""

    def __init__(self, cfg):
        self.cfg = cfg
        n = len(cfg["dc_buses"])
        self.trip_until = np.full(n, -np.inf)   # re-tripped DC stays off until this time
        self.trip_log = [[] for _ in range(n)]
        self.locked = np.zeros(n, dtype=bool)
        self.events = []

    def fraction(self, t):
        f = planned_fraction(self.cfg, t)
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


LAST = {}


def diagnose(k=12):
    """After a failed run: the states/algebraics that moved most in the last step, and any non-finite values."""
    sa = LAST["sa"]
    out = {}
    for kind in ("x", "y"):
        v = np.asarray(getattr(sa.dae, kind))
        names = getattr(sa.dae, kind + "_name")
        bad = [names[i] for i in np.where(~np.isfinite(v))[0][:k]]
        order = np.argsort(-np.abs(v))[:k]
        out[kind] = dict(nonfinite=bad, largest=[(names[i], round(float(v[i]), 4)) for i in order])
    try:
        ts = sa.dae.ts
        ts.unpack()
        dx = np.abs(np.asarray(ts.x)[-1] - np.asarray(ts.x)[-2])
        dy = np.abs(np.asarray(ts.y)[-1] - np.asarray(ts.y)[-2])
        out["x_jump"] = [(sa.dae.x_name[i], round(float(dx[i]), 4)) for i in np.argsort(-dx)[:k]]
        out["y_jump"] = [(sa.dae.y_name[i], round(float(dy[i]), 4)) for i in np.argsort(-dy)[:k]]
        out["t_last"] = float(np.asarray(ts.t)[-1])
    except Exception as e:  # noqa: BLE001
        out["ts_err"] = repr(e)[:120]
    for kk, vv in out.items():
        print(kk, vv)
    return out


# %%
def build(cfg):
    sp = ams.load(ams.get_case("ieee39/ieee39_uced.xlsx"), setup=False, no_output=True)
    q_ratio = np.tan(np.arccos(cfg["dc_pf"]))
    mva = 100.0
    dc_idx = []
    for k, b in enumerate(cfg["dc_buses"]):
        idx = f"DC{k + 1}"
        sp.add("PQ", dict(idx=idx, name=idx, bus=b, p0=cfg["dc_mw"] / mva,
                          q0=cfg["dc_mw"] * q_ratio / mva))
        dc_idx.append(idx)
    sp.setup()
    sp.SFR.set(src="du", idx=sp.SFR.idx.v, attr="v", value=cfg["reg_frac"] * np.ones(sp.SFR.n))
    sp.SFR.set(src="dd", idx=sp.SFR.idx.v, attr="v", value=cfg["reg_frac"] * np.ones(sp.SFR.n))

    sa = sp.to_andes(addfile=andes.get_case("ieee39/ieee39_full.xlsx"),
                     setup=False, no_output=True, default_config=True)
    # frequency measurement at each DC bus (case has BusFreq only at some buses)
    bf_bus = list(sa.BusFreq.bus.v)
    for k, b in enumerate(cfg["dc_buses"]):
        if cfg.get("add_busfreq", True) and b not in bf_bus:
            sa.add("BusFreq", dict(idx=f"BF_DC{k + 1}", bus=b))
    sa.setup()
    sa.TDS.config.no_tqdm = True
    sa.TDS.config.criteria = 0
    if cfg["gov_limits"] == "removed":
        gov_idx = list(chain.from_iterable(m.idx.v for m in sa.TurbineGov.models.values()))
        sa.TurbineGov.set(src="VMAX", idx=gov_idx, attr="v", value=9999 * np.ones(sa.TurbineGov.n))
        sa.TurbineGov.set(src="VMIN", idx=gov_idx, attr="v", value=np.zeros(sa.TurbineGov.n))
    if cfg.get("pss", "off") == "off" and sa.IEEEST.n > 0:
        # IEEEST filter states (F1_x, F2_x) diverge within ~2 s of any load step in ieee39_full
        # (seen with ANDES 1.10.1); PSS disabled as a documented simplification.
        sa.IEEEST.set(src="u", idx=sa.IEEEST.idx.v, attr="v", value=np.zeros(sa.IEEEST.n))
    syg_idx = list(chain.from_iterable(m.idx.v for m in sa.SynGen.models.values()))
    sa.SynGen.set(src="ra", idx=syg_idx, attr="v", value=np.zeros(sa.SynGen.n))
    sa.PQ.config.p2p = 1
    sa.PQ.config.q2q = 1
    sa.PQ.config.p2z = 0
    sa.PQ.config.q2z = 0
    sa.PQ.pq2z = 0
    return sp, sa, dc_idx


def run_case(name, cfg):
    t0 = time.time()
    np.random.seed(cfg["seed"])
    sp, sa, dc_idx = build(cfg)
    LAST.update(sp=sp, sa=sa)   # kept for post-mortem inspection after a failed run
    mva = sa.config.mva
    f0 = sa.config.freq

    pq_all = list(sp.PQ.idx.v)
    nat_idx = [i for i in pq_all if i not in dc_idx]
    p0_nat_sp = np.array(sp.PQ.get(src="p0", attr="v", idx=nat_idx))
    q0_nat_sp = np.array(sp.PQ.get(src="q0", attr="v", idx=nat_idx))
    p0_nat_sa = np.array(sa.PQ.get(src="p0", attr="v", idx=nat_idx))
    q0_nat_sa = np.array(sa.PQ.get(src="q0", attr="v", idx=nat_idx))
    p_dc = cfg["dc_mw"] / mva * np.ones(len(dc_idx))
    q_dc = p_dc * np.tan(np.arccos(cfg["dc_pf"]))

    pmax_total = float(np.sum(sp.StaticGen.get(src="pmax", attr="v", idx=sp.StaticGen.get_all_idxes()))) * mva
    load_total = (cfg["native_scale"] * p0_nat_sp.sum() + p_dc.sum()) * mva
    bias_mw = -(pmax_total / (0.05 * f0)) * 0.1     # B [MW/0.1 Hz], capacity + 5% droop estimate

    # DC bus frequency measurement devices
    bf_bus = list(sa.BusFreq.bus.v)
    dc_bf_pos = []
    for b in cfg["dc_buses"]:
        if b in bf_bus:
            dc_bf_pos.append(bf_bus.index(b))
        else:
            print(f"WARNING: no BusFreq at bus {b}; re-trip check uses system mean bus 0")
            dc_bf_pos.append(0)

    maptab = sp.dyn.link.copy().fillna(False)
    for c, src in (("has_gov", "gov_idx"), ("has_dg", "dg_idx"), ("has_rg", "rg_idx")):
        maptab[c] = maptab[src].fillna(0, inplace=False).astype(bool).astype(int)
    for c in ["pg", "pru", "prd", "pgov", "prg", "pdg", "bu", "bd", "agov", "adg", "arg"]:
        maptab[c] = 0.0

    wrap = ReturnWrapper(cfg)
    T = int(cfg["total_time"])
    rec = {k: np.full(T, np.nan) for k in
           ["freq_mean", "freq_min", "freq_max", "ace_andes", "agc", "agc_cap", "pd_dc", "pd_total",
            "pg_ams", "pru_ams"]}
    rted_fail = []
    dc2ac_fail = []
    ac_ok = False
    ace_int = 0.0
    ace_raw = 0.0
    exit_msg = "ok"

    for t in range(T):
        frac = wrap.fraction(float(t))

        # ---- dispatch interval ----
        if t % cfg["rted_interval"] == 0:
            if cfg["announced"]:
                tt = np.arange(t, t + cfg["rted_interval"])
                dc_fore = np.mean([planned_fraction(cfg, float(x)) for x in tt], axis=0)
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
                try:  # retry without ramping constraints
                    sp.RTED.disable(["rru", "rrd"])
                    sp.RTED.update()
                    sp.RTED.run(solver="CLARABEL")
                except Exception as e:  # noqa: BLE001
                    print("RTED retry error:", e)
            if sp.RTED.exit_code != 0:
                exit_msg = f"RTED failed at t={t}"
                print(name, exit_msg)
                break
            ac_ok = False
            try:  # ACOPF only refines voltages; fall back to case voltages if it does not converge
                ac_ok = bool(sp.RTED.dc2ac(kloss=1.02 if t == 0 else 1))
            except Exception as e:  # noqa: BLE001
                print(name, "dc2ac error:", repr(e)[:120])
            if not ac_ok:
                dc2ac_fail.append(t)
                sp.RTED.run(solver="CLARABEL")  # restore the DC dispatch overwritten by the failed ACOPF
            maptab["pg"] = sp.RTED.get(src="pg", attr="v", idx=maptab["stg_idx"])
            maptab["pru"] = sp.RTED.get(src="pru", attr="v", idx=maptab["stg_idx"])
            maptab["prd"] = sp.RTED.get(src="prd", attr="v", idx=maptab["stg_idx"])
            maptab["bu"] = maptab["pru"] / max(maptab["pru"].sum(), 1e-9)
            maptab["bd"] = maptab["prd"] / max(maptab["prd"].sum(), 1e-9)
            maptab["pgov"] = maptab["pg"] * maptab["has_gov"] * maptab["gammap"]
            maptab["pdg"] = maptab["pg"] * maptab["has_dg"] * maptab["gammap"]
            maptab["prg"] = maptab["pg"] * maptab["has_rg"] * maptab["gammap"]
            g = {k: v for k, v in zip(maptab["gov_idx"], maptab["pgov"]) if bool(k)}
            if g:
                sa.TurbineGov.set(src="pref0", idx=list(g), attr="v", value=list(g.values()))
            g = {k: v for k, v in zip(maptab["dg_idx"], maptab["pdg"]) if bool(k)}
            if g:
                sa.DG.set(src="pref0", idx=list(g), attr="v", value=list(g.values()))
            g = {k: v for k, v in zip(maptab["rg_idx"], maptab["prg"]) if bool(k)}
            if g:
                sa.RenGen.set(src="Pref", idx=list(g), attr="v", value=list(g.values()))

        # ---- AGC interval ----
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
            bus_stg = sp.StaticGen.get(src="bus", attr="v", idx=sp.StaticGen.get_all_idxes())
            if ac_ok:
                v_stg = sp.Bus.get(src="v", attr="v", idx=bus_stg)
                sa.StaticGen.set(src="v0", idx=sp.StaticGen.get_all_idxes(), attr="v", value=v_stg)
            if ac_ok:
                sa.Bus.set(src="v0", idx=sp.RTED.vBus.get_all_idxes(), attr="v", value=sp.RTED.vBus.v)
            sa.PQ.set(src="p0", idx=nat_idx, attr="v", value=cfg["native_scale"] * p0_nat_sa)
            sa.PQ.set(src="q0", idx=nat_idx, attr="v", value=cfg["native_scale"] * q0_nat_sa)
            sa.PQ.set(src="p0", idx=dc_idx, attr="v", value=frac * p_dc)
            sa.PQ.set(src="q0", idx=dc_idx, attr="v", value=frac * q_dc)
            sa.PFlow.run()
            sa.TDS.init()
            if sa.exit_code != 0:
                exit_msg = "TDS init failed"
                print(name, exit_msg)
                break
        else:
            sa.PQ.set(src="Ppf", idx=nat_idx, attr="v", value=cfg["native_scale"] * p0_nat_sa)
            sa.PQ.set(src="Qpf", idx=nat_idx, attr="v", value=cfg["native_scale"] * q0_nat_sa)
            sa.PQ.set(src="Ppf", idx=dc_idx, attr="v", value=frac * p_dc)
            sa.PQ.set(src="Qpf", idx=dc_idx, attr="v", value=frac * q_dc)
            sa.TDS.config.tf = t
            sa.TDS.run()
            if sa.exit_code != 0:
                exit_msg = f"TDS error at t={t}: {sa.exit_code}"
                print(name, exit_msg)
                break
            ace_now = sa.ACEc.ace.v.sum()
            ace_raw = -(cfg["kp"] * ace_now + cfg["ki"] * ace_int)
            ace_int += ace_now

        fbus = np.array(sa.BusFreq.f.v) * f0
        wrap.check(float(t), frac, fbus[dc_bf_pos] - f0)
        rec["freq_mean"][t] = fbus.mean()
        rec["freq_min"][t] = fbus.min()
        rec["freq_max"][t] = fbus.max()
        rec["ace_andes"][t] = sa.ACEc.ace.v.sum() * mva
        rec["pd_dc"][t] = (frac * p_dc).sum() * mva
        rec["pd_total"][t] = sa.PQ.Ppf.v.sum() * mva if t > 0 else load_total
        rec["pg_ams"][t] = sp.RTED.pg.v.sum() * mva
        rec["pru_ams"][t] = sp.RTED.pru.v.sum() * mva

    # full-resolution trajectories (TDS internal steps)
    try:
        sa.dae.ts.unpack()
    except Exception:  # noqa: BLE001
        pass
    try:
        ts_t = np.asarray(sa.dae.ts.t)
        ts_f = np.asarray(sa.dae.ts.y)[:, sa.BusFreq.f.a] * f0
    except Exception:  # noqa: BLE001
        ts_t, ts_f = np.array([]), np.array([])
    if ts_t.size < 2 or ts_f.size == 0 or ts_f.shape[0] != ts_t.size:
        # fall back to the 1-s records (min/max over buses kept as two columns)
        keep = ~np.isnan(rec["freq_mean"])
        ts_t = np.arange(T, dtype=float)[keep]
        ts_f = np.column_stack([rec["freq_min"][keep], rec["freq_max"][keep]])

    df_rec = pd.DataFrame(rec)
    df_rec.index.name = "t"
    np.savez_compressed(os.path.join(OUT, "raw", f"{name}.npz"), ts_t=ts_t, ts_f=ts_f,
                        **{k: v for k, v in rec.items()})
    m = metrics(name, cfg, df_rec, ts_t, ts_f, f0, bias_mw, wrap)
    m.update(exit=exit_msg, rted_fail=str(rted_fail), dc2ac_fail=str(dc2ac_fail), wall_s=round(time.time() - t0, 1),
             pmax_total_mw=round(pmax_total), load_total_mw=round(load_total), bias_mw_0p1hz=round(bias_mw, 1))
    print(json.dumps(m))
    return m, df_rec


# %%
def metrics(name, cfg, d, ts_t, ts_f, f0, bias_mw, wrap):
    ok = ~np.isnan(d["freq_mean"].values)
    if np.asarray(ts_f).size == 0 or ok.sum() < 2:
        return dict(case=name, policy=cfg["policy"], reg_frac=cfg["reg_frac"],
                    native_scale=cfg["native_scale"], sim_end=int(ok.sum()))
    tt = np.asarray(ts_t)
    good = np.isfinite(tt)
    tt = tt[good]
    ff = np.asarray(ts_f)[good]
    f_mean = ff.mean(axis=1)
    df_mean = f_mean - f0
    # RoCoF over 0.5 s window on 0.05 s grid
    grid = np.arange(tt.min(), tt.max(), 0.05) if tt.size > 2 else np.array([0.0])
    fg = np.interp(grid, tt, f_mean) if tt.size > 2 else np.array([f0])
    w = 10
    rocof = np.abs(fg[w:] - fg[:-w]) / (w * 0.05) if fg.size > w else np.array([0.0])
    # 1-s records: clock-minute ACE (own B) and BAAL indicator
    f1 = d["freq_mean"].values[ok]
    n_min = len(f1) // 60
    baal_viol = 0
    for k in range(n_min):
        fa = f1[k * 60:(k + 1) * 60].mean()
        ace_cm = -10 * bias_mw * (fa - f0)   # sign convention: ACE = -10B(Fa-Fs), no tie-line term
        dfa = fa - f0
        if abs(dfa) < 1e-6:
            continue
        ftl = f0 - cfg["ftl_hz"] if dfa < 0 else f0 + cfg["ftl_hz"]
        baal = -10 * bias_mw * (ftl - f0) ** 2 / dfa
        if (dfa < 0 and ace_cm < baal) or (dfa > 0 and ace_cm > baal):
            baal_viol += 1
    agc = d["agc"].values[ok]
    cap = d["agc_cap"].values[ok]
    sat = float(np.mean(np.abs(np.abs(agc) - cap) < 1e-3 * np.maximum(cap, 1))) if agc.size else np.nan
    dc_ens = float(np.sum(cfg["dc_mw"] * len(cfg["dc_buses"]) - d["pd_dc"].values[ok]) / 3600.0)
    back = d["pd_dc"].values[ok] >= 0.999 * cfg["dc_mw"] * len(cfg["dc_buses"])
    after = np.where(back & (np.arange(back.size) > cfg["t_trip"]))[0]
    return dict(
        case=name, policy=cfg["policy"], reg_frac=cfg["reg_frac"], native_scale=cfg["native_scale"],
        max_abs_df_mean=round(float(np.max(np.abs(df_mean))), 4),
        max_abs_df_bus=round(float(np.max(np.abs(ff - f0))), 4),
        f_min=round(float(ff.min()), 4), f_max=round(float(ff.max()), 4),
        max_rocof=round(float(rocof.max()), 4),
        s_outside_2eps1=int(np.sum(np.abs(f1 - f0) > 2 * cfg["eps1_hz"])),
        baal_minutes=int(baal_viol),
        agc_sat_frac=round(sat, 3),
        retrips=len(wrap.events), lockout=bool(wrap.locked.any()),
        dc_energy_not_served_mwh=round(dc_ens, 2),
        t_all_back=int(after[0]) if after.size else -1,
        sim_end=int(np.sum(ok)),
    )


# %%
def probe(variants, total_time=20, policy="R0"):
    """Short runs to check that a setting initialises and simulates; one line per variant."""
    out = []
    for kw in variants:
        c = {**BASE, **POLICIES[policy], "total_time": total_time, **kw}
        try:
            m, _ = run_case("probe", c)
            out.append((kw, m.get("exit"), m.get("sim_end"), m.get("max_abs_df_mean")))
        except Exception as e:  # noqa: BLE001
            out.append((kw, "EXC " + repr(e)[:160], None, None))
    for o in out:
        print("PROBE", o)
    return out


# %%
def demo_check(T=4, add_dc=False, sa_setup_later=False):
    """Plain AMS demo_AGC flow (no DC wrapper) for a few seconds: isolates environment vs wrapper issues."""
    sp = ams.load(ams.get_case("ieee39/ieee39_uced.xlsx"), setup=not add_dc, no_output=True)
    if add_dc:
        for k, b in enumerate(BASE["dc_buses"]):
            sp.add("PQ", dict(idx=f"DC{k + 1}", name=f"DC{k + 1}", bus=b, p0=0.0, q0=0.0))
        sp.setup()
    sa = sp.to_andes(addfile=andes.get_case("ieee39/ieee39_full.xlsx"), setup=not sa_setup_later,
                     no_output=True, default_config=True)
    if sa_setup_later:
        sa.setup()
    sa.TDS.config.no_tqdm = True
    sa.TDS.config.criteria = 0
    gi = list(chain.from_iterable(m.idx.v for m in sa.TurbineGov.models.values()))
    sa.TurbineGov.set(src="VMAX", idx=gi, attr="v", value=9999 * np.ones(sa.TurbineGov.n))
    sa.TurbineGov.set(src="VMIN", idx=gi, attr="v", value=np.zeros(sa.TurbineGov.n))
    si = list(chain.from_iterable(m.idx.v for m in sa.SynGen.models.values()))
    sa.SynGen.set(src="ra", idx=si, attr="v", value=np.zeros(sa.SynGen.n))
    sa.PQ.config.p2p = 1
    sa.PQ.config.q2q = 1
    sa.PQ.config.p2z = 0
    sa.PQ.config.q2z = 0
    sa.PQ.pq2z = 0
    p0_sp, q0_sp = sp.PQ.p0.v.copy(), sp.PQ.q0.v.copy()
    p0_sa, q0_sa = sa.PQ.p0.v.copy(), sa.PQ.q0.v.copy()
    pq_idx = sp.PQ.idx.v
    sp.PQ.set(src="p0", idx=pq_idx, attr="v", value=0.8 * p0_sp)
    sp.PQ.set(src="q0", idx=pq_idx, attr="v", value=0.8 * q0_sp)
    sp.RTED.update()
    sp.RTED.run(solver="CLARABEL")
    ok_ac = sp.RTED.dc2ac(kloss=1.02)
    sa.StaticGen.set(src="p0", idx=sp.RTED.pg.get_all_idxes(), attr="v", value=sp.RTED.pg.v)
    bus_stg = sp.StaticGen.get(src="bus", attr="v", idx=sp.StaticGen.get_all_idxes())
    sa.StaticGen.set(src="v0", idx=sp.StaticGen.get_all_idxes(), attr="v",
                     value=sp.Bus.get(src="v", attr="v", idx=bus_stg))
    sa.Bus.set(src="v0", idx=sp.RTED.vBus.get_all_idxes(), attr="v", value=sp.RTED.vBus.v)
    sa.PQ.set(src="p0", idx=pq_idx, attr="v", value=0.8 * p0_sa)
    sa.PQ.set(src="q0", idx=pq_idx, attr="v", value=0.8 * q0_sa)
    sa.PFlow.run()
    sa.TDS.init()
    res = dict(add_dc=add_dc, sa_setup_later=sa_setup_later, dc2ac=bool(ok_ac), init=sa.exit_code)
    for t in range(1, T):
        sa.PQ.set(src="Ppf", idx=pq_idx, attr="v", value=0.8 * p0_sa)
        sa.PQ.set(src="Qpf", idx=pq_idx, attr="v", value=0.8 * q0_sa)
        sa.TDS.config.tf = t
        sa.TDS.run()
        if sa.exit_code != 0:
            res["tds_fail_t"] = t
            break
    res["f_hz"] = float(sa.BusFreq.f.v[1] * sa.config.freq)
    print("DEMO", res, "| ams", ams.__version__, "andes", andes.__version__)
    return res


# %%
def cfg_for(pol, **over):
    c = dict(BASE)
    c.update(POLICIES[pol])
    c.update(over)
    return c


results = []
runs = []
if QUICK:
    runs = [("A_late_quick", cfg_for("A_late", total_time=600, t_ret=330.0))]
else:
    runs = [(p, cfg_for(p)) for p in POLICIES]
    if RUN_SENSITIVITY:
        for tag, over in [("reg0.5", dict(reg_frac=0.005)), ("reg2", dict(reg_frac=0.02)),
                          ("nat0.7", dict(native_scale=0.7)), ("nat0.85", dict(native_scale=0.85))]:
            for p in ["A_late", "B_late", "C_late", "D_ann"]:
                runs.append((f"{p}__{tag}", cfg_for(p, **over)))

for name, cfg in runs:
    try:
        m, _ = run_case(name, cfg)
    except Exception as e:  # noqa: BLE001
        m = dict(case=name, exit=f"exception: {e!r}")
        print(name, "EXCEPTION", repr(e))
    results.append(m)
    pd.DataFrame(results).to_csv(os.path.join(OUT, "feasibility_summary.csv"), index=False)

summary = pd.DataFrame(results)
print(summary.to_string())

# %%
# GO / NO-GO (rule pre-registered in docs/feasibility_study.md)
def flags(r):
    return dict(df=r.get("max_abs_df_mean", 0) >= 0.2, baal=r.get("baal_minutes", 0) > 0,
                retrip=r.get("retrips", 0) > 0)


def verdict(sub):
    a = sub[sub.case.str.startswith("A_late")]
    coord = sub[sub.case.str.startswith(("B_late", "C_late", "D_ann"))]
    if a.empty or coord.empty or "max_abs_df_mean" not in sub:
        return "INCOMPLETE"
    ar = a.iloc[0].to_dict()
    best = coord.sort_values("max_abs_df_mean").iloc[0].to_dict()
    a_bad = any(flags(ar).values())
    b_bad = any(flags(best).values())
    gap = ar["max_abs_df_mean"] - best["max_abs_df_mean"]
    ok = a_bad and not b_bad and gap >= 0.1
    return f"{'SEPARATES' if ok else 'no'} | A_late {flags(ar)} vs best={best['case']} {flags(best)} | gap={gap:.3f} Hz"


if "case" in summary and not QUICK:
    base = summary[~summary.case.str.contains("__")]
    print("BASE:", verdict(base))
    n_sep = 0
    for tag in ["reg0.5", "reg2", "nat0.7", "nat0.85"]:
        v = verdict(summary[summary.case.str.endswith("__" + tag)].assign(
            case=lambda d: d.case.str.replace("__" + tag, "", regex=False)))
        n_sep += v.startswith("SEPARATES")
        print(tag, ":", v)
    print("FEASIBILITY VERDICT:", "GO" if verdict(base).startswith("SEPARATES") and n_sep >= 3 else
          "PARTIAL/NO-GO — inspect (see design doc)")

# %%
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
for p in POLICIES:
    fn = os.path.join(OUT, "raw", f"{p}.npz")
    if not os.path.exists(fn):
        continue
    z = np.load(fn)
    t1 = np.arange(len(z["freq_mean"]))
    ax[0].plot(z["ts_t"], z["ts_f"].mean(axis=1), label=p, lw=1)
    ax[1].plot(t1, z["pd_dc"], label=p, lw=1)
    ax[2].plot(t1, z["agc"], label=p, lw=1)
ax[0].set_ylabel("mean bus f [Hz]")
ax[1].set_ylabel("DC load [MW]")
ax[2].set_ylabel("AGC [MW]")
ax[2].set_xlabel("t [s]")
for a in ax:
    a.grid(True)
ax[0].legend(ncol=3, fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "feasibility_base.png"), dpi=120)
print("saved", OUT)
