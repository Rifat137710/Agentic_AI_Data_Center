# %% [markdown]
# # Power system stabilizer diagnostics: why do the IEEEST states in ieee39_full diverge after a load step?
# Standalone ANDES (no AMS), same pinned versions as the feasibility study. Independent of the feasibility-study run.
# 1. print the IEEEST data; 2. small-signal eigenvalues with PSS on/off;
# 3. time-domain 300 MW load step with PSS on/off and parameter variants.

# %%
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "andes==1.10.1"], check=True)

# %%
from itertools import chain

import andes
import numpy as np
import pandas as pd

andes.config_logger(stream_level=40)
print("andes", andes.__version__)
CASE = andes.get_case("ieee39/ieee39_full.xlsx")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def load(base_mods=True):
    sa = andes.load(CASE, setup=True, no_output=True, default_config=True)
    sa.TDS.config.no_tqdm = True
    sa.TDS.config.criteria = 0
    if base_mods:  # the same edits the feasibility study makes
        syg = list(chain.from_iterable(m.idx.v for m in sa.SynGen.models.values()))
        sa.SynGen.set(src="ra", idx=syg, attr="v", value=np.zeros(sa.SynGen.n))
        sa.PQ.config.p2p, sa.PQ.config.q2q, sa.PQ.config.p2z, sa.PQ.config.q2z = 1, 1, 0, 0
        sa.PQ.pq2z = 0
    return sa


sa0 = load(base_mods=False)
print("IEEEST n =", sa0.IEEEST.n)
print(sa0.IEEEST.as_df().to_string())
print("models present:", [k for k, m in sa0.models.items() if m.n > 0])

# %% [markdown]
# ## 2. Small-signal: max real part of eigenvalues

# %%
def set_ieeest(sa, **kw):
    for k, v in kw.items():
        sa.IEEEST.set(src=k, idx=sa.IEEEST.idx.v, attr="v", value=np.full(sa.IEEEST.n, float(v)))


VARIANTS = {
    "pss_off": dict(u=0),
    "pss_on_case": {},
    "pss_on_no_F1F2": dict(A1=0, A2=0, A3=0, A4=0, A5=0, A6=0),
    "pss_on_F_proper": dict(A1=0.02, A2=1e-4, A3=0.02, A4=1e-4, A5=0.02, A6=1e-4),
    "pss_on_KS_half": "half",
}


def apply(sa, var):
    if var == "half":
        sa.IEEEST.set(src="KS", idx=sa.IEEEST.idx.v, attr="v", value=0.5 * sa.IEEEST.KS.v.copy())
    else:
        set_ieeest(sa, **var)


rows = []
for name, var in VARIANTS.items():
    for use_mods in (False, True):
        sa = load(base_mods=use_mods)
        apply(sa, var)
        sa.PFlow.run()
        sa.TDS.init()
        try:
            sa.EIG.run()
            mu = np.asarray(sa.EIG.mu)
            k = np.argmax(mu.real)
            rows.append(dict(variant=name, base_mods=use_mods, n_eig=mu.size, max_real=round(mu.real.max(), 4),
                             at_imag=round(mu[k].imag, 3), n_pos=int((mu.real > 1e-6).sum())))
        except Exception as e:  # noqa: BLE001
            rows.append(dict(variant=name, base_mods=use_mods, error=repr(e)[:120]))
print(pd.DataFrame(rows).to_string())

# %% [markdown]
# ## 3. Time domain: +300 MW at one load bus at t = 1 s, 10 s total

# %%
def step_run(var, use_mods=True, dp_pu=3.0, tf=10.0):
    sa = load(base_mods=use_mods)
    apply(sa, var)
    sa.PFlow.run()
    sa.TDS.init()
    sa.TDS.config.tf = 1.0
    sa.TDS.run()
    i0 = sa.PQ.idx.v[0]
    p = sa.PQ.get(src="Ppf", idx=i0, attr="v")
    sa.PQ.set(src="Ppf", idx=i0, attr="v", value=p + dp_pu)
    sa.TDS.config.tf = tf
    ok = True
    try:
        sa.TDS.run()
    except Exception:  # noqa: BLE001
        ok = False
    ts = sa.dae.ts
    ts.unpack()
    t = np.asarray(ts.t)
    out = dict(variant=str(var)[:40], base_mods=use_mods, t_end=round(float(t[-1]), 3), ok=ok and t[-1] >= tf - 1e-6)
    if sa.IEEEST.n:
        for st in ("F1_x", "F2_x", "WO_x", "vss"):
            if hasattr(sa.IEEEST, st):
                v = getattr(sa.IEEEST, st)
                arr = ts.x[:, v.a] if v.v_code == "x" else ts.y[:, v.a]
                out["max|" + st + "|"] = float(np.nanmax(np.abs(arr))) if arr.size else np.nan
    w = ts.x[:, sa.GENROU.omega.a] if sa.GENROU.n else None
    if w is not None:
        out["min_f_hz"] = round(60.0 * float(np.nanmin(w)), 4)
    return out


rows = [step_run(var, use_mods) for name, var in VARIANTS.items() for use_mods in (False, True)]
for r, name in zip(rows, [n for n in VARIANTS for _ in (0, 1)]):
    r["variant"] = name
print(pd.DataFrame(rows).to_string())
