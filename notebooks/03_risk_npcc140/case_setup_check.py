# %% [markdown]
# # NPCC 140-bus risk assessment, co-simulation setup (AMS 1.1.1 + ANDES 1.10.1)
# Findings of the first pass:
# * AMS ships npcc/npcc.m and npcc/npcc_uced.xlsx; ANDES ships npcc/npcc.raw, npcc.xlsx, npcc_full.dyr.
# * to_andes accepts only xlsx/json addfiles: npcc_uced.xlsx + andes npcc.xlsx works (27 GENROU, 21 GENCLS,
#   29 TGOV1, 24 IEEEX1, no PSS); PF and 10 s TDS run. npcc.xlsx contains Toggles (Line_2 trip at 1.0 s,
#   reclose at 1.1 s) that must be disabled.
# * AMS RTED on npcc_uced fails: Area table is empty, Bus.area points to 1..6, SFR/SR area = None.
# * No BusFreq / ACEc in the NPCC dynamic data (IEEE 39 has ACEc on bus 1, bias -1.0, busf = a BusFreq).
# This pass: patch areas/reserves, disable toggles, add BusFreq + ACEc, run RTED, dc2ac, PF, TDS 20 s.

# %%
import os
import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ltbams==1.1.1", "andes==1.10.1", "pypower"], check=True)

# %%
import numpy as np

import ams
import andes

andes.config_logger(stream_level=40)
ams.config_logger(stream_level=40)


def P(lbl, fn):
    try:
        print(lbl, fn())
    except Exception as e:  # noqa: BLE001
        print(lbl, "ERR", repr(e)[:300])


s = ams.load(ams.get_case("npcc/npcc_uced.xlsx"), setup=False, no_output=True)
P("SFR", lambda: s.SFR.as_df().to_string())
P("SR", lambda: s.SR.as_df().to_string())
P("NSR", lambda: s.NSR.as_df().to_string())
P("Bus area before", lambda: sorted(set(map(str, s.Bus.area.v))))

# %%
s.add("Area", dict(idx="AREA1", name="AREA1"))
s.add("Area", dict(idx="AREA2", name="AREA2"))
s.Bus.area.v = ["AREA1"] * s.Bus.n
for m in (s.SFR, s.SR, s.NSR):
    if m.n:
        m.area.v = (["AREA1", "AREA2"] * m.n)[:m.n]
s.setup()
s.RTED.run(solver="CLARABEL")
pmax = float(np.sum(s.StaticGen.get(src="pmax", attr="v", idx=s.StaticGen.get_all_idxes()))) * 100
print("RTED exit", s.RTED.exit_code, "| pg MW", round(float(s.RTED.pg.v.sum()) * 100),
      "| load MW", round(float(s.PQ.p0.v.sum()) * 100), "| pmax MW", round(pmax),
      "| pru MW", round(float(s.RTED.pru.v.sum()) * 100))
P("dc2ac", lambda: s.RTED.dc2ac())
P("dyn.link", lambda: s.dyn.link.head(5).to_string())
P("link has_gov count", lambda: int(s.dyn.link["gov_idx"].notna().sum()))

# %%
a = s.to_andes(addfile=andes.get_case("npcc/npcc.xlsx"), setup=False, no_output=True, default_config=True)
print("Toggle", a.Toggle.n, "| Area", a.Area.n, "| BusFreq", a.BusFreq.n, "| ACEc", a.ACEc.n)
a.Toggle.u.v = [0] * a.Toggle.n
b0 = list(a.Bus.idx.v)[0]
a.add("BusFreq", dict(idx="BF_ACE", bus=b0))
scale = pmax / 8700.0                       # IEEE 39 pmax = 8700 MW; ACEc bias there = -1.0
a.add("ACEc", dict(idx="ACE_1", bus=b0, bias=-1.0 * scale, busf="BF_ACE"))
a.setup()
print("after setup: Toggle u", list(a.Toggle.u.v), "| ACEc", a.ACEc.n, "| BusFreq", a.BusFreq.n,
      "| bias", round(-scale, 3))
a.TDS.config.no_tqdm = True
a.PFlow.run()
print("PF", a.PFlow.converged)
a.TDS.init()
print("init", a.exit_code)
a.TDS.config.tf = 20
a.TDS.run()
print("TDS20 exit", a.exit_code, "| f", round(float(a.BusFreq.f.v[0]) * 60, 4), "| ace", float(a.ACEc.ace.v[0]))

# %%
# Load buses and sizes for the scenario generator (MW), and gov coverage
pq = sorted(zip(np.round(np.asarray(s.PQ.p0.v) * 100, 1), s.PQ.bus.v), reverse=True)
print("n PQ", len(pq), "| n load buses", len({b for _, b in pq}), "| top 15", pq[:15])
print("load buses >= 100 MW:", sorted({int(b) for p, b in pq if p >= 100}))
print("gov models", {k: m.n for k, m in a.TurbineGov.models.items() if m.n},
      "| syn", {k: m.n for k, m in a.SynGen.models.items() if m.n})
