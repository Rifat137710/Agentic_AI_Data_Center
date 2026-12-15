# Feasibility Study: Re-evaluation over the Return Window

This note records a declared, post-hoc change to the decision metric. It uses the saved traces of the feasibility study
(22 cases, all completed) and `notebooks/01_feasibility_study/return_window_rescore.py`. No simulation was re-run.

## Reason for the re-evaluation
The pre-registered max|Δf| was taken over the whole run. In every tripped case it equals the over-frequency
spike of the trip itself (≈ +0.25 Hz mean, 0.337 Hz worst bus), which happens before any return. The gap
between policies is therefore 0 by construction, and the original verdict (partial, or stop) says nothing about
the return. The re-evaluation applies the same rule with Δf, BAAL and |Δf| > 2ε1 counted only from each case's
return start (first second the DC load rises 1 MW above its post-trip minimum).
**This is a change made after seeing results and must be reported as such.**

## Result
| Setting | A_late max|Δf| (return) | Best coordinated | its max|Δf| | Gap | Separates |
|---|---|---|---|---|---|
| base | 0.327 | D_ann | 0.122 | 0.205 | yes |
| reg0.5 | 0.320 | D_ann | 0.121 | 0.199 | yes |
| reg2 | 0.327 | D_ann | 0.122 | 0.205 | yes |
| nat0.7 | 0.321 | D_ann | 0.121 | 0.200 | yes |
| nat0.85 | 0.328 | C_late (BAAL flag) | 0.129 | 0.198 | no |

Verdict after re-evaluation: **proceed** (base + 3 of 4 sensitivities). The gap is ≈ 0.2 Hz, about 2× the 0.1 Hz bar.

## What drives it (trace check, base cases)
- After the trip, Δf sits at about +0.25 Hz from t=110 to 299 s. AGC is pinned at its cap (about −25 MW), so only governor
  droop acts until RTED at t=300 re-dispatches 914 MW down. After that, Δf ≈ −0.007 Hz.
- **A_late** (900 MW step at 420 s): the dip is about 0.33 Hz, above the 0.3 Hz re-trip threshold. The DCs enter a
  **return/re-trip cycle**: they are on for 2 s, the frequency drops to −0.329 Hz, all three re-trip, wait the 30 s
  re-trip delay and return again. This repeats about every 31 s (edges at 420, 451, 482, ...). The DCs are on for only
  52 s of the 780 s after 420, which gives 262 MWh not served. `retrips = 78` is correct: 26 cycles × 3 DCs. Lockout
  (3 trips in 60 s) never fires, because the cycle is longer than 30 s.
- **D_ann** (announced step at 600 s) coincides with the RTED at 600 s, which already dispatched for the returning load. Hence the
  small dip (0.12 Hz).
- **B_late** (stagger) reaches Δf ≈ −0.255 Hz at 599 s, just before the RTED catches up. **C_late** (600 s ramp) holds about −0.08 Hz for minutes,
  which accounts for its BAAL minutes.

## Limitations
1. Post-hoc metric window (above).
2. The A_late outcome is close to the threshold: a 0.33 Hz dip against a 0.3 Hz re-trip threshold. The risk assessment therefore sweeps the threshold.
3. The benefit of coordination here is mostly *timing relative to the RTED*, not the shape of the return. This
   motivates studying return timing relative to the dispatch cycle.
4. AGC is too small to matter (cap about 25–46 MW against a 900 MW event). The reg0.5 and reg2 sensitivities are therefore uninformative.
5. D_ann's AMS dispatch is 4154 MW (vs 4648) already at t < 300. The announced schedule was used by the first RTED
   before the trip; the later co-simulation uses it only after the trip.
6. PSS off; dc2ac fallback used in several runs.
