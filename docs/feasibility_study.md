# Feasibility Study: Coordinated and Uncoordinated Return on the IEEE 39-Bus System

Implementation: `notebooks/01_feasibility_study/feasibility_study.py`. Three data centers (DCs) of 300 MW each are studied.
The frequency metrics were later re-evaluated over the return window; see `feasibility_study_reevaluation.md`.

## Question
After a fault-induced CILR of 900 MW and the operator's re-dispatch, does an **uncoordinated all-at-once return** produce clearly worse security outcomes than a **coordinated return**?

## Setup
- **Co-simulation:**
  - AMS `ieee39_uced.xlsx` with RTED every 300 s, linked to ANDES `ieee39_full.xlsx`.
  - AGC PI every 4 s (kp 0.1, ki 0.05), capped by the procured RegUp, as in AMS `demo_AGC`.
  - ANDES TDS advanced in 1 s outer steps, with full-resolution trajectories saved.
- **Load:** native load = 0.8 × case load, held constant (isolates the DC effect).
- **DC loads:**
  - 3 constant-power PQs of 300 MW at buses 4, 16 and 26, pf 0.98.
  - The trajectory is written to `PQ.Ppf` every second.
- **Changes from the demo:**
  - Governor limits kept at the case values (the demo removes them).
  - RegUp = 1% of load (the demo uses 0.15%).
- **Timeline (1200 s):**
  1. All 3 DCs trip at t = 100 s (CILR 900 MW).
  2. RTED at 300 s sees the lost load (persistence forecast) and re-dispatches. This is the "operator re-dispatch".
  3. Return according to the policy.
- **UPS re-trip (Milano):**
  - A connected DC re-trips if |Δf| at its bus exceeds 0.3 Hz.
  - Automatic return after 30 s.
  - Lockout after 3 trips within 60 s (dip counting).

## Policies
| id | return | timing | RTED forecast of DC load |
|---|---|---|---|
| R0 | no trip | – | – |
| A_early | all-at-once step | t_trip + 30 s (static UPS, before re-dispatch) | persistence |
| A_late | all-at-once step | 420 s (after re-dispatch; DRUPS/manual) | persistence |
| B_late | staggered: DC i starts 420 + 60·i s, 60 s ramp each | 420–600 s | persistence |
| C_late | all three ramp together over 600 s (1.5 MW/s total) | 420–1020 s | persistence |
| D_ann | all-at-once step at the RTED boundary, announced | 600 s | announced (planned average) |

Sensitivities on A_late vs the best coordinated policy:
- RegUp at 0.5% and 2% of load
- native load at 0.7 and 0.85

## Metrics (per run)
- **Frequency:**
  - Max |Δf| for the system mean and for the worst bus.
  - f_min and f_max.
- **RoCoF:** max over a 0.5 s window.
- **Time outside ±0.036 Hz** (EI ε1 = 18 mHz × 2).
- **ACE:**
  - Clock-minute ACE in MW, using B estimated from capacity and 5% droop.
  - Number of minutes beyond the BAAL bound, with FTL = 60 ± 0.054 Hz (EI style). This is an indicator only, since the formal BAAL needs 30 consecutive minutes.
- **AGC:** fraction of time saturated at the RegUp cap.
- **UPS:** re-trip count and lockout.
- **Return quality:** energy not served to the DCs (MWh) as the cost of slower return, and the time until all DCs are back.
- **Solver:** exit codes and RTED failures.

## Decision rule (fixed before the runs)
**Proceed** if, in the base setting, **A_late** meets at least one of the conditions below, **while** the best of B/C/D meets none, **and** the gap in max |Δf| is ≥ 0.1 Hz. This must hold in at least 3 of the 4 sensitivities.
- max |Δf| ≥ 0.2 Hz (the lower end of the 0.2–0.5 Hz emergency range cited by Gupta–Kekatos from BAL-003)
- a BAAL-indicator minute
- a UPS re-trip

**Proceed with a narrower scope** if the separation appears only at low inertia or low reserve. In that case, the risk assessment adds a low-inertia IEEE 39 (H × 0.5) and a decommitment emulation.

**Stop** if |Δf| differences are < 0.05 Hz and no criterion separates the policies.

## Known simplifications
- RTED does not decommit units.
- Native load is constant.
- The DC is a constant-power load, so there is no motor re-acceleration and no recharge overshoot (not modelled in this study).
- Single-area ACE.
- The 1 s outer step limits how fast the re-trip logic reacts. Its effect on the trajectories themselves is small, because TDS runs at full resolution internally.
- PSS (IEEEST) disabled (`pss="off"`). In `ieee39_full` with ANDES 1.10.1, the IEEEST filter states (F1_x, F2_x) diverge to ~1e5 within 2 s of any load step, even a 3 × 100 MW trip, and the TDS stops converging. The exciters and governors stay in. The risk assessment re-enables the PSS with corrected filter constants (`pss_diagnostics.md`).
- Library versions pinned: `ltbams==1.1.1`, `andes==1.10.1`. With ltbams 1.3.0 + andes 2.0.0, even the unmodified AMS `demo_AGC` flow fails at t = 1 s (time step shrinks to zero).
- At 900 MW of DC load, the RTED `dc2ac` ACOPF does not converge at t = 0. The run then keeps the DC dispatch and the case voltages, and the ANDES power flow solves the AC state. Logged per run as `dc2ac_fail`.
