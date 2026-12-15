# Risk Assessment of Uncoordinated Return

## 1. Purpose
This study measures how often, and under which conditions, data centers (DCs) that return to the grid without
coordination cause frequency, reserve, voltage or loading problems. It covers the IEEE 39-bus and NPCC 140-bus systems.

Implementation: `src/dcreturn/cosim.py`, `src/dcreturn/scenarios.py`, `notebooks/02_risk_ieee39/` and
`notebooks/03_risk_npcc140/`.

## 2. Co-simulation
The co-simulation links real-time economic dispatch (RTED, LTB AMS), automatic generation control (AGC) and
time-domain simulation (TDS, ANDES).

| Item | Treatment |
|---|---|
| Sites | Any number of DCs, each with a bus, size, trip time, return time and ramp |
| Re-dispatch | RTED at t = 0, then every 300 s from `t_trip + t_redispatch`, rounded to whole seconds |
| Announced schedules | Used by the RTED only after the trip |
| Stabilizers | IEEEST in service with proper filter constants on IEEE 39 (`pss_diagnostics.md`); no PSS data in NPCC |
| Re-trip logic | A DC re-trips if the frequency deviation at its bus exceeds 0.3 Hz, returns after 30 s, and locks out after 3 trips in 60 s |
| Pre-trip screen | A run is excluded if the initial power flow does not converge or the minimum voltage is below 0.90 pu |
| Loss of synchronism | A run stops when the spread of bus frequencies stays above 1.5 Hz for 3 s |

Metrics: frequency deviation and rate of change of frequency (RoCoF) over the whole run and over the return window,
area control error (ACE) and the BAAL indicator, re-trips and lockouts, bus voltage, approximate line loading, time to
full return, and energy not served to the DCs. Line loading is a DC-flow approximation from bus angles.

`harness_verification_and_threshold_sweep.py` checks the co-simulation against the feasibility study and sweeps the
re-trip threshold from 0.2 to 0.5 Hz.

## 3. IEEE 39-bus system
### 3.1 Design
A 64-point scrambled Sobol design varies the number of sites (3-10), total DC load (300-1,500 MW), share of static
UPS, ramp scale (0.1-10), re-dispatch delay (120-600 s) and native load level (0.6-1.0). Every site follows its own
backup behaviour. The horizon is the last planned return plus 300 s, at most 3,600 s.

### 3.2 Excluded cases
Five of the 64 cases have no acceptable operating point before any event: four place 248-369 MW at bus 12, which is
supplied through two transformers, and one has a minimum voltage of 0.827 pu. They are reported as infeasible before
the trip and are not counted as dynamic failures. The 0.90 pu limit is a modelling choice.

### 3.3 Results (59 valid cases)
| Metric | Median | 90th percentile | Maximum |
|---|---|---|---|
| Frequency deviation in the return window (Hz) | 0.204 | 0.368 | 0.424 |
| RoCoF in the return window (Hz/s) | 0.085 | 0.19 | 0.26 |
| Re-trips per case | 0 | 6.6 | 24 |
| DC energy not served (MWh) | 193 | 832 | 1,309 |

- In 15 of the 59 cases the deviation reaches 0.3 Hz and at least one DC re-trips. In 6 cases a DC is locked out.
- Estimated line loading exceeds 100 % in the return window in 13 cases.
- Bus voltage leaves the 0.9-1.1 pu range in the return window in 51 cases, almost always above 1.1 pu. This result
  needs care, because the voltage set points were not tuned.

### 3.4 Influential factors
Spearman rank correlations are used for screening only (59 cases, no correction for multiple tests).
- **Total DC load** dominates: 0.83 with frequency deviation, 0.69 with RoCoF and 0.71 with re-trips.
- **Backup mix:** a larger share of static UPS lowers energy not served (-0.63).
- **Re-dispatch delay** affects control-area metrics (BAAL indicator 0.43, AGC saturation 0.42), not frequency
  deviation or re-trips.
- **Native load level** drives line loading (0.76 in the return window).
- **Number of sites and ramp scale** show no clear effect on frequency deviation or re-trips.

### 3.5 Superseded initial sweep
In the initial sweep a non-integer re-dispatch time meant that no case was re-dispatched after t = 0, and some runs ran
out of memory. Both faults were corrected and all 64 cases were rerun. The initial results are void and are not used.
The notebooks are kept in `notebooks/archive/` for traceability.

## 4. NPCC 140-bus system
### 4.1 Case preparation
- The scripted line trip in the ANDES case is disabled, and the system is treated as one balancing area.
- Frequency measurements are added at the generator buses. The ACE bias is scaled from the IEEE 39 value by installed
  capacity, which is an assumption.
- Dispatch limits of the 29 governed units are aligned with their governor limits. The minimum governor limit of three
  small units is set to zero. The 19 units without a governor model are held at their initial dispatch.
- Loads are constant impedance. With constant-power loads, a weak area near bus 126 collapses at about 30 s. IEEE 39
  uses constant-power loads, so the two systems differ in load model.
- No generator ramp limits are imposed in the dispatch.

### 4.2 Bus-capacity screening and study range
An initial sweep (1-7 GW) gave only 9 normal runs out of 64: 42 failed the pre-trip screen, 12 lost synchronism and 1
stopped with a numerical error. Screening single DCs at 65 load buses showed that at full load level the power flow
fails at every bus even with one 200 MW DC, while at a load level of 0.6 all buses except bus 49 accept 400 MW. The
main sweep therefore uses 0.5-3 GW of DC load, an average site of at most 300 MW, a load level of 0.60-0.75, and
excludes bus 49. The NPCC results describe a lightly loaded system.

### 4.3 Results (59 valid cases of 64)
- Four cases failed the pre-trip screen and one lost synchronism 60 s after the trip (10 sites, 2.7 GW).
- No DC re-tripped or locked out in the 59 valid cases. The frequency deviation after the first return has a median of
  0.077 Hz, a 90th percentile of 0.113 Hz and a maximum of 0.255 Hz, below the 0.3 Hz re-trip threshold.
- On this lightly loaded system, uncoordinated return of 0.5-3 GW was not a frequency problem, unlike on IEEE 39.
- Voltages reach 1.13-1.27 pu after the trip and fall as low as 0.55 pu in the return window (median minimum 0.96 pu).
  These values are not treated as findings until the voltage control of the case has been checked.
- Estimated line loading is above rating in every case, even before the trip, so the case ratings cannot be used here.

## 5. Assumptions and limitations
- Backup delays and ramps are assumed distributions consistent with the cited sources, not measured values.
- AGC is capped at the procured regulation reserve.
- The DC power factor is 0.98, and generator armature resistance is zero.
- The economic dispatch does not decommit units.
