# Secure-Return Region and Guard

## 1. Purpose
This study sets limits on when and how fast data centers (DCs) may return. A fast frequency model is fitted to the
full co-simulation, its error is measured, and the resulting limits form a guard that checks a return plan before it
is executed.

Implementation: `src/dcreturn/sfr.py`, `src/dcreturn/guard.py` and `notebooks/04_secure_return_region/`.

## 2. Reduced-order frequency model
The centre-of-inertia model contains inertia, load damping, one aggregate droop governor with a lag, an AGC integral
limited by the regulation reserve, and the operator's re-dispatch. Re-dispatch and AGC set points pass through the
governor lag, as in the co-simulation.

### 2.1 Fit and held-out test (IEEE 39)
The model is fitted on 32 of the 59 valid risk-assessment runs and tested on the other 27.

Fitted values: inertia 2,681 MW s/Hz, damping about 0, governor gain 3,726 MW/Hz, governor lag 0.82 s, AGC gain 0.46.
These are effective values for the response of this case, not machine data.

| Held-out runs (27) | Median absolute error | Maximum absolute error | Spearman correlation | Share with model ≥ ANDES |
|---|---|---|---|---|
| Trajectory RMSE | 0.013 Hz | 0.023 Hz | | |
| Maximum frequency, whole run | 0.016 Hz | 0.022 Hz | 1.00 | 0 % |
| Maximum frequency deviation, return window | 0.017 Hz | 0.026 Hz | 0.99 | 19 % |
| RoCoF, return window | 0.017 Hz/s | 0.051 Hz/s | 0.92 | 67 % |

The model slightly under-predicts the frequency deviation, so a margin is required. The worst bus differs from the
mean of the buses by at most 0.047 Hz in the return window.

## 3. Guard rule
A return plan is accepted if, over the return window:
- the predicted maximum frequency deviation is at most **0.227 Hz**, which is the 0.3 Hz re-trip threshold minus the
  largest held-out model error (0.026 Hz) and the largest bus spread (0.047 Hz); and
- the predicted RoCoF is at most **0.449 Hz/s**.

The plan covers every tripped site, including sites that stay on backup, because their missing load still affects the
frequency. The margins come from validation runs on one system. They are not a formal proof.

## 4. Results (IEEE 39)
### 4.1 Region for a single block of load
14,580 combinations of size, delay (10-1,800 s), ramp (0-1,200 s) and re-dispatch time were evaluated with the model.
A block of up to 500 MW can return as a step at any delay, and up to 700 MW with any ramp of at least 10 s. Above that
the secure share of delay and ramp combinations falls quickly: 39-49 % at 900 MW and 24-34 % at 1,500 MW.

### 4.2 Guard against the full co-simulation (59 runs)
| | Re-trip in ANDES | No re-trip in ANDES |
|---|---|---|
| Accepted by the guard | 0 | 34 |
| Rejected by the guard | 15 | 10 |

The guard accepted no run that re-tripped. It rejected 10 of the 44 safe runs, so it is conservative.

### 4.3 Joint effect of several sites
In 1,021 of 1,024 multi-site plans every site passes the check on its own. In 456 of these (44.7 %) the combined plan
still fails, because the sites share the trip transient and the re-dispatch. Checking each site separately is therefore
not enough. These results use the reduced-order model only.

### 4.4 Frequency budget per site
The guard can be decentralized by giving each site a share of a frequency budget. With the linear model (AGC off), the
sum of the site contributions was never below the joint peak in the 1,024 plans. This rule accepted 514 plans against
565 for the joint check and accepted no plan that the joint check rejects. This was observed here and is not proven.
With the capped-AGC model the sum under-estimates the joint peak in 87 % of plans and must not be used.

## 5. Later evidence on the margin
The ANDES validation in `llm_agent_coordination.md` found model errors of up to 0.042 Hz, above the 0.026 Hz used in the
margin. The full margin of 0.073 Hz still held in every run. The error term should be fitted again with the new runs.

## 6. Limitations
- The fit and all guard validation use the IEEE 39-bus system. The guard has not been validated on NPCC.
- The guard checks frequency and RoCoF only, not voltage or line loading.

An error in an earlier evaluation, which removed sites that did not return within the run, was corrected. Only the
corrected results are given here.
