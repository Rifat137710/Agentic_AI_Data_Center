# Secure Return of Large AI Data-Center Loads after Grid Faults

## Overview
A grid fault can make many data centers transfer to backup power at the same time. In July 2024, about 1,500 MW of
data-center load left the Eastern Interconnection in this way, and about 1,260 MW stayed off for hours (NERC Incident
Review, January 2025). Operators then reduce generation to match the lower load. If the data centers return suddenly and
without coordination, the grid can face a large power deficit. NERC has identified the lack of coordination on how and
when such loads should return as an open gap.

This project studies that return. It measures the risk, derives limits for a secure return, and evaluates methods that
coordinate several data centers within those limits.

## Research questions and status
| | Research question | Approach | Status |
|---|---|---|---|
| RQ1 | What risk does uncoordinated return create? | Dispatch, AGC and dynamic co-simulation on IEEE 39-bus and NPCC 140-bus systems | Completed on both systems |
| RQ2 | When and how fast may data centers return securely? | Fitted reduced-order frequency model with a validated safety margin | Completed on IEEE 39-bus; NPCC validation planned |
| RQ3 | How should several data centers coordinate their return? | Fixed rule, optimization-based scheduling, and safe multi-agent reinforcement learning, all constrained by the secure-return guard | In development; no results yet |
| RQ4 | Can language-model agents follow written operating agreements safely? | One agent per data center, with plans checked by the guard and an agreement check | Preliminary evaluation completed with one open model |

## Method
1. **Scenario generation.** Multi-site scenarios vary the number, size and location of data centers, backup type, return
   delay, ramp rate, re-dispatch delay and system load.
2. **Co-simulation.** Real-time economic dispatch and AGC (LTB AMS) are linked to time-domain dynamic simulation (ANDES),
   with under- and over-frequency re-trip logic for each data center.
3. **Secure-return guard.** A fast frequency model predicts the effect of a joint return plan. A plan is accepted only if
   the predicted frequency deviation and rate of change stay within limits that include a margin for model error.
4. **Coordination.** Candidate plans are checked by the guard before execution and validated in the full co-simulation.

## Main results
**Risk of uncoordinated return**
- IEEE 39-bus: in 15 of 59 valid cases the frequency deviation reached 0.3 Hz and data centers disconnected again.
  Total data-center load is the dominant factor.
- NPCC 140-bus, lightly loaded: no data center disconnected again in 59 valid cases (largest deviation 0.255 Hz).

**Secure-return guard (IEEE 39-bus)**
- The guard accepted none of the 15 co-simulation runs with a re-trip. It rejected 10 of the 44 safe runs.
- In 44.7 % of multi-site plans in which every site passes alone, the combined plan fails. Data centers must therefore be
  checked jointly.

**Language-model agents (IEEE 39-bus, 48 scenarios)**

| Method | Unsafe plans | Agreement violations per scenario | All data centers back, median |
|---|---|---|---|
| Uncoordinated return | 39.6 % | 8.4 | 25.0 min |
| Rule-following script | 6.2 % | 0 | 21.3 min |
| Language-model agents, no checks | 8.3 % | 5.3 | 21.8 min |
| Language-model agents, guard and agreement check | 0 % | 0 | 22.0 min |

- The tested model misread its operating agreement in 75 % of first proposals and rarely corrected the plan after feedback.
- No guarded plan disconnected again in the full co-simulation.
- The agents did not outperform the rule-following script. Safety came from the guard and the agreement check.

## Repository structure
```
src/dcreturn/
  scenarios.py    scenario generator
  cosim.py        dispatch, AGC and dynamic co-simulation
  dc_load.py      return-transient load model of a data center
  sfr.py          reduced-order frequency model and secure-return region
  guard.py        acceptance check for return plans
  agents.py       language-model agents, agreement check and baselines
notebooks/
  01_feasibility_study/       feasibility study and model checks
  02_risk_ieee39/             risk assessment, IEEE 39-bus
  03_risk_npcc140/            risk assessment, NPCC 140-bus
  04_secure_return_region/    frequency-model fit, region and guard evaluation
  05_agent_coordination/      agent evaluation and dynamic validation
  archive/                    superseded initial sweeps, kept for traceability
docs/                         study reports and related work
```

## Documentation
- [Feasibility study](docs/feasibility_study.md) and its [re-evaluation](docs/feasibility_study_reevaluation.md)
- [Risk assessment](docs/risk_assessment.md)
- [Secure-return region and guard](docs/secure_return_region.md)
- [Coordination with language-model agents](docs/llm_agent_coordination.md)
- [Power system stabilizer diagnostics](docs/pss_diagnostics.md)
- [Related work](docs/related_work.md)

## Reproducing the studies
The notebooks are self-contained scripts in percent-cell format for a Kaggle session with internet access. They install
the pinned versions `ltbams==1.1.1` and `andes==1.10.1` and contain the module versions used for each run.

1. Run the notebooks of a folder in order: sweep parts first, then the analysis.
2. Attach the output of the earlier notebooks as input. Each notebook states the inputs it needs.
3. The agent evaluation needs a GPU session (two T4 GPUs were used). All other notebooks run on CPU.

Seeds are fixed in the notebooks. File and folder names were standardized after the runs, so outputs of earlier runs may
have different names. Raw outputs are not stored in this repository.

For local use of the modules, `environment.yml` lists the main dependencies.

## Limitations
- The guard margin is based on validation runs on one system, not on a formal proof.
- The guard covers frequency only. Voltage and line loading are reported but not constrained.
- Backup delays and ramps are assumed distributions, and the operating agreements are illustrative texts.
- The agent evaluation uses one small open model, one seed and one test system.

## Planned work
- Implement and evaluate the coordination methods of RQ3.
- Fit the guard margin again with all validation runs, and validate the guard on the NPCC 140-bus system.
- Extend the agent evaluation to stronger models, more agreement texts and several seeds.

## Author
Md. Rifat Rahman
