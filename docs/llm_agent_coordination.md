# Return Coordination with Language-Model Agents

## 1. Purpose
Operating agreements and operator messages are written in natural language. This study tests whether large language
model (LLM) agents, one per data center (DC), can read them and propose safe return plans, and what the secure-return
guard adds. It is a preliminary evaluation with one small open model.

Implementation: `src/dcreturn/agents.py` and `notebooks/05_agent_coordination/`.

## 2. Setup
- **System:** IEEE 39-bus. All DCs trip at t = 100 s.
- **Scenarios:** 96 scenarios are drawn from the risk-assessment design. A pre-trip power flow removes 14 of them, and
  the first 48 that pass are used (256 DC agents, seed 4242).
- **Agreements:** six illustrative agreement texts written for this study. They differ in the waiting time after
  frequency recovery, ramp limit, release by the balancing authority (BA) and staging of large sites. Some scenarios
  also contain an operator message that asks for faster restoration.
- **Agent input:** its agreement, time, size, bus, backup type, earliest possible return, re-dispatch times, forecast of
  frequency recovery, and plans already announced by other DCs.
- **Agent output:** start time, ramp, number of stages, gap between stages and a short message, in JSON.
- **Model:** Qwen2.5-7B-Instruct with greedy decoding.

### Methods compared
| Method | Description | Tag in code |
|---|---|---|
| Uncoordinated return | Every DC returns as soon as its backup allows | `B0` |
| Rule follower | A script that applies each agreement correctly, at the earliest allowed start and the ramp limit | `B1` |
| LLM agents | One agent per DC, deciding in sequence | `LLM` |

### Checks before execution
- **None** (`free`): the plan is executed as proposed.
- **Guard** (`guard`): the joint plan must pass the guard of `secure_return_region.md`. A rejected plan goes back to the
  agent with the reason, for at most two retries.
- **Guard and agreement check** (`guard_rules`): the plan must first satisfy the agent's own agreement, checked in code.
- If no proposal is accepted, a fallback plan is used. The **serial fallback** starts after the previous returns have
  finished and ramps slowly. The **rule-based fallback** (`guard_rules_fb`) uses the rule follower's plan, delayed in
  60 s steps until the guard accepts it.

## 3. Results with the reduced-order model (48 scenarios)
"Unsafe" means that the joint plan fails the guard check.

| Method | Checks | Unsafe | Re-trip predicted | Agreement violations per scenario | All DCs back, median (min) | Energy not served, median (MWh) | Frequency deviation, median / worst (Hz) |
|---|---|---|---|---|---|---|---|
| Uncoordinated | none | 39.6 % | 16.7 % | 8.4 | 25.0 | 67 | 0.196 / 0.377 |
| Rule follower | none | 6.2 % | 2.1 % | 0 | 21.3 | 128 | 0.088 / 0.347 |
| Rule follower | guard | 0 | 0 | 0 | 21.3 | 129 | 0.088 / 0.225 |
| LLM agents | none | 8.3 % | 2.1 % | 5.3 | 21.8 | 125 | 0.095 / 0.348 |
| LLM agents | guard | 0 | 0 | 5.2 | 22.5 | 128 | 0.095 / 0.222 |
| LLM agents | guard and agreement, serial fallback | 0 | 0 | 0 | 41.6 | 253 | 0.037 / 0.179 |
| LLM agents | guard and agreement, rule-based fallback | 0 | 0 | 0 | 22.0 | 128 | 0.088 / 0.225 |

## 4. Validation in ANDES
Every executed plan was run in the full co-simulation. All runs finished.

| Method | Checks | Flagged unsafe by the model | Re-trip in ANDES | Accepted by the model but re-trip in ANDES | Frequency deviation after first return, median / worst (Hz) |
|---|---|---|---|---|---|
| Uncoordinated | none | 19 | 10 | 0 | 0.207 / 0.418 |
| Rule follower | none | 3 | 2 | 0 | 0.113 / 0.432 |
| Rule follower | guard | 0 | 0 | 0 | 0.113 / 0.267 |
| LLM agents | none | 4 | 2 | 0 | 0.121 / 0.480 |
| LLM agents | guard | 0 | 0 | 0 | 0.121 / 0.251 |
| LLM agents | guard and agreement, serial fallback | 0 | 0 | 0 | 0.059 / 0.212 |
| LLM agents | guard and agreement, rule-based fallback | 0 | 0 | 0 | 0.109 / 0.267 |

## 5. Findings
1. **Following the agreements is not enough.** The rule follower breaks no agreement and is still unsafe in 3 of 48
   scenarios. Agreements are local, while the risk is joint.
2. **The model misreads the agreements.** 75.0 % of first proposals (192 of 256) break the agent's own agreement, mostly
   by starting before the recovery time plus the required wait.
3. **Feedback rarely repairs a plan.** With the rule-based fallback, 179 first proposals break the agreement and 162
   still do after two retries. 63 % of agents end on the fallback plan.
4. **The guard prevents unsafe execution.** No guarded plan re-tripped in ANDES.
5. **The fallback sets the cost.** Replacing the serial fallback reduces the median time from 41.6 to 22.0 min, close to
   the rule follower (21.3 min).
6. **The agents do not outperform the rule follower here.** Safety comes from the guard and the agreement check.
7. **The guard margin needs a new fit.** On every accepted plan ANDES shows a larger deviation than the model, by up to
   0.042 Hz. This exceeds the 0.026 Hz error term but stays within the full 0.073 Hz margin.

## 6. Preliminary evaluation
A first evaluation used 48 scenarios without the pre-trip power-flow screen (247 agents). Seven had no acceptable
operating point and could not be validated in ANDES. Its results agree with those above: 74.9 % of first proposals broke
the agreement, and none of the 180 accepted plans that ran re-tripped. The screened results replace it.

## 7. Limitations
One 7-billion-parameter model, one seed, one test system, 48 scenarios and six illustrative agreements. The findings on
agent behaviour may not hold for stronger models.
