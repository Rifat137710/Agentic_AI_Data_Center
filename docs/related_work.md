# Related Work

## Industry context
- **NERC, Incident Review: Considering Simultaneous Voltage-Sensitive Load Reductions (January 2025).** A fault sequence
  on 10 July 2024 caused about 1,500 MW of data-center load to leave the grid. About 1,260 MW stayed off for hours.
- **NERC Large Loads Working Group, Assessment of Gaps in Existing Practices, Requirements, and Reliability Standards for
  Emerging Large Loads (March 2026).** Identifies a lack of coordination on how and when large loads should return to
  their earlier demand after a disturbance.
- **NERC Reliability Guideline, Risk Mitigation for Emerging Large Loads (May 2026).** Recommends reconnection protocols
  and post-disturbance ramp limits, without numerical values.
- **IEEE P4200 (in development).** Its scope includes post-fault power recovery timing, ramp-rate management and
  interaction with backup power systems.

## Research literature
| Work | System | Main contribution | Not covered |
|---|---|---|---|
| Alkhudaydi and Cui, arXiv 2604.24009 | Three-bus system, one DC | Safe reconnection windows from transient-stability analysis | Several machines and DCs, governors, AGC, ramps |
| Chao, Ma and Zhang, arXiv 2606.22590 | 33-bus feeder, one DC | Reconnection timing and ramping with resilience metrics | Transmission level, AGC, re-dispatch, several DCs |
| Gong et al., PREE 2026, doi 10.1109/PREE71259.2026.11818456 | 6- and 24-bus systems | Selection of restoration strategies after unit commitment | Frequency dynamics, re-dispatch, return after minutes |
| Abudyak et al., arXiv 2611.30978 | IEEE 39 restoration island | Load pickup with DCs during black start | Return to an intact grid |
| Jiménez-Ruiz and Milano, arXiv 2505.16575 | Irish system, one DC | Dynamic DC model with UPS disconnection and reconnection | Several DCs, AGC, secure region |
| Gupta and Kekatos, arXiv 2609.18888 | WECC 179-bus, one DC | Closed-form ramp specifications from a centre-of-inertia model | Delay, several sites, AGC, re-dispatch |
| Zheng et al., arXiv 2611.08614 | 100 MW facility | Facility-level ride-through and ramped recovery | System-level coordination |

This project studies the system-level return of several large DCs with mixed backup types after a fault, with governor
response, AGC and operator re-dispatch.

## Software
- ANDES, power system dynamic simulation: https://github.com/CURENT/andes
- LTB AMS, power system scheduling: https://github.com/CURENT/ams (J. Wang et al., IEEE Transactions on Sustainable
  Energy, 16(3), 2025, doi 10.1109/TSTE.2025.3528027)
