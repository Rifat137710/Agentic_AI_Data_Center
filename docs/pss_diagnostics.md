# Power System Stabilizer Diagnostics (IEEEST in ieee39_full, ANDES 1.10.1)

Implementation: `notebooks/01_feasibility_study/pss_diagnostics.py` (standalone ANDES).

## Case data
All 10 IEEEST units: MODE 3 (bus frequency input via BusFreq), A1..A6 = 0, T1 = T2 = T3 = 0,
T4 = 0.75, T5 = 1.0, T6 = 4.2, KS = -2.0, LSMAX/LSMIN = +/-0.1.
The two filter blocks F1 (2nd-order lag) and F2 (2nd-order lead-lag) therefore have zero time constants.

## Findings
1. Small-signal (`EIG`): with the case data the state matrix is near-singular (scipy rcond ~1e-20) and
   shows 6 real eigenvalues at about +1.0, also with the PSS output switched off (u = 0), because the
   zero-time-constant filter states remain in the model. Giving F1/F2 small proper constants
   (A1 = A3 = A5 = 0.02, A2 = A4 = A6 = 1e-4: about 100 rad/s, critically damped, i.e. transparent
   in the 0-5 Hz band) removes them: max real part 0.0, no positive eigenvalues (190 states instead of 160).
2. Time domain, +300 MW constant-power step at t = 1 s, 10 s, with the feasibility-study settings (ra = 0, constant-PQ load):
   all variants reach t = 10 s. max |F1_x| = 21.9 with the case data vs 1.55 with proper filters;
   frequency minimum is the same (59.885 Hz) in both. Halving KS does not change max |F1_x|,
   so the large filter state is a data/numerics artefact of the zero constants, not PSS gain.
3. The standalone 300 MW step does not reproduce the divergence seen in the feasibility study (AMS co-simulation, up to 900 MW
   steps, 1-s TDS chunks). The zero-constant filters are the likely trigger there too, but this is
   not yet shown.

## Outcome
The co-simulation harness provides `pss="proper_filters"` (A1..A6 set as above). In the risk assessment, a 130 s test with
the case data failed at t = 103 s, while `proper_filters` and `off` passed. The PSS is therefore kept in service with
proper filter constants on the IEEE 39-bus system.
