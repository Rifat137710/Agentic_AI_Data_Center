"""Return-transient load model of one data-center facility (for the risk assessment; the feasibility study uses constant power).

Grid-side active and reactive power, as fractions of the facility's rated IT+cooling load:

    p(t) = (1 + beta) * l(t) + p_rech(t) + p_mot(t)
    q(t) = tan(acos(pf)) * (1 + beta) * l(t) + q_mot(t)

* l(t)       planned connection fraction (0 while on backup, ramp/step on return,
             optionally split into UPS blocks reconnecting at staggered times).
* beta       UPS conversion losses (online/double-conversion UPS), ~0.03-0.06.
* p_rech(t)  battery RECHARGE demand after return (Jimenez-Ruiz & Milano, arXiv
             2505.16575, "CHARGING" mode: p_grid = (1+beta) p_DC + p_UPS until the
             stored energy is back to e_max). The battery only bridges the gap until
             the backup generator picks up (``t_bridge_s``), so the energy to restore
             is p_rated * min(t_out, t_bridge). Recharge runs at ``k_rech`` of rated
             power until that energy is restored, then stops.
* p_mot, q_mot  optional cooling-motor re-acceleration transient (motors ~30 % of
             load per Jimenez-Ruiz & Milano). Only matters when motors coasted down
             (no seamless transfer). Modelled as a decaying pulse on the RMS time scale.

The NUMBERS in ``DCLoadParams`` are assumptions to be calibrated against open EMT
data-center models (e.g. the Dartmouth generic EMT model, arXiv 2611.10179). They
are deliberately kept in one dataclass so sensitivity runs can sweep them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DCLoadParams:
    pf: float = 0.98
    beta: float = 0.04             # UPS losses (fraction of IT load)
    k_rech: float = 0.10           # recharge power, fraction of rated power
    t_bridge_s: float = 30.0       # battery carries load until backup gens start
    n_blocks: int = 1              # UPS blocks inside the facility
    block_gap_s: float = 0.0       # stagger between blocks (Jimenez-Ruiz fix: ~1 s steps)
    motor_frac: float = 0.30       # cooling share of load
    motor_reaccel: bool = False    # True if motors coast down and re-accelerate on return
    k_acc_p: float = 0.5           # extra P during re-acceleration, per unit of motor load
    k_acc_q: float = 2.0           # extra Q during re-acceleration, per unit of motor load
    tau_acc_s: float = 2.0         # decay time of the re-acceleration pulse


def _ramp(t: np.ndarray, t0: float, dur: float) -> np.ndarray:
    if dur <= 0:
        return (t >= t0).astype(float)
    return np.clip((t - t0) / dur, 0.0, 1.0)


def connection(t: np.ndarray, t_trip: float, t_conn: float, ramp_s: float, prm: DCLoadParams) -> np.ndarray:
    """l(t): 1 before the trip, 0 on backup, then blocks return (each with its own ramp)."""
    t = np.asarray(t, dtype=float)
    n = max(1, int(prm.n_blocks))
    back = np.zeros_like(t)
    for b in range(n):
        back += _ramp(t, t_conn + b * prm.block_gap_s, ramp_s) / n
    return np.where(t < t_trip, 1.0, back)


def facility_profile(t: np.ndarray, t_trip: float, t_conn: float, ramp_s: float = 0.0,
                     prm: DCLoadParams | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Grid-side (p, q) fractions of rated load for one trip-and-return of one facility."""
    prm = prm or DCLoadParams()
    t = np.asarray(t, dtype=float)
    l = connection(t, t_trip, t_conn, ramp_s, prm)
    p = (1.0 + prm.beta) * l
    q = np.tan(np.arccos(prm.pf)) * (1.0 + prm.beta) * l

    # battery recharge: energy (in rated-power seconds) used while bridging
    t_out = max(0.0, t_conn - t_trip)
    e_used = min(t_out, prm.t_bridge_s)
    if prm.k_rech > 0 and e_used > 0:
        # recharge starts per block as it reconnects; each block restores its share
        n = max(1, int(prm.n_blocks))
        dur = e_used / prm.k_rech
        for b in range(n):
            t0 = t_conn + b * prm.block_gap_s
            on = (t >= t0) & (t < t0 + dur)
            p = p + on * prm.k_rech / n

    if prm.motor_reaccel and prm.motor_frac > 0:
        n = max(1, int(prm.n_blocks))
        for b in range(n):
            t0 = t_conn + b * prm.block_gap_s
            env = np.where(t >= t0, np.exp(-(t - t0) / prm.tau_acc_s), 0.0) / n
            p = p + prm.motor_frac * prm.k_acc_p * env
            q = q + prm.motor_frac * prm.k_acc_q * env
    return p, q


def recharge_energy_mwh(mw: float, t_out_s: float, prm: DCLoadParams | None = None) -> float:
    """Extra energy drawn after return for battery recharge (MWh), ignoring charger losses."""
    prm = prm or DCLoadParams()
    return mw * min(t_out_s, prm.t_bridge_s) / 3600.0


def peak_overshoot(prm: DCLoadParams | None = None) -> float:
    """Peak grid demand right after full return, as a fraction of pre-trip demand (1 + beta)."""
    prm = prm or DCLoadParams()
    extra = prm.k_rech + (prm.motor_frac * prm.k_acc_p if prm.motor_reaccel else 0.0)
    return (1.0 + prm.beta + extra) / (1.0 + prm.beta)
