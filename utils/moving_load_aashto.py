"""
moving_load_aashto.py  --  Moving Vehicle Load  (mirrors VBI_Explicit.tcl exactly)
====================================================================================
Vehicle parameters taken VERBATIM from VBI_Explicit.tcl:

  AxleLoad_Front = 80 000 N   (front axle, 1 position)
  AxleLoad_Rear  = 191 200 N  (tandem rear, split into TWO positions)

  Three load positions per time step:
    x_1 = x_head           (front axle)
    x_2 = x_head - 6.25 m  (first rear axle)
    x_3 = x_head - 7.45 m  (second rear axle)

  Lateral distribution (lever rule) -- Lane-1 straddles G5 per Fig 9 (Deng & Cai
  2009), NOT centred on G4.  Measured wheel positions from Fig 9:
    left wheel  0.74 m right of G4 (in the G4-G5 bay)
    right wheel 0.415 m right of G5 (in the G5-G6 bay),  axle = 1.81 m
  Lever rule -> fraction of EACH axle carried by each girder line:
    G5 = 0.576 (main, loaded girder), G4 = 0.326, G6 = 0.098, G3 ~ 0  (sum = 1.0)
  (The previous version mistakenly centred the lane on G4: G4=0.577, G3=G5=0.211.)

  Speed:
    V1 = 20.8 m/s  until T_switch = 0.65 s
    V2 = 16.8 m/s  thereafter

  Stop condition: x_3 > L_span + 2.0 m  (TCL: `if {$x_3 > $L_span + 2.0} { break }`)

Each axle is converted to an Euler-Bernoulli/Hermite consistent nodal load
on the containing longitudinal girder element, so the load vector includes
vertical forces on Uy DOFs and equivalent nodal moments on Rz DOFs.

Output: P_free (n_free,)  [N for translations, N*mm for rotations].
"""

import numpy as np
import os

from .model_aashto import (
    node_dof, g2f, n_free, NumDOF, free_idx,
    L_span, NumEle_X, dx, NumNodes_X, GirderSpace
)

# ------------------------------------------------------------------ #
#  Vehicle parameters  (verbatim from VBI_Explicit.tcl)               #
# ------------------------------------------------------------------ #
AxleLoad_Front = 80000.0    # N
AxleLoad_Rear  = 191200.0   # N

Dist_1 = 0.0       # m  front axle offset from head
Dist_2 = 6.25      # m  first  rear axle offset
Dist_3 = 7.45      # m  second rear axle offset

V1       = 20.8    # m/s
V2       = 16.8    # m/s
T_switch = 0.65    # s
X_switch = V1 * T_switch   # m

# Lateral distribution (lever rule) -- Lane-1 straddles G5 (Fig 9, Deng & Cai).
# 0-indexed girders: G4=3, G5=4, G6=5.  Fraction of EACH axle per girder line:
G4, G5, G6 = 3, 4, 5
LANE_FRAC = {G5: 0.576, G4: 0.326, G6: 0.098}   # main on G5; G3~0; sum = 1.0

# Per-axle total loads (N): front axle at x_1; each rear axle (x_2, x_3)
AXLE_FRONT = AxleLoad_Front          # 80000 N
AXLE_REAR  = AxleLoad_Rear / 2.0     # 95600 N each (tandem split into two)

# ------------------------------------------------------------------ #
#  Vehicle head position                                              #
# ------------------------------------------------------------------ #
def _head_pos_m(t):
    """Front axle X-position (metres)."""
    if t <= T_switch:
        return V1 * t
    else:
        return X_switch + V2 * (t - T_switch)


def vehicle_head_pos(t):
    return _head_pos_m(t)


def vehicle_on_bridge(t):
    """
    Match TCL stop condition: continue as long as x_3 <= L_span/1000 + 2.0 m.
    L_span in mm -> convert to m for comparison.
    """
    x_head = _head_pos_m(t)
    x_3    = x_head - Dist_3
    return x_3 <= (L_span / 1000.0 + 2.0)


# ------------------------------------------------------------------ #
#  Longitudinal Hermite consistent load interpolation                  #
# ------------------------------------------------------------------ #
def _apply_axle(P_full, girder_g, x_m, load_N):
    """
    Apply one axle as a consistent point load on the containing beam element.

    x_m    : axle X-position in metres
    load_N : total downward load (N, positive magnitude)

    TCL condition: only apply if  0 < x < L_span  (strict, metres).

    For vertical bending DOFs [Uy_i, Rz_i, Uy_j, Rz_j], use cubic Hermite
    shape functions and virtual work. Q=-load_N because global Uy is upward.
    """
    L_m = L_span / 1000.0   # span in metres
    if x_m <= 0.0 or x_m >= L_m:
        return

    dx_m = dx / 1000.0               # element length in metres
    node_idx = int(x_m / dx_m)
    node_idx = min(node_idx, NumEle_X - 1)

    x_i_m = node_idx * dx_m
    r = (x_m - x_i_m) / dx_m   # local coordinate in [0,1]

    nL = node_idx
    nR = node_idx + 1

    L_e = dx       # mm
    Q   = -load_N  # N, downward in global Y

    N1 = 1.0 - 3.0 * r**2 + 2.0 * r**3
    N2 = L_e * (r - 2.0 * r**2 + r**3)
    N3 = 3.0 * r**2 - 2.0 * r**3
    N4 = L_e * (-r**2 + r**3)

    P_full[node_dof(girder_g, nL, 1)] += Q * N1   # Uy_i, N
    P_full[node_dof(girder_g, nL, 5)] += Q * N2   # Rz_i, N*mm
    P_full[node_dof(girder_g, nR, 1)] += Q * N3   # Uy_j, N
    P_full[node_dof(girder_g, nR, 5)] += Q * N4   # Rz_j, N*mm


# ------------------------------------------------------------------ #
#  Build free-DOF load vector                                         #
# ------------------------------------------------------------------ #
def build_load_vector(t):
    """
    Build P_free (n_free,) for time t, exactly replicating VBI_Explicit.tcl.

    Three axle positions per step (x_1 front, x_2/x_3 rear tandem); each axle
    split laterally to G5/G4/G6 by LANE_FRAC (Lane-1 over G5, Fig 9), then placed
    longitudinally as a Hermite-consistent nodal load at its x-position.
    """
    x_head = _head_pos_m(t)           # metres
    x_1 = x_head - Dist_1
    x_2 = x_head - Dist_2
    x_3 = x_head - Dist_3

    P_full = np.zeros(NumDOF, dtype=np.float64)

    for g, fr in LANE_FRAC.items():
        _apply_axle(P_full, g, x_1, AXLE_FRONT * fr)   # front axle
        _apply_axle(P_full, g, x_2, AXLE_REAR  * fr)   # rear axle 1
        _apply_axle(P_full, g, x_3, AXLE_REAR  * fr)   # rear axle 2

    return P_full[free_idx]


# ------------------------------------------------------------------ #
#  Self-test                                                           #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    print("=== moving_load_aashto  self-test (Lane-1 over G5, Fig 9) ===")
    print(f"LANE_FRAC = {LANE_FRAC}  (sum={sum(LANE_FRAC.values()):.3f})")
    print(f"Front axle = {AXLE_FRONT:.0f} N ; each rear axle = {AXLE_REAR:.0f} N")
    for g, fr in LANE_FRAC.items():
        print(f"  girder idx {g}: front {AXLE_FRONT*fr:8.1f} N | rear-each {AXLE_REAR*fr:8.1f} N")

    print("\nTotal per-step load check:")
    for t in [0.30, 0.60, 0.90]:
        P = build_load_vector(t)
        xh = vehicle_head_pos(t)
        x2 = xh - Dist_2
        x3 = xh - Dist_3
        uy_free = (free_idx % 6) == 1
        total_down = -P[uy_free].sum()
        L_m = L_span / 1000.0
        # count how many axles are on-bridge
        on = sum(1 for x in [xh-Dist_1, xh-Dist_2, xh-Dist_3]
                 if 0.0 < x < L_m)
        print(f"  t={t:.2f}s  x_head={xh:.2f}m  axles_on={on}  "
              f"total_down={total_down:.0f} N")

    print("\nExpected totals:")
    front_total = AXLE_FRONT * sum(LANE_FRAC.values())
    rear_total  = AXLE_REAR  * sum(LANE_FRAC.values())
    print(f"  All axles on:  {front_total + 2*rear_total:.0f} N  "
          f"(ref: {AxleLoad_Front+AxleLoad_Rear:.0f} N)")
    print(f"  Only rear tandem on: {2*rear_total:.0f} N  "
          f"(ref: {AxleLoad_Rear:.0f} N)")
    print(f"  Only front on: {front_total:.0f} N  "
          f"(ref: {AxleLoad_Front:.0f} N)")

    print("\nStop condition:")
    for t in np.arange(0, 3.0, 0.05):
        if not vehicle_on_bridge(t):
            print(f"  Vehicle clears bridge at t >= {t:.2f}s")
            break
