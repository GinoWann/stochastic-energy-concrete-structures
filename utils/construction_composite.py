"""
construction_composite.py  --  Construction stages for the composite (girder+deck) model
=====================================================================
Phase 1A : prestress + bare girder self-weight.  Girder only (GPU fibre).
           The deck slab, the shear-slip interface and the bearing springs are
           NOT present yet (deck not cast).  Solved on the girder DOF system
           by reusing the validated solver in construction_stage.py.

Phase 1B : the deck slab hardens.  The deck layer (elastic), the partial-
           composite interface (k_s) and the bearing springs are activated
           STRESS-FREE at the Phase-1A state U_1A (the deck is cast unstressed
           onto the already-deformed, prestressed girder -> interface slip = 0).
           The full second-stage dead load is applied and the 2-layer system is
           solved by Newton-Raphson (girder fibre tangent from GPU + the elastic
           second-stage matrices).

Nothing here modifies any existing file.
"""

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla

from . import model_composite as m2
from . import model_aashto as ga
from . import construction_stage as cs   # reused unchanged (Phase 1A girder solve)


@dataclass
class ConstructionCompositeResult:
    U_1A_g: np.ndarray      # girder free DOFs at Phase-1A equilibrium
    U_eq2:  np.ndarray      # full 2-layer free DOFs at Phase-1B equilibrium
    U2_ref: np.ndarray      # deck-casting reference (slip = 0 at U_1A)
    K_2nd:  object          # second-stage stiffness (deck_long+trans+interface+bearing)
    disp_0: float           # S4 deflection at equilibrium (mm)
    strain_0: float         # S4 bottom strain at equilibrium, from GPU (microstrain)


def run_construction_composite(gpu, k_s=m2.KS_DEFAULT, k_x=300.0e3,
                            fs=1.0, comp_t_beff=None,
                            tol=1.0e-5, abs_tol=5.0e2, max_iter=80, verbose=True):
    """Run Phase 1A (girder) + Phase 1B (composite partial-composite girder+deck).

    fs, comp_t_beff : transverse deck-strip amplifier / composite-T diaphragm
                      flange width, forwarded to model_composite.build_K_trans2."""

    def emit(msg):
        if verbose:
            print(msg)

    # ---------------- Phase 1A : girder only ---------------- #
    P_girder_g = ga.build_gravity_load(include_girder=True, include_deck=False,
                                       include_diaphragm=False)
    phase1a = cs.solve_construction_stage(
        gpu, np.zeros(m2.NG), P_girder_g,
        "Phase 1A: prestress + bare girder self-weight (2-layer)",
        verbose=verbose)
    U_1A_g = phase1a.U.copy()

    # ---------------- Build second-stage members ---------------- #
    K_dl = m2.build_K_deck_long()
    K_t2 = m2.build_K_trans2(fs=fs, comp_t_beff=comp_t_beff)
    K_if = m2.build_K_interface(k_s)
    K_br = m2.build_K_bearing2(k_x)
    K_2nd = (K_dl + K_t2 + K_if + K_br).tocsr()
    K_2nd_d = K_2nd.toarray()

    # deck-casting reference (interface slip = 0 at U_1A)
    U2_ref = m2.deck_ref_from_girder(U_1A_g)

    # full second-stage dead load (girder + deck + diaphragm), on 2-layer
    P_dead2 = m2.build_gravity2(include_girder=True, include_deck=True,
                                include_diaphragm=True)

    # ---------------- Phase 1B : 2-layer Newton ---------------- #
    emit("\n[Phase 1B: deck hardens -> partial composite activates (2-layer)]")
    U2 = U2_ref.copy()
    nr0 = None
    for it in range(1, max_iter + 1):
        hD = m2.compute_dis_cro2(U2)
        sF, sK = gpu.update(hD)
        ff   = m2.girder_fiber_force(sF, U2)        # GPU girder force (N2)
        f2nd = K_2nd_d @ (U2 - U2_ref)              # elastic 2nd-stage force
        R = P_dead2 - ff - f2nd
        nr = np.linalg.norm(R)
        if nr0 is None:
            nr0 = max(nr, 1.0)
        elif nr < abs_tol or nr / nr0 < tol:
            emit(f"  converged it={it} |R|={nr:.3e} rel={nr/nr0:.3e}")
            break
        Ktan = np.zeros((m2.N2, m2.N2), dtype=np.float64)
        Ktan[:m2.NG, :m2.NG] = m2.girder_fiber_tangent_block(sK, U2)
        Ktan += K_2nd_d
        dU2 = sla.solve(Ktan, R, assume_a="pos")
        U2 += 0.5 * dU2 if it == 1 else dU2
        emit(f"  it={it:02d} |R|={nr:.3e} rel={nr/nr0:.3e} |dU|={np.linalg.norm(dU2):.3e}")
    else:
        emit(f"  WARNING: Phase 1B not converged after {max_iter} iters |R|={nr:.3e}")

    # commit converged girder state
    hD = m2.compute_dis_cro2(U2)
    sF, _ = gpu.update(hD)
    gpu.commit()

    # ---------------- equilibrium reference at S4 ---------------- #
    disp_0   = float(m2.compute_S4m_disp2(U2))
    strain_0 = float(gpu.get_trial_gp_strain(m2.S4M_CRO, m2.S4M_GP_BOTTOM) * 1e6)

    f2nd = K_2nd_d @ (U2 - U2_ref)
    res_eq = np.linalg.norm(P_dead2 - m2.girder_fiber_force(sF, U2) - f2nd)
    emit(f"  committed |P_dead - ff - K_2nd*(U-Uref)| = {res_eq:.4e} N")
    emit(f"  S4 after 1A : disp={float(ga.compute_S4m_disp(ga.full_disp(U_1A_g))):+.4f} mm")
    emit(f"  S4 final     : disp_0={disp_0:+.4f} mm  strain_0={strain_0:+.3f} microstrain")

    return ConstructionCompositeResult(U_1A_g=U_1A_g, U_eq2=U2, U2_ref=U2_ref,
                                K_2nd=K_2nd, disp_0=disp_0, strain_0=strain_0)
