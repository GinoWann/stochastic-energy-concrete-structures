"""
construction_stage.py
=====================
Shared construction-stage solver for the 3D AASHTO GPU bridge model.

The dynamic solvers should not duplicate Phase 1A/1B logic:
  Phase 1A: prestress + bare I-girder self-weight
  Phase 1B: deck + diaphragm dead load with completed-bridge stiffness active

For Phase 1B, K_extra is activated stress-free at U_extra0. The equilibrium is:
  P_total - f_girder(U) - K_extra * (U - U_extra0) = 0
"""

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla

from .model_aashto import (
    S4_free_dof_Uy,
    assemble_fiber_forces,
    assemble_stiffness_from_tangent,
    compute_S4_strain,
    compute_dis_cro,
    full_disp,
    n_free,
)


@dataclass
class StageResult:
    U: np.ndarray
    hD: np.ndarray
    ff: np.ndarray
    f_extra: np.ndarray
    log_lines: list


@dataclass
class ConstructionResult:
    phase1a: StageResult
    phase1b: StageResult

    @property
    def U_1A(self):
        return self.phase1a.U

    @property
    def hD_1A(self):
        return self.phase1a.hD

    @property
    def ff_1A(self):
        return self.phase1a.ff

    @property
    def U_eq(self):
        return self.phase1b.U

    @property
    def hD_eq(self):
        return self.phase1b.hD

    @property
    def ff_eq(self):
        return self.phase1b.ff

    @property
    def f_super_eq(self):
        return self.phase1b.f_extra

    @property
    def disp_1A(self):
        return float(self.phase1a.U[S4_free_dof_Uy])

    @property
    def strain_1A(self):
        return float(compute_S4_strain(self.phase1a.hD))

    @property
    def disp_0(self):
        return float(self.phase1b.U[S4_free_dof_Uy])

    @property
    def strain_0(self):
        return float(compute_S4_strain(self.phase1b.hD))


def _as_dense(K):
    if K is None:
        return None
    return K if isinstance(K, np.ndarray) else K.toarray()


def solve_construction_stage(gpu, U_start, P_total, label, tol=1.0e-5,
                             abs_tol=5.0e2, max_iter=80,
                             K_extra=None, U_extra0=None, K_bearing=None,
                             verbose=True):
    """Solve one construction equilibrium and commit the GPU material state.

    K_extra   : stiffness activated stress-free at U_extra0 (e.g. K_super at U_1A).
    K_bearing : support-spring stiffness, also activated stress-free at U_extra0
                (bearings engage with the second-stage dead load, not in Phase 1A).
    """
    log_lines = []

    def emit(message):
        log_lines.append(message)
        if verbose:
            print(message)

    emit(f"\n[{label}]")
    U = U_start.copy()
    K_extra_dense = _as_dense(K_extra)
    K_bearing_dense = _as_dense(K_bearing)
    if (K_extra_dense is not None or K_bearing_dense is not None) and U_extra0 is None:
        U_extra0 = U_start.copy()

    nr0 = None
    for it in range(1, max_iter + 1):
        Uf = full_disp(U)
        hD = compute_dis_cro(Uf)
        sF, sK = gpu.update(hD)
        ff = assemble_fiber_forces(sF, Uf)
        f_extra = (
            np.zeros_like(P_total)
            if K_extra_dense is None
            else K_extra_dense @ (U - U_extra0)
        )
        f_bearing = (
            np.zeros_like(P_total)
            if K_bearing_dense is None
            else K_bearing_dense @ (U - U_extra0)   # stress-free at U_extra0 (=U_1A)
        )
        R = P_total - ff - f_extra - f_bearing
        nr = np.linalg.norm(R)

        if nr0 is None:
            nr0 = max(nr, 1.0)
        elif nr < abs_tol or nr / nr0 < tol:
            emit(f"  converged it={it} |R|={nr:.3e} rel={nr/nr0:.3e}")
            break

        Kt = assemble_stiffness_from_tangent(sK, Uf, add_trans=False)
        if K_extra_dense is not None:
            Kt = Kt + K_extra_dense
        if K_bearing_dense is not None:
            Kt = Kt + K_bearing_dense
        dU = sla.solve(Kt, R, assume_a="pos")
        U += 0.5 * dU if it == 1 else dU
        emit(f"  it={it:02d} |R|={nr:.3e} rel={nr/nr0:.3e} |dU|={np.linalg.norm(dU):.3e}")
    else:
        emit(f"  WARNING: not converged after {max_iter} iterations, |R|={nr:.3e}")

    Uf = full_disp(U)
    hD = compute_dis_cro(Uf)
    sF, _ = gpu.update(hD)
    ff = assemble_fiber_forces(sF, Uf)
    f_extra = (
        np.zeros_like(P_total)
        if K_extra_dense is None
        else K_extra_dense @ (U - U_extra0)
    )
    f_bearing = (
        np.zeros_like(P_total)
        if K_bearing_dense is None
        else K_bearing_dense @ (U - U_extra0)
    )
    f_extra = f_extra + f_bearing
    gpu.commit()
    emit(
        f"  committed |P-ff-extra|={np.linalg.norm(P_total - ff - f_extra):.3e} N  "
        f"S4={U[S4_free_dof_Uy]:+.4f} mm  "
        f"strain={compute_S4_strain(hD):+.3f} microstrain"
    )
    return StageResult(U=U, hD=hD, ff=ff, f_extra=f_extra, log_lines=log_lines)


def run_construction_stages(gpu, P_girder, P_dead, K_super,
                            deck_params=None, K_bearing=None, verbose=True):
    """
    Run the shared Phase 1A/1B construction sequence.

    deck_params : dict or None
        If provided, passed to gpu.activate_deck() between Phase 1A and 1B.
        Keys: y_deck, z_deck, W0d, W1d, W2d, W3d, W4d, W5d, E_deck.
        Deck is activated stress-free at the Phase-1A equilibrium state.
    K_bearing : support-spring stiffness; engages in Phase 1B only, stress-free
                at the Phase-1A state U_1A (bearings act with 2nd-stage dead load).
    """
    U0 = np.zeros(n_free, dtype=np.float64)
    phase1a = solve_construction_stage(
        gpu,
        U0,
        P_girder,
        "Phase 1A: prestress + bare I-girder self-weight",
        verbose=verbose,   # bearings inactive in Phase 1A (engage with 2nd-stage load)
    )

    # Activate deck slab (stress-free at Phase-1A deformation) before Phase 1B
    if deck_params is not None:
        gpu.activate_deck(phase1a.hD, **deck_params)

    phase1b = solve_construction_stage(
        gpu,
        phase1a.U,
        P_dead,
        "Phase 1B: add deck + diaphragm dead load",
        K_extra=K_super,
        U_extra0=phase1a.U,
        K_bearing=K_bearing,
        verbose=verbose,
    )
    result = ConstructionResult(phase1a=phase1a, phase1b=phase1b)

    if verbose:
        print("\n[Construction summary]")
        print(f"  S4 after Phase 1A : {result.disp_1A:+.4f} mm  "
              f"strain={result.strain_1A:+.3f} microstrain")
        print(f"  S4 final dead load: {result.disp_0:+.4f} mm  "
              f"strain={result.strain_0:+.3f} microstrain")
        print(f"  superstructure sag: {(result.disp_0 - result.disp_1A):+.4f} mm")
        print(f"  final dead-load residual |P_dead-ff-Ksuper*dU|="
              f"{np.linalg.norm(P_dead - result.ff_eq - result.f_super_eq):.3e} N")

    return result
