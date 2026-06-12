"""
model_composite.py  --  Two-layer (girder + deck) partial-composite model
======================================================================
NEW pipeline (does NOT modify any existing file).  The deck slab and the
prestressed girder are modelled as SEPARATE layers connected by a shear-slip
interface (Newmark partial interaction), instead of being merged into one
fully-composite fibre section.

Layers
------
  * Girder layer  : 7 girders x 43 nodes, 6 DOF/node, at the girder centroid.
                    Nonlinear GPU damage fibre section + prestress steel.
                    Reuses the VALIDATED machinery in model_aashto (unmodified):
                    GL4 cross-sections, fibre force/tangent assembly, the S4
                    monitor, the bearing springs, the elastic K_girder, mass,
                    gravity loads.  Girder global DOFs keep model_aashto's
                    numbering (0 .. NumDOF-1), girder free DOFs = ga.free_idx.
  * Deck  layer   : one extra AXIAL DOF (Ux_d) per girder node.  The deck's
                    transverse DOFs (Uy,Uz,Rx,Ry,Rz) are SHARED with the girder
                    node (partial interaction: same deflection/curvature, only
                    axial slip).  The deck contributes its own bending/torsion
                    (on the shared girder DOFs) and its axial stiffness (on Ux_d).
  * Interface     : longitudinal shear-slip springs k_s coupling Ux_g, Ux_d, Rz.
                    k_s -> inf : full composite ; finite : partial ; 0 : none.

2-layer free DOF vector U2 (size N2 = NG + N_DECK):
    U2[:NG]        = girder free DOFs   (ordering = model_aashto.free_idx)
    U2[NG:NG+ND]   = deck axial DOFs    (deck_idx(g,i) = g*NumNodes_X + i)

All deck/interface/bearing/transverse elements are "second-stage" members:
they engage stress-free at the Phase-1A girder state (deck cast on the already
deformed, prestressed girder).  See construction_composite.py.
"""

import numpy as np
import scipy.sparse as sp

from . import model_aashto as ga
from . import section_aashto as sec

# ------------------------------------------------------------------ #
#  DOF system                                                         #
# ------------------------------------------------------------------ #
NG      = int(ga.n_free)                       # girder free DOFs (1757)
NG_NODE = ga.NumGirders * ga.NumNodes_X        # 7*43 = 301 girder nodes
N_DECK  = NG_NODE                              # one axial DOF per girder node
N2      = NG + N_DECK                          # total 2-layer free DOFs

def deck_idx(g, i):
    """Local deck-axial index (0 .. N_DECK-1) above girder g, node i."""
    return g * ga.NumNodes_X + i

def deck_free(g, i):
    """2-layer free index of the deck axial DOF above girder g, node i."""
    return NG + deck_idx(g, i)

def gfree(gdof):
    """2-layer free index of a girder GLOBAL dof (or -1 if fixed)."""
    return int(ga.g2f[gdof])

print(f"[2L] NG(girder free)={NG}  N_DECK={N_DECK}  N2={N2}")

# ------------------------------------------------------------------ #
#  Section properties of the deck slab (elastic)                      #
# ------------------------------------------------------------------ #
E_DECK   = float(sec.E_deck)                   # 29440 MPa
H_DECK   = 200.0                               # slab thickness (mm)
G_DECK   = E_DECK / 2.4                         # shear modulus (nu=0.2)
LEVER    = float(sec._y_d_abs - sec.yb_true)    # deck centroid above girder centroid = 612.34 mm

# Longitudinal deck strip over ONE girder: tributary width = girder spacing
_B_LONG  = ga.GirderSpace                       # 2130 mm
A_DECK_L = _B_LONG * H_DECK                      # 426000 mm^2
IY_DECK_L = _B_LONG * H_DECK**3 / 12.0           # vertical bending (EIz slot)  1.42e9
IZ_DECK_L = H_DECK * _B_LONG**3 / 12.0           # lateral  bending (EIy slot)
C_DECK_L  = 2.0 * IY_DECK_L                       # Hambly grillage torsion  C = 2 I

# Transverse deck strip between adjacent girders: tributary width = dx
_B_TRANS  = ga.dx                                # 399.143 mm
A_DECK_T  = _B_TRANS * H_DECK
IY_DECK_T = _B_TRANS * H_DECK**3 / 12.0           # vertical bending (distribution) 2.66e8
IZ_DECK_T = H_DECK * _B_TRANS**3 / 12.0
C_DECK_T  = 2.0 * IY_DECK_T                        # Hambly torsion C = 2 I

# Diaphragm (300 x 600), same concrete modulus
_B_DIA = 300.0; _H_DIA = 600.0
A_DIA  = _B_DIA * _H_DIA
IY_DIA = _B_DIA * _H_DIA**3 / 12.0
IZ_DIA = _H_DIA * _B_DIA**3 / 12.0
J_DIA  = _H_DIA * _B_DIA**3 * 0.333

# Interface shear-slip connector stiffness PER NODE (calibration parameter).
KS_DEFAULT = 1.0e5   # N/mm  (start; tune later)


def set_deck_properties(E_deck, h_deck):
    """Override the deck concrete modulus and slab thickness, recomputing ALL
    derived deck section constants + the interface lever.  Call this BEFORE
    building any deck/interface matrix or running construction.

    Note: 29440 MPa / 200 mm are the field-updated (fitted) values; the real
    modulus and thickness are uncertain, so these may be set within the
    plausible range to match the measured strain."""
    global E_DECK, G_DECK, H_DECK
    global A_DECK_L, IY_DECK_L, IZ_DECK_L, C_DECK_L
    global A_DECK_T, IY_DECK_T, IZ_DECK_T, C_DECK_T, LEVER
    E_DECK = float(E_deck); G_DECK = E_DECK / 2.4; H_DECK = float(h_deck)
    A_DECK_L  = _B_LONG * H_DECK
    IY_DECK_L = _B_LONG * H_DECK**3 / 12.0
    IZ_DECK_L = H_DECK * _B_LONG**3 / 12.0
    C_DECK_L  = 2.0 * IY_DECK_L
    A_DECK_T  = _B_TRANS * H_DECK
    IY_DECK_T = _B_TRANS * H_DECK**3 / 12.0
    IZ_DECK_T = H_DECK * _B_TRANS**3 / 12.0
    C_DECK_T  = 2.0 * IY_DECK_T
    LEVER     = (914.4 + H_DECK / 2.0) - sec.yb_true          # deck centroid above girder centroid
    print(f"[2L] deck props set: E_deck={E_DECK:.0f} MPa  h={H_DECK:.0f} mm  "
          f"lever={LEVER:.1f} mm  EA_long={E_DECK*A_DECK_L:.3e}")

# ------------------------------------------------------------------ #
#  Small helper: scatter a local element matrix into a 2-layer COO    #
# ------------------------------------------------------------------ #
def _scatter(rows, cols, vals, dof, kl):
    """Add the 12x12 (or nxn) local matrix kl into COO lists, using the
    2-layer free-DOF map `dof` (entries <0 are fixed -> skipped)."""
    n = len(dof)
    for a in range(n):
        ia = dof[a]
        if ia < 0:
            continue
        ka = kl[a]
        for b in range(n):
            ib = dof[b]
            if ib < 0:
                continue
            v = ka[b]
            if v != 0.0:
                rows.append(ia); cols.append(ib); vals.append(v)


# ------------------------------------------------------------------ #
#  1. Deck longitudinal beams (axial on Ux_d, bending/torsion shared) #
# ------------------------------------------------------------------ #
def build_K_deck_long():
    """Elastic deck strip running longitudinally over each girder.
    Local x = global X (R = I, same as the girders).  Axial DOF -> deck Ux_d;
    Uy/Uz/Rx/Ry/Rz -> shared girder DOFs."""
    kl = ga.elastic_beam_stiff_local(E_DECK * A_DECK_L,
                                     E_DECK * IY_DECK_L,   # EIz -> vertical (Uy,Rz)
                                     E_DECK * IZ_DECK_L,   # EIy -> lateral  (Uz,Ry)
                                     G_DECK * C_DECK_L, ga.dx)
    rows, cols, vals = [], [], []
    for g in range(ga.NumGirders):
        for e in range(ga.NumEle_X):
            i, j = e, e + 1
            # local DOF order [Ux,Uy,Uz,Rx,Ry,Rz] at node i then node j
            dof = [
                deck_free(g, i),                       # Ux_i -> deck axial
                gfree(ga.node_dof(g, i, 1)),           # Uy_i (shared girder)
                gfree(ga.node_dof(g, i, 2)),           # Uz_i
                gfree(ga.node_dof(g, i, 3)),           # Rx_i
                gfree(ga.node_dof(g, i, 4)),           # Ry_i
                gfree(ga.node_dof(g, i, 5)),           # Rz_i
                deck_free(g, j),                       # Ux_j -> deck axial
                gfree(ga.node_dof(g, j, 1)),
                gfree(ga.node_dof(g, j, 2)),
                gfree(ga.node_dof(g, j, 3)),
                gfree(ga.node_dof(g, j, 4)),
                gfree(ga.node_dof(g, j, 5)),
            ]
            _scatter(rows, cols, vals, dof, kl)
    K = sp.csr_matrix((vals, (rows, cols)), shape=(N2, N2))
    print(f"[2L] K_deck_long  nnz={K.nnz}  (EA={E_DECK*A_DECK_L:.3e}, "
          f"EIz_vert={E_DECK*IY_DECK_L:.3e})")
    return K


# ------------------------------------------------------------------ #
#  2. Transverse members: deck strips + diaphragms (girder DOFs only) #
# ------------------------------------------------------------------ #
def diaphragm_compT_Iy(beff):
    """Vertical bending inertia of a composite-T diaphragm: web 300x600 + deck
    flange (beff x H_DECK) sitting on top of the web (parallel-axis).  Captures
    the deck-girder height-offset stiffening at the diaphragm lines."""
    Aw, yw, Iw = 300.0 * 600.0, 300.0, 300.0 * 600.0**3 / 12.0
    Af, yf, If = beff * H_DECK, 600.0 + H_DECK / 2.0, beff * H_DECK**3 / 12.0
    yc = (Aw * yw + Af * yf) / (Aw + Af)
    return Iw + Aw * (yw - yc)**2 + If + Af * (yf - yc)**2


def build_K_trans2(fs=1.0, comp_t_beff=None):
    """Deck transverse strips + diaphragms, connecting adjacent girders, all on
    SHARED girder DOFs.

    fs          : transverse vertical-bending amplifier on the DECK STRIPS only
                  (1 = bare Hambly; >1 emulates the 1D-grillage -> 2D-plate
                  distribution).  Torsion follows Hambly C = 2*(fs*I).
    comp_t_beff : if given, the diaphragm is a composite-T (web + deck flange of
                  width beff); otherwise bare 300x600 web.
    """
    # transverse strip (deck): EIy slot -> vertical (per model_aashto convention)
    IYs = fs * IY_DECK_T                      # amplified vertical bending
    Cs  = 2.0 * IYs                           # Hambly torsion C = 2 I (scaled)
    kl_strip = ga.elastic_beam_stiff_local(E_DECK * A_DECK_T,
                                           E_DECK * IZ_DECK_T,   # EIz -> longitudinal/in-plane
                                           E_DECK * IYs,         # EIy -> VERTICAL (distribution)
                                           G_DECK * Cs, ga.GirderSpace)
    IY_dia = diaphragm_compT_Iy(comp_t_beff) if comp_t_beff else IY_DIA
    kl_dia = ga.elastic_beam_stiff_local(E_DECK * A_DIA,
                                         E_DECK * IZ_DIA,
                                         E_DECK * IY_dia,
                                         G_DECK * J_DIA, ga.GirderSpace)
    # transform local(x=Z transverse, y=X, z=Y vertical) -> global
    R = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    Tg = np.zeros((12, 12))
    for k in range(4):
        Tg[3*k:3*k+3, 3*k:3*k+3] = R
    kg_strip = Tg.T @ kl_strip @ Tg
    kg_dia   = Tg.T @ kl_dia   @ Tg

    diaph = set(ga.DIAPH_IDX)
    rows, cols, vals = [], [], []
    for col in range(ga.NumNodes_X):
        for g in range(ga.NumGirders - 1):
            ni, nj = ga.node_idx(g, col), ga.node_idx(g + 1, col)
            dof = [gfree(ni*6 + d) for d in range(6)] + [gfree(nj*6 + d) for d in range(6)]
            _scatter(rows, cols, vals, dof, kg_strip)
            if col in diaph:
                _scatter(rows, cols, vals, dof, kg_dia)
    K = sp.csr_matrix((vals, (rows, cols)), shape=(N2, N2))
    _ct = f"comp-T(beff={comp_t_beff:.0f})" if comp_t_beff else "bare-web"
    print(f"[2L] K_trans2 (deck-strips fs={fs:.1f}, diaphragm {_ct})  nnz={K.nnz}")
    return K


# ------------------------------------------------------------------ #
#  3. Partial-composite interface shear springs                        #
# ------------------------------------------------------------------ #
def build_K_interface(k_s=KS_DEFAULT):
    """Longitudinal shear-slip springs at every girder node.
    slip s = Ux_g - Ux_d - LEVER*Rz ;  energy 1/2 k_s s^2 ;  stiffness k_s b b^T
    on [Ux_g, Ux_d, Rz] with b = [1, -1, -LEVER]."""
    b = np.array([1.0, -1.0, -LEVER])
    kl = k_s * np.outer(b, b)
    rows, cols, vals = [], [], []
    for g in range(ga.NumGirders):
        for i in range(ga.NumNodes_X):
            dof = [gfree(ga.node_dof(g, i, 0)),   # Ux_g (fixed at left support -> skipped)
                   deck_free(g, i),               # Ux_d
                   gfree(ga.node_dof(g, i, 5))]   # Rz (shared)
            _scatter(rows, cols, vals, dof, kl)
    K = sp.csr_matrix((vals, (rows, cols)), shape=(N2, N2))
    print(f"[2L] K_interface  k_s={k_s:.3e} N/mm/node  lever={LEVER:.1f} mm  nnz={K.nnz}")
    return K


# ------------------------------------------------------------------ #
#  4. Bearing springs (reuse model_aashto, embed in girder block)      #
# ------------------------------------------------------------------ #
def embed_girder_block(K_g_free):
    """Embed a girder free x free (sparse or dense) matrix into the N2 system
    top-left block."""
    Kg = sp.csr_matrix(K_g_free)
    Kg = Kg.tocoo()
    K = sp.csr_matrix((Kg.data, (Kg.row, Kg.col)), shape=(N2, N2))
    return K

def build_K_bearing2(k_x=300.0e3):
    """Fixed (left) + expansion (right) longitudinal bearing springs on the
    girder layer (Phase-1B), reusing model_aashto.build_K_bearing."""
    return embed_girder_block(ga.build_K_bearing(k_x))


# ------------------------------------------------------------------ #
#  5. Elastic reference stiffness K_ref2 (for Rayleigh damping)         #
# ------------------------------------------------------------------ #
def build_K_ref2(K_deck_long, K_trans2, K_interface):
    """Composite elastic reference = girder elastic + deck long + transverse
    + interface (bearing excluded, matching the dynamic damping convention)."""
    Kg = embed_girder_block(ga.build_K_girder())
    return (Kg + K_deck_long + K_trans2 + K_interface).tocsr()


# ------------------------------------------------------------------ #
#  6. Mass matrix (diagonal, N2)                                       #
# ------------------------------------------------------------------ #
def build_M2():
    """Girder + diaphragm mass on girder DOFs (reuse ga.build_M_free with deck
    OFF), plus deck mass: vertical/lateral on the shared girder Uy/Uz, axial on
    the deck Ux_d."""
    M2 = np.zeros(N2, dtype=np.float64)
    M_g = ga.build_M_free(include_girder=True, include_deck=False,
                          include_diaphragm=True, verbose=False)
    M2[:NG] = M_g
    # deck distributed mass per node
    m_per_mm = ga.RHO_CONCRETE * A_DECK_L
    for g in range(ga.NumGirders):
        for i in range(ga.NumNodes_X):
            trib = ga.dx / 2.0 if (i == 0 or i == ga.NumEle_X) else ga.dx
            m = m_per_mm * trib
            iy = gfree(ga.node_dof(g, i, 1))   # vertical (shared girder Uy)
            iz = gfree(ga.node_dof(g, i, 2))   # lateral
            if iy >= 0: M2[iy] += m
            if iz >= 0: M2[iz] += m
            M2[deck_free(g, i)] += m           # axial (deck)
    print(f"[2L] M2 sum={M2.sum():.3e} N*s^2/mm  (girder+diaphragm+deck)")
    return M2


# ------------------------------------------------------------------ #
#  7. Gravity loads (N2)                                               #
# ------------------------------------------------------------------ #
def build_gravity2(include_girder, include_deck, include_diaphragm):
    """Gravity load on the 2-layer free vector.  Girder/deck/diaphragm weights
    map onto girder DOFs (deck weight loads the shared girder Uy); no deck-axial
    gravity."""
    P = np.zeros(N2, dtype=np.float64)
    P[:NG] = ga.build_gravity_load(include_girder=include_girder,
                                   include_deck=include_deck,
                                   include_diaphragm=include_diaphragm)
    return P


# ------------------------------------------------------------------ #
#  8. Girder fibre force / tangent wrappers (embed model_aashto)       #
# ------------------------------------------------------------------ #
def girder_full_disp(U2):
    """Expand the girder part of U2 to a girder NumDOF vector."""
    return ga.full_disp(U2[:NG])

def compute_dis_cro2(U2):
    """Girder section deformations {eps0,kz,ky} for the GPU (girder only)."""
    return ga.compute_dis_cro(girder_full_disp(U2))

def girder_fiber_force(sF, U2):
    """GPU girder fibre internal force, embedded in the N2 vector (deck part 0)."""
    f = np.zeros(N2, dtype=np.float64)
    f[:NG] = ga.assemble_fiber_forces(sF, girder_full_disp(U2))
    return f

def girder_fiber_tangent_block(sK, U2):
    """GPU girder fibre tangent (n_g x n_g dense)."""
    return ga.assemble_stiffness_from_tangent(sK, girder_full_disp(U2),
                                              add_trans=False)


# ------------------------------------------------------------------ #
#  9. Stress-free reference for the second-stage members               #
# ------------------------------------------------------------------ #
def deck_ref_from_girder(U1A_girder_free):
    """Deck-casting reference state U2_ref (N2): girder part = U_1A, deck axial
    set so the interface slip is ZERO at U_1A
        Ux_d_ref = Ux_g(U_1A) - LEVER * Rz(U_1A)
    (deck cast unstressed onto the deformed, prestressed girder)."""
    U2_ref = np.zeros(N2, dtype=np.float64)
    U2_ref[:NG] = U1A_girder_free
    Uf = ga.full_disp(U1A_girder_free)
    for g in range(ga.NumGirders):
        for i in range(ga.NumNodes_X):
            ux = Uf[ga.node_dof(g, i, 0)]
            rz = Uf[ga.node_dof(g, i, 5)]
            U2_ref[deck_free(g, i)] = ux - LEVER * rz
    return U2_ref


# ------------------------------------------------------------------ #
#  10. S4 monitor (reuse model_aashto; girder is the monitored layer)  #
# ------------------------------------------------------------------ #
S4M_CRO        = ga.S4m_cro
S4M_GP_BOTTOM  = ga.S4m_gp_bottom
S4M_OFFSET     = ga.S4m_offset

# Strain-gauge footprint: average the bottom-fibre strain over a few cross-
# sections near S4 (a finite gauge length averages strain).  Element 20 of G4,
# integration points ip 0/1/2 (ip 3 = mid-span node = diaphragm, excluded).
_NIP = ga.N_IP_PER_ELE
S4M_AVG_CROS = [ga.S4m_girder * ga.NumEle_X * _NIP + ga.S4m_e * _NIP + ip
                for ip in (0, 1, 2)]   # -> [584, 585(=S4), 586]

def s4m_strain_from_gpu(gpu):
    """Average bottom-fibre strain (microstrain) over the gauge footprint,
    read directly from the GPU converged state."""
    return float(np.mean([gpu.get_trial_gp_strain(c, S4M_GP_BOTTOM)
                          for c in S4M_AVG_CROS])) * 1e6

def compute_S4m_disp2(U2):
    """Vertical displacement at the S4 station (G4, 0.305 m off mid-span),
    interpolated on the girder layer."""
    return ga.compute_S4m_disp(girder_full_disp(U2))
