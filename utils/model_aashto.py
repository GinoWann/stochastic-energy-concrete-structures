"""
model_aashto.py  --  AASHTO Type II Grillage Model
====================================================
7-girder prestressed concrete bridge grillage for KR-alpha
explicit + GPU nonlinear analysis.

Key differences from bridge_explicit_numpy/model.py:
  - 42 elements per girder (dx ~ 399 mm, half of original 84)
    sufficient for moving load resolution and nonlinear analysis
  - Returns K_init (initial elastic stiffness) separately from
    material state, for KR-alpha Mhat initialisation
  - cro_info list drives the nonlinear element integration
    (element-local GL3 IPs, no deduplication; 5-pt GL along section)
  - K_trans: preassembled elastic transverse-beam contribution

Coordinate system:
  X longitudinal, Y vertical (gravity = -Y), Z lateral
  Local frame of girder elements: R = I (identity),
    local y = global Y (vertical), local z = global Z (lateral)

  Section y-axis = vertical height  -> kz curvature (vertical bending)
  Section z-axis = lateral position -> ky curvature (lateral bending)

GL4 element integration (4-point Gauss-Lobatto per element, no deduplication):
  xi_GL4 = [0, (1-1/sqrt5)/2, (1+1/sqrt5)/2, 1] = [0, 0.27639, 0.72361, 1]
  w_GL4  = [1/12, 5/12, 5/12, 1/12]  (sum = 1)
  n_cro = 7 * 42 * 4 = 1176  (all IPs kept; physical endpoints shared by
  adjacent elements accumulate weights during assembly, which gives the
  correct composite result without explicit deduplication)
  The two interior points sit at +/-288.8 mm from each element node, which
  places one IP 288.8 mm from mid-span -- matching the field strain-gauge
  station 0.305 m (1 ft) off mid-span (Deng & Cai 2009) within 16 mm.
"""

import numpy as np
import time
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import eigsh

# ------------------------------------------------------------------ #
#  Bridge geometry                                                     #
# ------------------------------------------------------------------ #
L_span      = 16764.0      # mm
NumGirders  = 7
GirderSpace = 2130.0       # mm centre-to-centre
NumEle_X    = 42           # elements per girder (dx ~ 399 mm)
NumEle_X_84 = 84           # original mesh for moving-load node lookup
dx          = L_span / NumEle_X      # 399.143 mm
dx_fine     = L_span / NumEle_X_84  # 199.571 mm (fine mesh for load interp.)
NumNodes_X  = NumEle_X + 1          # 43 nodes per girder
NumNodes    = NumGirders * NumNodes_X  # 301 total
NumDOF      = NumNodes * 6           # 1806 total DOF

# Girder z-positions (m)
z_girder = np.array([(g - 3) * GirderSpace for g in range(NumGirders)],
                    dtype=np.float64)
# g=0: z=-6390, g=1: z=-4260, g=2: z=-2130, g=3: z=0,
# g=4: z=+2130, g=5: z=+4260, g=6: z=+6390

# Node X-positions
x_nodes = np.array([i * dx for i in range(NumNodes_X)], dtype=np.float64)

# ------------------------------------------------------------------ #
#  Diaphragm locations (column indices of nodes)                      #
# ------------------------------------------------------------------ #
# Bridge_explicit_numpy had diaphragms at i=0, 42, 84 on the 84-elem mesh.
# On our 42-elem mesh those correspond to i=0, 21, 42.
DIAPH_IDX = [0, 21, 42]

# ------------------------------------------------------------------ #
#  Construction-stage mass / dead-load constants                      #
# ------------------------------------------------------------------ #
RHO_CONCRETE = 2.693e-9       # N*s^2/mm^4 (= 2693 kg/m^3)
A_GIRDER_MM2 = 238064.0       # bare AASHTO Type II section area
DECK_THICKNESS_MM = 200.0
A_DECK_PER_GIRDER_MM2 = GirderSpace * DECK_THICKNESS_MM

DIAPH_B_MM = 300.0
DIAPH_H_MM = 600.0
A_DIAPH_MM2 = DIAPH_B_MM * DIAPH_H_MM

# ------------------------------------------------------------------ #
#  Node and DOF numbering                                              #
# ------------------------------------------------------------------ #
# node_idx(g, i) = g * NumNodes_X + i   (0-based girder g, node i)
# node_dof(g, i, d) = node_idx(g,i)*6 + d
#   DOF: 0=Ux, 1=Uy, 2=Uz, 3=Rx(torsion), 4=Ry, 5=Rz

def node_idx(g, i):
    return g * NumNodes_X + i

def node_dof(g, i, d):
    return node_idx(g, i) * 6 + d

# ------------------------------------------------------------------ #
#  Boundary conditions                                                 #
#  Left  (i=0):  fix Ux, Uy, Uz, Rx  (pin in plane, roller lateral)  #
#  Right (i=42): fix Uy, Uz, Rx       (roller: free Ux)               #
# ------------------------------------------------------------------ #
fixed_dofs = []
for g in range(NumGirders):
    # Fixed-bearing end (left): Ux, Uy, Uz, Rx fixed.  This end anchors the
    # longitudinal thrust; only the bending rotations Ry, Rz are free.
    for d in [0, 1, 2, 3]:   # Ux, Uy, Uz, Rx
        fixed_dofs.append(node_dof(g, 0, d))
    # Expansion-bearing end (right): Uy, Uz, Rx fixed.  Only Ux is RELEASED and
    # restrained by the longitudinal bearing spring (build_K_bearing), acting at
    # the bearing elevation (eccentric -> arch action).  Uz (lateral) stays
    # rigidly fixed: a Phase-1B-only lateral spring would leave the right end
    # laterally unrestrained in Phase 1A (rigid-body singularity), and lateral
    # response is negligible under the vertical vehicle load.
    for d in [1, 2, 3]:       # Uy, Uz, Rx
        fixed_dofs.append(node_dof(g, NumEle_X, d))

fixed_dofs = np.unique(np.array(fixed_dofs, dtype=np.int32))
free_mask  = np.ones(NumDOF, dtype=bool)
free_mask[fixed_dofs] = False
free_idx   = np.where(free_mask)[0]
n_free     = len(free_idx)

# DOF -> free index map (-1 = fixed)
g2f = np.full(NumDOF, -1, dtype=np.int32)
g2f[free_idx] = np.arange(n_free, dtype=np.int32)

print(f"[Model] Nodes={NumNodes}  DOF={NumDOF}  free={n_free}")

# ------------------------------------------------------------------ #
#  GL4 integration along element (4-point Gauss-Lobatto, shared ends) #
# ------------------------------------------------------------------ #
_a_GL4  = 1.0 / np.sqrt(5.0)
_xi_GL4 = np.array([0.0, 0.5*(1.0 - _a_GL4), 0.5*(1.0 + _a_GL4), 1.0],
                   dtype=np.float64)              # [0, 0.27639, 0.72361, 1]
_w_GL4  = np.array([1.0/12.0, 5.0/12.0, 5.0/12.0, 1.0/12.0], dtype=np.float64)
N_IP_PER_ELE = 4

# Cross-section list: each entry is (g, e, ip_local, node_i, node_j, L_e, xi, w_phys)
# Element-local GL3 IPs: all 882 (g,e,ip) tuples stored independently.
# Adjacent elements at the same physical node have separate cross-sections
# with independent material states. Assembly sums over cro_info.

def build_cro_info():
    """Build cross-section integration list (element-local GL3 IPs, no deduplication)."""
    cro_list = []
    for g in range(NumGirders):
        for e in range(NumEle_X):
            ni = node_idx(g, e)
            nj = node_idx(g, e + 1)
            L_e = dx
            for ip, (xi, w) in enumerate(zip(_xi_GL4, _w_GL4)):
                w_phys = w * L_e    # physical weight (mm)
                cro_list.append((g, e, ip, ni, nj, L_e, xi, w_phys))
    return cro_list

cro_info = build_cro_info()
n_cro    = len(cro_info)   # 7 * 42 * 4 = 1176
print(f"[Model] n_cro = {n_cro}  (7 girders x {NumEle_X} elem x {N_IP_PER_ELE} IP)")

# ------------------------------------------------------------------ #
#  Section / material properties for initial elastic stiffness         #
# ------------------------------------------------------------------ #
from .section_aashto import (
    Ec_girder, EIz_girder, EIy_girder, EA_girder,
    gp_concrete, y_gp, z_gp, yb_true
)

# Torsional stiffness (elastic, approximate for thin-walled I-section)
# GJ ≈ 0.4 * Ec * Iy  (rough order-of-magnitude for I-section)
nu_c   = 0.20           # Poisson's ratio
Gc     = Ec_girder / (2.0 * (1.0 + nu_c))
# J from thin-wall formula (Bredt): not computed here; use a reasonable estimate
# For AASHTO Type II, J ≈ 1e9 mm4 (similar to bridge_explicit_numpy)
J_sec  = 1.0e9          # mm4  (torsion constant)
GJ_sec = Gc * J_sec

# ------------------------------------------------------------------ #
#  Coordinate transformation (R = I for all longitudinal girders)      #
# ------------------------------------------------------------------ #
# local_x = [1,0,0], local_y = [0,1,0], local_z = [0,0,1]  (identity)
# Tg = block-diag(I,I,I,I) = I_12 (12x12 identity)

def element_basic_disp_longitudinal(ug_elem, L):
    """
    Compute basic deformations v (6,) from 12-DOF global element vector.
    For R=I: local = global.  OpenSees LinearCrdTransf3d (no offsets).
    DOF order per node: [Ux, Uy, Uz, Rx, Ry, Rz]
    """
    oneOverL = 1.0 / L
    # ul = ug (R=I)
    ul = ug_elem
    return np.array([
        ul[6] - ul[0],                                   # axial
        ul[5] + oneOverL * (ul[1] - ul[7]),              # thetaZ_I + chord_y
        ul[11] + oneOverL * (ul[1] - ul[7]),             # thetaZ_J + chord_y
        ul[4] + oneOverL * (ul[8] - ul[2]),              # thetaY_I + chord_z
        ul[10] + oneOverL * (ul[8] - ul[2]),             # thetaY_J + chord_z
        ul[9] - ul[3],                                   # twist
    ], dtype=np.float64)


def section_deform_at_xi(v, L, xi):
    """
    Section deformation {eps0, kz, ky} at position xi in [0,1].
    Hermite B-matrix kinematics (OpenSees DispBeamColumn3d convention).
    """
    oneOverL = 1.0 / L
    xi6  = 6.0 * xi
    eps0 = oneOverL * v[0]
    kz   = oneOverL * ((xi6 - 4.0) * v[1] + (xi6 - 2.0) * v[2])  # vertical bending
    ky   = oneOverL * ((xi6 - 4.0) * v[3] + (xi6 - 2.0) * v[4])  # lateral bending
    return eps0, kz, ky


# ------------------------------------------------------------------ #
#  Compute Dis_cro: section deformations at all n_cro cross-sections   #
# ------------------------------------------------------------------ #
def compute_dis_cro(U_full):
    """
    U_full: (NumDOF,) full displacement vector.
    Returns h_Dis (n_cro * 3,): [eps0, kz, ky] per cross-section.
    """
    h_Dis = np.zeros(3 * n_cro, dtype=np.float64)
    for i_cro, (g, e, ip, ni, nj, L_e, xi, w_phys) in enumerate(cro_info):
        dof_I = np.arange(ni * 6, (ni + 1) * 6)
        dof_J = np.arange(nj * 6, (nj + 1) * 6)
        ug    = np.concatenate([U_full[dof_I], U_full[dof_J]])
        v     = element_basic_disp_longitudinal(ug, L_e)
        eps0, kz, ky = section_deform_at_xi(v, L_e, xi)
        h_Dis[3 * i_cro + 0] = eps0
        h_Dis[3 * i_cro + 1] = kz
        h_Dis[3 * i_cro + 2] = ky
    return h_Dis


# ------------------------------------------------------------------ #
#  Elastic 3D beam local stiffness (12x12)                            #
# ------------------------------------------------------------------ #
def elastic_beam_stiff_local(EA, EIz, EIy, GJ, L):
    """Full 12x12 Euler-Bernoulli beam local stiffness."""
    kl = np.zeros((12, 12), dtype=np.float64)
    # Axial
    kl[0, 0]  =  EA / L;  kl[0, 6] = -EA / L
    kl[6, 0]  = -EA / L;  kl[6, 6] =  EA / L
    # Torsion
    kl[3, 3]  =  GJ / L;  kl[3, 9] = -GJ / L
    kl[9, 3]  = -GJ / L;  kl[9, 9] =  GJ / L
    # Bending about z (Iy -> uy, Rz) [DOF 1,5,7,11]
    k1 = 12 * EIz / L**3;  k2 = 6 * EIz / L**2
    k3 =  4 * EIz / L;     k4 = 2 * EIz / L
    kl[1, 1]  =  k1;  kl[1, 5]  =  k2;  kl[1, 7]  = -k1;  kl[1, 11] =  k2
    kl[5, 1]  =  k2;  kl[5, 5]  =  k3;  kl[5, 7]  = -k2;  kl[5, 11] =  k4
    kl[7, 1]  = -k1;  kl[7, 5]  = -k2;  kl[7, 7]  =  k1;  kl[7, 11] = -k2
    kl[11, 1] =  k2;  kl[11, 5] =  k4;  kl[11, 7] = -k2;  kl[11, 11] =  k3
    # Bending about y (Iz -> uz, Ry) [DOF 2,4,8,10]
    k5 = 12 * EIy / L**3;  k6 = 6 * EIy / L**2
    k7 =  4 * EIy / L;     k8 = 2 * EIy / L
    kl[2, 2]  =  k5;  kl[2, 4]  = -k6;  kl[2, 8]  = -k5;  kl[2, 10] = -k6
    kl[4, 2]  = -k6;  kl[4, 4]  =  k7;  kl[4, 8]  =  k6;  kl[4, 10] =  k8
    kl[8, 2]  = -k5;  kl[8, 4]  =  k6;  kl[8, 8]  =  k5;  kl[8, 10] =  k6
    kl[10, 2] = -k6;  kl[10, 4] =  k8;  kl[10, 8] =  k6;  kl[10, 10] = k7
    return kl


# ------------------------------------------------------------------ #
#  Initial elastic stiffness K_init (for Mhat initialisation)          #
# ------------------------------------------------------------------ #
def build_K_girder():
    """Build bare longitudinal girder stiffness only, returned on free DOFs."""
    print("[Model] Building K_girder (bare longitudinal girders) ...")
    t0 = time.time()
    K = lil_matrix((NumDOF, NumDOF), dtype=np.float64)
    kl_long = elastic_beam_stiff_local(EA_girder, EIz_girder, EIy_girder,
                                        GJ_sec, dx)
    for g in range(NumGirders):
        for e in range(NumEle_X):
            ni = node_idx(g, e)
            nj = node_idx(g, e + 1)
            rows = np.r_[ni*6:(ni+1)*6, nj*6:(nj+1)*6]
            K[np.ix_(rows, rows)] += kl_long
    K_free = K.tocsr()[np.ix_(free_idx, free_idx)]
    print(f"[Model] K_girder built in {time.time()-t0:.1f}s  nnz={K_free.nnz}")
    return K_free


def build_K_init():
    """
    Build initial global elastic stiffness matrix (sparse, CSR).
    Longitudinal girder elements use AASHTO section elastic properties.
    Transverse diaphragm beams use bridge_explicit_numpy properties.
    """
    print("[Model] Building K_init ...")
    t0  = time.time()
    K   = lil_matrix((NumDOF, NumDOF), dtype=np.float64)

    # ---- Longitudinal girder elements ----
    kl_long = elastic_beam_stiff_local(EA_girder, EIz_girder, EIy_girder,
                                        GJ_sec, dx)
    # For R=I: kg = kl (no rotation needed)
    for g in range(NumGirders):
        for e in range(NumEle_X):
            ni  = node_idx(g, e)
            nj  = node_idx(g, e + 1)
            rows = np.r_[ni*6:(ni+1)*6, nj*6:(nj+1)*6]
            K[np.ix_(rows, rows)] += kl_long

    # ---- Transverse elements: deck strips (all columns) + diaphragms (3 positions) ----
    # Matches VBI_Explicit_GPU.tcl section 8:
    #   geomTransf Linear 2  1.0 0.0 0.0  (vecxzPlane=X → local_y=X, local_z=Y)
    #   Local frame: local_x=Z(transverse), local_y=X(longitudinal), local_z=Y(vertical)
    #   In elastic_beam_stiff_local(EA, EIz, EIy, GJ, L):
    #     EIy → governs local Uz = global Uy (VERTICAL)
    #     EIz → governs local Uy = global Ux (longitudinal)
    E_deck_mm = 29440.0          # MPa
    G_deck_mm = E_deck_mm / (2.0 * (1.0 + 0.2))   # 10320.8 MPa
    L_dia     = GirderSpace      # 2130 mm

    # --- Deck strip: b_strip (longitudinal) × h_strip (vertical) ---
    b_strip  = dx           # longitudinal tributary width = dx = 399.143 mm
    h_strip  = 200.0        # slab thickness (mm)
    A_strip  = b_strip * h_strip
    # Iy_strip  = moment about local_y = ∫z² dA where z=local_z(vertical dim)
    Iy_strip = b_strip * h_strip**3 / 12.0   # → VERTICAL (Y) coupling
    # Iz_strip  = moment about local_z = ∫y² dA where y=local_y(longitudinal dim)
    Iz_strip = h_strip * b_strip**3 / 12.0   # → longitudinal (X) coupling
    J_strip  = b_strip * h_strip**3 * 0.333  # torsion (h_strip < b_strip)
    kl_strip = elastic_beam_stiff_local(E_deck_mm * A_strip,
                                         E_deck_mm * Iz_strip,
                                         E_deck_mm * Iy_strip,
                                         G_deck_mm * J_strip, L_dia)

    # --- Diaphragm: b_dia (longitudinal) × h_dia (vertical), 300×600 mm from TCL ---
    b_dia  = 300.0; h_dia  = 600.0   # mm
    A_dia_ = b_dia * h_dia
    Iy_dia_ = b_dia * h_dia**3 / 12.0   # → VERTICAL (Y) coupling = 5.4e9 mm4
    Iz_dia_ = h_dia * b_dia**3 / 12.0   # → longitudinal coupling  = 1.35e9 mm4
    J_dia_  = h_dia * b_dia**3 * 0.333  # torsion (b_dia < h_dia)  = 5.39e9 mm4
    kl_dia  = elastic_beam_stiff_local(E_deck_mm * A_dia_,
                                        E_deck_mm * Iz_dia_,
                                        E_deck_mm * Iy_dia_,
                                        G_deck_mm * J_dia_, L_dia)

    # Coordinate transformation: R_trans = R^T  (global→local)
    # Row 0 = local_x in global = [0,0,1] (Z), Row 1 = local_y = [1,0,0] (X),
    # Row 2 = local_z = [0,1,0] (Y=vertical)
    R_trans = np.array([[0.0, 0.0, 1.0],
                         [1.0, 0.0, 0.0],
                         [0.0, 1.0, 0.0]], dtype=np.float64)
    Tg_t = np.zeros((12, 12), dtype=np.float64)
    for k in range(4):
        Tg_t[3*k:3*k+3, 3*k:3*k+3] = R_trans
    kg_strip = Tg_t.T @ kl_strip @ Tg_t
    kg_dia   = Tg_t.T @ kl_dia   @ Tg_t

    # Assemble: deck strips at ALL node columns; diaphragms at DIAPH_IDX only
    diaph_set = set(DIAPH_IDX)
    for node_col in range(NumNodes_X):        # 0 … NumEle_X  (43 columns)
        for g in range(NumGirders - 1):       # 6 pairs
            ni   = node_idx(g,   node_col)
            nj   = node_idx(g+1, node_col)
            rows = np.r_[ni*6:(ni+1)*6, nj*6:(nj+1)*6]
            K[np.ix_(rows, rows)] += kg_strip
            if node_col in diaph_set:
                K[np.ix_(rows, rows)] += kg_dia

    print(f"[Model] K_init built in {time.time()-t0:.1f}s")
    K_csr = K.tocsr()
    return K_csr


# ------------------------------------------------------------------ #
#  Transverse-beam stiffness (separate, for runtime force evaluation)  #
# ------------------------------------------------------------------ #
def build_K_trans():
    """
    Transverse stiffness (deck strips + diaphragms), free DOFs only.
    Matches build_K_init transverse section and VBI_Explicit_GPU.tcl Section 8.
    Used for ft_eq = K_trans @ U_eq in fi_eq calculation.
    """
    E_deck_mm = 29440.0
    G_deck_mm = E_deck_mm / 2.4
    L_dia     = GirderSpace

    # Deck strip
    b_strip = dx; h_strip = 200.0
    A_strip  = b_strip * h_strip
    Iy_strip = b_strip * h_strip**3 / 12.0
    Iz_strip = h_strip * b_strip**3 / 12.0
    J_strip  = b_strip * h_strip**3 * 0.333
    kl_strip = elastic_beam_stiff_local(E_deck_mm * A_strip,
                                         E_deck_mm * Iz_strip,
                                         E_deck_mm * Iy_strip,
                                         G_deck_mm * J_strip, L_dia)

    # Diaphragm (300x600 mm from TCL)
    b_dia = 300.0; h_dia = 600.0
    A_dia_  = b_dia * h_dia
    Iy_dia_ = b_dia * h_dia**3 / 12.0
    Iz_dia_ = h_dia * b_dia**3 / 12.0
    J_dia_  = h_dia * b_dia**3 * 0.333
    kl_dia  = elastic_beam_stiff_local(E_deck_mm * A_dia_,
                                        E_deck_mm * Iz_dia_,
                                        E_deck_mm * Iy_dia_,
                                        G_deck_mm * J_dia_, L_dia)

    R_trans = np.array([[0.0, 0.0, 1.0],
                         [1.0, 0.0, 0.0],
                         [0.0, 1.0, 0.0]], dtype=np.float64)
    Tg_t = np.zeros((12, 12), dtype=np.float64)
    for k in range(4):
        Tg_t[3*k:3*k+3, 3*k:3*k+3] = R_trans
    kg_strip = Tg_t.T @ kl_strip @ Tg_t
    kg_dia   = Tg_t.T @ kl_dia   @ Tg_t

    K = lil_matrix((NumDOF, NumDOF), dtype=np.float64)
    diaph_set = set(DIAPH_IDX)
    for node_col in range(NumNodes_X):
        for g in range(NumGirders - 1):
            ni   = node_idx(g,   node_col)
            nj   = node_idx(g+1, node_col)
            rows = np.r_[ni*6:(ni+1)*6, nj*6:(nj+1)*6]
            K[np.ix_(rows, rows)] += kg_strip
            if node_col in diaph_set:
                K[np.ix_(rows, rows)] += kg_dia

    K_free = K.tocsr()[np.ix_(free_idx, free_idx)]
    return K_free


# ------------------------------------------------------------------ #
#  Composite deck slab elastic stiffness (longitudinal elements)      #
# ------------------------------------------------------------------ #
def build_K_deck():
    """
    Elastic composite deck slab contribution to longitudinal girder elements.
    Matches VBI_Explicit_GPU.tcl:
      patch quad 12 ...  y: 512.3->712.3 mm, z: +-1065 mm, E_deck=29440 MPa

    Section stiffness matrix D_deck (3x3) at girder centroid reference:
      D = E_d * [[A_d,       -A_d*y_d,            0    ],
                 [-A_d*y_d,  I_d+A_d*y_d^2,       0    ],
                 [0,          0,                  I_dy  ]]

    Off-diagonal terms capture axial-bending coupling due to deck eccentricity.
    Returns K_deck (sparse, free DOFs) — add to K_free for composite stiffness.
    f_deck = K_deck @ U_free  (linear elastic, no GPU needed).
    """
    E_d  = 29440.0          # MPa  deck slab concrete modulus (29.44 GPa)
    y_lo = 512.3            # mm (deck bottom from girder centroid)
    y_hi = 712.3            # mm (deck top)
    b_d  = GirderSpace      # 2130 mm (tributary width = girder spacing)
    h_d  = y_hi - y_lo      # 200 mm (slab thickness)

    A_d  = b_d * h_d                        # 426 000 mm²
    y_d  = (y_lo + y_hi) / 2.0             # 612.3 mm  centroid from girder centroid
    I_d  = b_d * h_d**3 / 12.0             # 1.42e9 mm⁴  own Iz about deck centroid
    I_dy = h_d * b_d**3 / 12.0             # 1.61e12 mm⁴ own Iy (lateral)

    D_deck = E_d * np.array([
        [ A_d,          -A_d * y_d,              0.0 ],
        [-A_d * y_d,    I_d + A_d * y_d**2,      0.0 ],
        [ 0.0,           0.0,                    I_dy ]
    ], dtype=np.float64)

    EIz_add = E_d * (I_d + A_d * y_d**2)
    EA_add  = E_d * A_d
    print(f"[Deck]  EA_deck={EA_add:.3e} N  EIz_deck(at girder c)={EIz_add:.3e} N·mm²")

    # Accumulate basic stiffness per element (same GL4 integration as cro_info)
    kb_elem = {}
    for i_cro, (g, e, ip, ni, nj, L_e, xi, w_phys) in enumerate(cro_info):
        xi6      = 6.0 * xi
        oneOverL = 1.0 / L_e

        B = np.zeros((3, 6))
        B[0, 0] = oneOverL
        B[1, 1] = (xi6 - 4.0) * oneOverL
        B[1, 2] = (xi6 - 2.0) * oneOverL
        B[2, 3] = (xi6 - 4.0) * oneOverL
        B[2, 4] = (xi6 - 2.0) * oneOverL

        dkb = B.T @ D_deck @ B * w_phys
        key = (g, e)
        if key not in kb_elem:
            kb_elem[key] = np.zeros((6, 6))
        kb_elem[key] += dkb

    # Transform basic → global (same as assemble_stiffness_from_tangent)
    K_glob = lil_matrix((NumDOF, NumDOF), dtype=np.float64)
    for (g, e), kb in kb_elem.items():
        ni = node_idx(g, e)
        nj = node_idx(g, e + 1)
        L_e = dx
        oneOverL = 1.0 / L_e

        tmp = np.zeros((6, 12))
        for ii in range(6):
            tmp[ii, 0]  = -kb[ii, 0]
            tmp[ii, 1]  =  oneOverL * (kb[ii, 1] + kb[ii, 2])
            tmp[ii, 2]  = -oneOverL * (kb[ii, 3] + kb[ii, 4])
            tmp[ii, 3]  = -kb[ii, 5]
            tmp[ii, 4]  =  kb[ii, 3]
            tmp[ii, 5]  =  kb[ii, 1]
            tmp[ii, 6]  =  kb[ii, 0]
            tmp[ii, 7]  = -tmp[ii, 1]
            tmp[ii, 8]  = -tmp[ii, 2]
            tmp[ii, 9]  =  kb[ii, 5]
            tmp[ii, 10] =  kb[ii, 4]
            tmp[ii, 11] =  kb[ii, 2]
        kl = np.zeros((12, 12))
        for ii in range(12):
            kl[0,  ii] = -tmp[0, ii]
            kl[1,  ii] =  oneOverL * (tmp[1, ii] + tmp[2, ii])
            kl[2,  ii] = -oneOverL * (tmp[3, ii] + tmp[4, ii])
            kl[3,  ii] = -tmp[5, ii]
            kl[4,  ii] =  tmp[3, ii]
            kl[5,  ii] =  tmp[1, ii]
            kl[6,  ii] =  tmp[0, ii]
            kl[7,  ii] = -kl[1, ii]
            kl[8,  ii] = -kl[2, ii]
            kl[9,  ii] =  tmp[5, ii]
            kl[10, ii] =  tmp[4, ii]
            kl[11, ii] =  tmp[2, ii]

        rows = np.r_[ni*6:(ni+1)*6, nj*6:(nj+1)*6]
        K_glob[np.ix_(rows, rows)] += kl

    K_free = K_glob.tocsr()[np.ix_(free_idx, free_idx)]
    print(f"[Deck]  K_deck assembled  nnz={K_free.nnz}")
    return K_free, D_deck


# ------------------------------------------------------------------ #
#  Elastomeric / doweled bearing horizontal restraint                  #
# ------------------------------------------------------------------ #
def build_K_bearing(k_x, d_arm=yb_true):
    """
    Longitudinal expansion-bearing spring at the RIGHT span end only (the left
    end is the fixed bearing, rigidly anchored in Ux).

    The Ux spring acts at the bearing elevation d_arm below the girder centroid
    (rigid-arm idealisation): the reaction H = k_x*(Ux + d_arm*Rz) supplies BOTH
    an axial thrust and a moment H*d_arm -> arch action that opposes sagging,
    reducing deflection and (especially) bottom-fibre strain.  Per right-end
    node the 2x2 stiffness on (Ux, Rz) is k_x*[[1, d],[d, d^2]].

    Activated stress-free at the Phase-1A state (see construction_stage); lateral
    (Uz) stays rigidly fixed so Phase 1A is not laterally singular.
    Returns free-DOF sparse (CSR).

    Parameters
    ----------
    k_x   : float  longitudinal bearing stiffness at the expansion end (N/mm).
    d_arm : float  bearing eccentricity below girder centroid (mm); default yb_true.
    """
    K = lil_matrix((NumDOF, NumDOF), dtype=np.float64)
    d = float(d_arm)
    end = NumEle_X                       # right (expansion) end only
    for g in range(NumGirders):
        ux = node_dof(g, end, 0)
        rz = node_dof(g, end, 5)
        K[ux, ux] += k_x
        K[ux, rz] += k_x * d
        K[rz, ux] += k_x * d
        K[rz, rz] += k_x * d * d
    K_free = K.tocsr()[np.ix_(free_idx, free_idx)]
    print(f"[Bearing] K_bearing (right end, longitudinal) assembled  k_x={k_x:.3e} N/mm  "
          f"d_arm={d:.1f} mm  nnz={K_free.nnz}")
    return K_free


# ------------------------------------------------------------------ #
#  Lumped mass matrix (diagonal, free DOFs)                           #
# ------------------------------------------------------------------ #
def build_M_free(include_girder=True, include_deck=True, include_diaphragm=False,
                 verbose=True):
    """
    Lumped nodal mass (diagonal) + consistent rotational inertia.

    Unit system: mm - N - s  →  mass in N·s²/mm (= tonne = 1000 kg)
    Conversion:  rho [kg/m³]  →  rho [N·s²/mm⁴] = rho_kg_m3 × 1e-12

    Translational DOFs: lumped mass (matches VBI_Explicit_GPU.tcl)
      m_node = rho * A_total * trib_length

    Rotational DOFs: consistent element mass contribution
      From Euler-Bernoulli consistent mass matrix (per element per end node):
        I_bend (θy, θz) = 4 * m_elem * L² / 420
                        = 4 * m_per_mm * L³ / 420
        I_tors (θx)     = I_bend / 2   (conservative approximation)

      Interior nodes receive contributions from TWO adjacent elements.

    This nonsingular M is required by KR-α explicit theory.
    Ref: Kolay & Ricles 2019, Xie et al. 2023 -- "mass matrix M must be nonsingular"
    """
    area_line = 0.0
    if include_girder:
        area_line += A_GIRDER_MM2
    if include_deck:
        area_line += A_DECK_PER_GIRDER_MM2

    m_per_mm = RHO_CONCRETE * area_line

    # Consistent rotational inertia per element per end node
    # I_bend = 4 * (m_per_mm * dx) * dx² / 420  [N·s²·mm]
    I_bend = 4.0 * m_per_mm * dx**3 / 420.0   # θy, θz  [N·s²·mm]
    I_tors = I_bend * 0.5                      # θx  (torsion, conservative)

    M_full = np.zeros(NumDOF, dtype=np.float64)

    if area_line > 0.0:
        # --- Translational lumped mass from longitudinal distributed components ---
        for g in range(NumGirders):
            for i in range(NumNodes_X):
                trib = dx / 2.0 if (i == 0 or i == NumEle_X) else dx
                m_t = m_per_mm * trib
                nd = node_idx(g, i)
                M_full[nd*6 + 0] += m_t
                M_full[nd*6 + 1] += m_t
                M_full[nd*6 + 2] += m_t

        # --- Consistent rotational mass from longitudinal beam elements ---
        for g in range(NumGirders):
            for e in range(NumEle_X):
                ni = node_idx(g, e)
                nj = node_idx(g, e + 1)
                for nd in [ni, nj]:
                    M_full[nd*6 + 3] += I_tors
                    M_full[nd*6 + 4] += I_bend
                    M_full[nd*6 + 5] += I_bend

    if include_diaphragm:
        # Lump transverse diaphragm mass to its end nodes.
        m_dia_elem = RHO_CONCRETE * A_DIAPH_MM2 * GirderSpace
        for node_col in DIAPH_IDX:
            for g in range(NumGirders - 1):
                for nd in [node_idx(g, node_col), node_idx(g + 1, node_col)]:
                    M_full[nd*6 + 0] += 0.5 * m_dia_elem
                    M_full[nd*6 + 1] += 0.5 * m_dia_elem
                    M_full[nd*6 + 2] += 0.5 * m_dia_elem

    M_free = M_full[free_idx]

    # Diagnostic: rotational mass at interior node = 2 * I_bend (two elements)
    rot_dofs = np.array([(free_idx[i] % 6) in (3, 4, 5) for i in range(n_free)], dtype=bool)
    if verbose:
        parts = []
        if include_girder:
            parts.append("girder")
        if include_deck:
            parts.append("deck")
        if include_diaphragm:
            parts.append("diaphragm")
        label = "+".join(parts) if parts else "none"
        print(f"[Model] M_free({label}): trans_node={m_per_mm*dx:.4e} N*s^2/mm")
        print(f"[Model] I_rot consistent: I_bend={I_bend:.4e} (end-node per elem)  "
              f"I_bend_interior={2*I_bend:.4e} N*s^2*mm")
        if np.any(rot_dofs):
            print(f"[Model] M_rot min={M_free[rot_dofs].min():.4e}  "
                  f"max={M_free[rot_dofs].max():.4e}")
    return M_free


def build_gravity_load(include_girder=True, include_deck=True,
                       include_diaphragm=False, g_accel=9810.0):
    """Build downward gravity load on free Uy DOFs for selected components."""
    M_comp = build_M_free(include_girder=include_girder,
                          include_deck=include_deck,
                          include_diaphragm=include_diaphragm,
                          verbose=False)
    P = np.zeros(n_free, dtype=np.float64)
    uy_mask = (free_idx % 6) == 1
    P[uy_mask] = -M_comp[uy_mask] * g_accel
    return P


# ------------------------------------------------------------------ #
#  Full displacement vector from free DOFs                            #
# ------------------------------------------------------------------ #
def full_disp(U_free):
    """Expand free-DOF vector to NumDOF (zeros at fixed DOFs)."""
    U = np.zeros(NumDOF, dtype=np.float64)
    U[free_idx] = U_free
    return U


# ------------------------------------------------------------------ #
#  Section force assembly -> global internal force vector             #
# ------------------------------------------------------------------ #
def assemble_fiber_forces(sec_F, U_full):
    """
    sec_F: (n_cro, 3) array of {N, Mz, My} from GPU section integration.
    U_full: current full displacement (for elastic torsion).
    Returns f_int_fiber (n_free,): internal force vector from fiber elements.
    """
    f_int = np.zeros(NumDOF, dtype=np.float64)
    # Accumulate basic forces per element
    q_elem = {}   # key: (g,e) -> (6,) basic force vector

    for i_cro, (g, e, ip, ni, nj, L_e, xi, w_phys) in enumerate(cro_info):
        xi6 = 6.0 * xi
        oneOverL = 1.0 / L_e
        N_s, Mz_s, My_s = sec_F[i_cro]
        s = np.array([N_s, Mz_s, My_s])

        # B-matrix: 3x6 at this xi
        B = np.zeros((3, 6))
        B[0, 0] = oneOverL
        B[1, 1] = (xi6 - 4.0) * oneOverL
        B[1, 2] = (xi6 - 2.0) * oneOverL
        B[2, 3] = (xi6 - 4.0) * oneOverL
        B[2, 4] = (xi6 - 2.0) * oneOverL

        dq = B.T @ s * w_phys    # basic force increment

        key = (g, e)
        if key not in q_elem:
            q_elem[key] = np.zeros(6)
        q_elem[key] += dq

    # Transform basic forces -> global and assemble
    for (g, e), q in q_elem.items():
        ni   = node_idx(g, e)
        nj   = node_idx(g, e + 1)
        L_e  = dx
        # Add elastic torsion
        dof_I = np.arange(ni*6, (ni+1)*6)
        dof_J = np.arange(nj*6, (nj+1)*6)
        ug    = np.concatenate([U_full[dof_I], U_full[dof_J]])
        v5    = ug[9] - ug[3]   # twist = ul[9]-ul[3] for R=I
        q[5]  = GJ_sec / L_e * v5

        # For R=I: Tg=I, so pg = basic_to_local_force(q,L) directly
        # OpenSees LinearCrdTransf3d::getGlobalResistingForce (no p0)
        oneOverL = 1.0 / L_e
        pg = np.array([
            -q[0],
             oneOverL * (q[1] + q[2]),
            -oneOverL * (q[3] + q[4]),
            -q[5],
             q[3],
             q[1],
             q[0],
            -oneOverL * (q[1] + q[2]),
             oneOverL * (q[3] + q[4]),
             q[5],
             q[4],
             q[2],
        ], dtype=np.float64)

        rows = np.r_[ni*6:(ni+1)*6, nj*6:(nj+1)*6]
        f_int[rows] += pg

    return f_int[free_idx]


# ------------------------------------------------------------------ #
#  Element stiffness assembly for Newton phase (from sec tangent)     #
# ------------------------------------------------------------------ #
def assemble_stiffness_from_tangent(sec_K_3x3, U_full, add_trans=True):
    """
    sec_K_3x3: (n_cro, 3, 3) section tangent matrices from GPU.
    add_trans: if True, add elastic diaphragm transverse beams (needed for
               Phase-1A standalone solve); set False in dynamic loop where
               K_trans_dense is added externally to avoid double-counting.
    Returns K_free (n_free x n_free) dense for Newton solve.
    """
    K_glob = np.zeros((NumDOF, NumDOF), dtype=np.float64)

    # Accumulate basic stiffness per element
    kb_elem = {}
    for i_cro, (g, e, ip, ni, nj, L_e, xi, w_phys) in enumerate(cro_info):
        xi6 = 6.0 * xi
        oneOverL = 1.0 / L_e
        K_s = sec_K_3x3[i_cro]   # 3x3

        B = np.zeros((3, 6))
        B[0, 0] = oneOverL
        B[1, 1] = (xi6 - 4.0) * oneOverL
        B[1, 2] = (xi6 - 2.0) * oneOverL
        B[2, 3] = (xi6 - 4.0) * oneOverL
        B[2, 4] = (xi6 - 2.0) * oneOverL

        dkb = B.T @ K_s @ B * w_phys
        key = (g, e)
        if key not in kb_elem:
            kb_elem[key] = np.zeros((6, 6))
        kb_elem[key] += dkb

    # Transform kb -> global stiffness
    for (g, e), kb in kb_elem.items():
        ni = node_idx(g, e)
        nj = node_idx(g, e + 1)
        L_e = dx
        # Add elastic torsion
        kb[5, 5] += GJ_sec / L_e

        # Local stiffness: kl = Tbl^T @ kb @ Tbl  (R=I, no transform)
        # basic_to_local_stiff (OpenSees LinearCrdTransf3d)
        oneOverL = 1.0 / L_e
        tmp = np.zeros((6, 12))
        for ii in range(6):
            tmp[ii, 0]  = -kb[ii, 0]
            tmp[ii, 1]  =  oneOverL * (kb[ii, 1] + kb[ii, 2])
            tmp[ii, 2]  = -oneOverL * (kb[ii, 3] + kb[ii, 4])
            tmp[ii, 3]  = -kb[ii, 5]
            tmp[ii, 4]  =  kb[ii, 3]
            tmp[ii, 5]  =  kb[ii, 1]
            tmp[ii, 6]  =  kb[ii, 0]
            tmp[ii, 7]  = -tmp[ii, 1]
            tmp[ii, 8]  = -tmp[ii, 2]
            tmp[ii, 9]  =  kb[ii, 5]
            tmp[ii, 10] =  kb[ii, 4]
            tmp[ii, 11] =  kb[ii, 2]
        kl = np.zeros((12, 12))
        for ii in range(12):
            kl[0,  ii] = -tmp[0, ii]
            kl[1,  ii] =  oneOverL * (tmp[1, ii] + tmp[2, ii])
            kl[2,  ii] = -oneOverL * (tmp[3, ii] + tmp[4, ii])
            kl[3,  ii] = -tmp[5, ii]
            kl[4,  ii] =  tmp[3, ii]
            kl[5,  ii] =  tmp[1, ii]
            kl[6,  ii] =  tmp[0, ii]
            kl[7,  ii] = -kl[1, ii]
            kl[8,  ii] = -kl[2, ii]
            kl[9,  ii] =  tmp[5, ii]
            kl[10, ii] =  tmp[4, ii]
            kl[11, ii] =  tmp[2, ii]
        # For R=I: kg = kl
        rows = np.r_[ni*6:(ni+1)*6, nj*6:(nj+1)*6]
        K_glob[np.ix_(rows, rows)] += kl

    if add_trans:
        # Add elastic diaphragm transverse beams at DIAPH_IDX.
        # Skip when add_trans=False (dynamic loop adds full K_trans externally).
        # NOTE: unused in the VBI pipeline (callers pass add_trans=False); this is
        # a legacy standalone-solve fallback with its own (mismatched) diaphragm
        # section.  Modulus kept consistent at 29440 MPa.
        E_dia_mm = 29440.0
        G_dia    = E_dia_mm / 2.4
        A_dia    = 0.40e6;  Iz_dia = 0.12e12;  Iy_dia = 0.04e12;  J_dia = 0.01e12
        kl_dia   = elastic_beam_stiff_local(E_dia_mm * A_dia,
                                             E_dia_mm * Iz_dia,
                                             E_dia_mm * Iy_dia,
                                             G_dia * J_dia, GirderSpace)
        R_trans = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
        Tg_t = np.zeros((12, 12))
        for k in range(4):
            Tg_t[3*k:3*k+3, 3*k:3*k+3] = R_trans
        kg_dia = Tg_t.T @ kl_dia @ Tg_t
        for node_col in DIAPH_IDX:
            for g in range(NumGirders - 1):
                ni   = node_idx(g,   node_col)
                nj   = node_idx(g+1, node_col)
                rows = np.r_[ni*6:(ni+1)*6, nj*6:(nj+1)*6]
                K_glob[np.ix_(rows, rows)] += kg_dia

    K_free = K_glob[np.ix_(free_idx, free_idx)]
    return K_free


# ------------------------------------------------------------------ #
#  S4 monitor point (midspan of girder 4, 1-indexed = g=3, 0-indexed) #
# ------------------------------------------------------------------ #
# Girder 4 in 1-indexed = g=3 in 0-indexed (middle girder)
# Midspan node: i = NumEle_X // 2 = 21
S4_girder      = 3          # 0-based girder index (middle girder)
S4_node_i      = NumEle_X // 2   # = 21 (midspan node)
S4_node        = node_idx(S4_girder, S4_node_i)
S4_free_dof_Uy = g2f[node_dof(S4_girder, S4_node_i, 1)]   # Uy free DOF

print(f"[Model] S4 monitor: girder={S4_girder} node_i={S4_node_i} "
      f"free_dof_Uy={S4_free_dof_Uy}")


# ------------------------------------------------------------------ #
#  Compute strain at S4 (bottom fiber, using section deformation)     #
# ------------------------------------------------------------------ #
def compute_S4_strain(h_Dis):
    """
    Approximate bottom-fiber strain at S4 midspan cross-section.
    S4 corresponds to the midpoint IP (xi=0.5) of the element that
    contains the midspan node -- element e = NumEle_X//2 - 1, ip=2 (xi=1.0).
    Or more precisely, use the GP at S4_node_i which is shared endpoint.
    """
    from .section_aashto import y_gp, yb_true
    # Find the cro index corresponding to S4: girder 3, element 20, xi=1.0
    # (the right endpoint of element 20 = node 21 = midspan)
    e_s4 = S4_node_i - 1    # element ending at midspan node (0-indexed: e=20)
    ip_s4 = 2               # xi=1.0 (right endpoint)
    i_cro_s4 = None
    for i_cro, (g, e, ip, ni, nj, L_e, xi, w_phys) in enumerate(cro_info):
        if g == S4_girder and e == e_s4 and ip == ip_s4:
            i_cro_s4 = i_cro
            break
    if i_cro_s4 is None:
        return 0.0
    eps0 = h_Dis[3 * i_cro_s4 + 0]
    kz   = h_Dis[3 * i_cro_s4 + 1]
    # Bottom fiber y_c (most negative):
    y_bot = y_gp.min()   # ≈ -402.1 mm (below centroid)
    strain_bot = eps0 - y_bot * kz   # micro-strain: multiply by 1e6
    return strain_bot * 1e6  # micro-epsilon


# ------------------------------------------------------------------ #
#  Field measurement station S4: 0.305 m (1 ft) off mid-span          #
#  (Deng & Cai 2009).  The mid-span node carries a diaphragm          #
#  (DIAPH_IDX = [0, 21, 42]); the gauge is offset to avoid that       #
#  stress concentration.  With GL4 the interior IP of the element     #
#  ending at mid-span sits at xi=0.27639 -> 288.8 mm off mid-span     #
#  (closest available IP to 305 mm; off by 16 mm).                    #
# ------------------------------------------------------------------ #
from .section_aashto import z_gp as _z_gp_mon, y_gp as _y_gp_mon

S4m_girder = S4_girder              # girder G4 (middle)
S4m_e      = S4_node_i - 1          # element 20: node20 -> node21 (= mid-span)
S4m_ip     = 1                      # GL4 interior point, xi = 0.27639
S4m_xi     = float(_xi_GL4[S4m_ip])
S4m_offset = (1.0 - S4m_xi) * dx    # ~288.8 mm from mid-span

# cross-section index of this IP inside cro_info
S4m_cro = None
for _i, (_g, _e, _ip, _ni, _nj, _Le, _xi, _wp) in enumerate(cro_info):
    if _g == S4m_girder and _e == S4m_e and _ip == S4m_ip:
        S4m_cro = _i
        break
assert S4m_cro is not None, "S4m monitor cross-section not found in cro_info"

# Bottom-fiber Gauss point: Lobatto patch puts a GP exactly on the section
# bottom face (y_gp.min()); among that bottom row pick the one nearest z=0
# (gauge on bottom flange centre line).  GPU u_trial at this GP is the exact
# converged fibre strain eps0 - y*kz + z*ky -- read directly, no estimate.
_y_min_mon    = _y_gp_mon.min()
_bot_row      = np.where(np.isclose(_y_gp_mon, _y_min_mon))[0]
S4m_gp_bottom = int(_bot_row[np.argmin(np.abs(_z_gp_mon[_bot_row]))])

# Global DOFs for cubic-Hermite vertical-displacement interpolation at S4m_xi:
# (Uy_i, Rz_i, Uy_j, Rz_j) of the monitored element.
_S4m_uy_i = node_dof(S4m_girder, S4m_e,     1)
_S4m_rz_i = node_dof(S4m_girder, S4m_e,     5)
_S4m_uy_j = node_dof(S4m_girder, S4m_e + 1, 1)
_S4m_rz_j = node_dof(S4m_girder, S4m_e + 1, 5)

print(f"[Model] S4 station: girder={S4m_girder} elem={S4m_e} ip={S4m_ip} "
      f"xi={S4m_xi:.5f} -> {S4m_offset:.1f} mm off mid-span  "
      f"cro={S4m_cro}  gp_bottom={S4m_gp_bottom} (y={_y_min_mon:.1f} mm)")


def compute_S4m_disp(U_full):
    """
    Vertical displacement Uy at the 0.305 m station (xi = S4m_xi), via the
    element's cubic-Hermite shape functions.  Consistent with
    section_deform_at_xi (its kz equals d2(Uy)/dx2 of this interpolation),
    so the displacement and the curvature/strain are sampled at one point.

    U_full : (NumDOF,) full displacement vector.
    """
    wi = U_full[_S4m_uy_i]; ti = U_full[_S4m_rz_i]
    wj = U_full[_S4m_uy_j]; tj = U_full[_S4m_rz_j]
    s = S4m_xi; L = dx
    N1 = 1.0 - 3.0*s*s + 2.0*s**3
    N2 = L * (s - 2.0*s*s + s**3)
    N3 = 3.0*s*s - 2.0*s**3
    N4 = L * (-s*s + s**3)
    return N1*wi + N2*ti + N3*wj + N4*tj


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  model_aashto.py self-test")
    print("=" * 60)
    M_free = build_M_free()
    K_init = build_K_init()
    K_init_free = K_init[np.ix_(free_idx, free_idx)].toarray()
    print(f"K_init_free shape: {K_init_free.shape}")
    print(f"K_init_free nnz:   {np.count_nonzero(K_init_free)}")

    # Quick eigenvalue check
    print("Computing first 2 eigenvalues ...")
    from scipy.sparse import diags as sp_diags
    M_sp = sp_diags(M_free, 0, format='csr')
    K_sp = csr_matrix(K_init_free)
    vals, _ = eigsh(K_sp, k=2, M=M_sp, which='LM', sigma=0.0, tol=1e-4)
    vals = np.sort(np.abs(vals))
    # K in N/mm, M in kg  ->  1 N/mm = 1000 kg/s²  ->  ω² = λ * 1000
    w1 = np.sqrt(vals[0] * 1000.0); f1 = w1 / (2 * np.pi)
    w2 = np.sqrt(vals[1] * 1000.0); f2 = w2 / (2 * np.pi)
    print(f"  f1 = {f1:.3f} Hz  (bare AASHTO section, expected ~3-5 Hz)")
    print(f"  f2 = {f2:.3f} Hz")
    print("Self-test done.")
