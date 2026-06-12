import numpy as np
import os
import pycuda.driver as cuda
import scipy
import scipy.io
import pycuda.autoinit
from pycuda.compiler import SourceModule

_HERE    = os.path.dirname(os.path.abspath(__file__))

# ========================== Precision & helpers ==========================
# CPU uses float64 for all computations
# GPU uses float32 for fiber state arrays (performance), float64 for GP-level arrays (accuracy)
REAL_GPU = np.float32

def d_alloc(arr: np.ndarray):
    """Allocate device buffer with float32 size (CPU arrays are float64)."""
    return cuda.mem_alloc(arr.size * np.dtype(REAL_GPU).itemsize)

def gpu_nbytes(host_array: np.ndarray) -> int:
    """Calculate GPU buffer size for a CPU array.
    - float arrays: CPU is float64, GPU is float32 -> use array.size * 4
    - int32 arrays: same on CPU and GPU -> use array.nbytes
    """
    if host_array.dtype == np.int32:
        return host_array.nbytes
    else:
        return host_array.size * np.dtype(REAL_GPU).itemsize

def memset_zero(devptr, host_array: np.ndarray):
    """Zero GPU buffer. Calculates correct GPU size (float32) from CPU array (float64)."""
    cuda.memset_d8(devptr, 0, gpu_nbytes(host_array))

# ========================== Load input data ==============================

# Load pre-sorted fiber parameters from mat file
mat_data = scipy.io.loadmat(os.path.join(_HERE, 'utils', 'fiber_params.mat'))
Ec0_base = float(mat_data['Ec0_base'][0, 0])  # Baseline elastic modulus (MPa)
n_fiber = int(mat_data['n'][0, 0])  # Number of fibers
strain0_pos = mat_data['strain0_pos'].flatten().astype(np.float64)
strain0_neg = mat_data['strain0_neg'].flatten().astype(np.float64)
alpha_pos = mat_data['alpha_pos'].flatten().astype(np.float64)
alpha_neg = mat_data['alpha_neg'].flatten().astype(np.float64)
W_total_pos_base = mat_data['W_total_pos_base'].flatten().astype(np.float64)
W_total_neg_base = mat_data['W_total_neg_base'].flatten().astype(np.float64)
f_peak_pos_base = mat_data['f_peak_pos_base'].flatten().astype(np.float64)
strain_peak_pos = mat_data['strain_peak_pos'].flatten().astype(np.float64)

assert n_fiber <= 1024, "Constant memory only supports up to 1024 fibers"

# Updated seta_group parameters: s_c, s_t, s_friction_pos, s_friction_neg, s_u_pl_pos, s_u_pl_neg
s_c, s_t, s_friction_pos, s_friction_neg, s_u_pl_pos, s_u_pl_neg = 0.8, 0.2, 0.04, 0.08, 0.04, 0.08
p_decay = 0.8   # power decay exponent for upl_min/upl_max plastic strain evolution

# Concrete properties (only core concrete, no cover distinction)
Ec = 3.9e4  # Concrete elastic modulus (MPa)
E0 = Ec / n_fiber
scale_factor = Ec / Ec0_base

# Scale energy and stress parameters for concrete
W_total_pos = W_total_pos_base * scale_factor
W_total_neg = W_total_neg_base * scale_factor
f_peak_pos_scaled = f_peak_pos_base * scale_factor

# ========================== Section geometry (Rectangular) ===============

def generate_rectangular_section_lobatto(b, h, n_ele_b, n_ele_h):
    """
    Generate Gauss-Lobatto integration points for rectangular section
    with shared boundary indices between adjacent sub-elements.

    Unique GP grid: (2*n_ele_h+1) rows x (2*n_ele_b+1) cols.
    Adjacent sub-elements share boundary GP indices, so no redundant
    computation or memory for boundary points.

    Coordinate system: section center as origin, y=height direction, z=width direction

    Args:
        b: section width (mm), z direction
        h: section height (mm), y direction
        n_ele_b: number of elements in width direction
        n_ele_h: number of elements in height direction

    Returns:
        y_gp: y-coordinates of unique integration points ((2*n_ele_h+1)*(2*n_ele_b+1),)
        elem2gp: element to integration point mapping (n_ele, 9)
    """
    ele_h = h / n_ele_h

    n_ele = n_ele_b * n_ele_h
    n_y_unique = 2 * n_ele_h + 1
    n_z_unique = 2 * n_ele_b + 1
    gp_total = n_y_unique * n_z_unique

    y_gp = np.zeros(gp_total, dtype=np.float64)

    # Build gp_grid[iy, iz] = gp_idx and fill y-coordinates.
    # Row iy corresponds to y = -h/2 + iy * (ele_h/2), covering all Lobatto
    # positions including shared boundaries between adjacent sub-elements.
    gp_grid = np.zeros((n_y_unique, n_z_unique), dtype=np.int32)
    gp_idx = 0
    for iy in range(n_y_unique):
        y_pt = -h / 2 + iy * (ele_h / 2)
        for iz in range(n_z_unique):
            y_gp[gp_idx] = y_pt
            gp_grid[iy, iz] = gp_idx
            gp_idx += 1

    # Build elem2gp: element (i_h, i_b) occupies rows [2*i_h .. 2*i_h+2]
    # and cols [2*i_b .. 2*i_b+2] in the shared grid.
    elem2gp = np.zeros((n_ele, 9), dtype=np.int32)
    for i_h in range(n_ele_h):
        for i_b in range(n_ele_b):
            ele_idx = i_h * n_ele_b + i_b
            iy_start = 2 * i_h
            iz_start = 2 * i_b
            cnt = 0
            for ky in range(3):
                for kz in range(3):
                    elem2gp[ele_idx, cnt] = gp_grid[iy_start + ky, iz_start + kz]
                    cnt += 1

    return y_gp, elem2gp


# Rectangular section parameters
b_section = 150.0   # section width (mm)
h_section = 280.0   # section height (mm), y direction
n_ele_h   = 8       # number of sub-elements in height direction

# 1D Gauss-Lobatto integration: height only; width enters as scalar b_section.
# 3-point Lobatto per sub-element, shared boundary points merged.
# Unique y-positions: 2*n_ele_h + 1 = 17
gp_concrete    = 2 * n_ele_h + 1   # = 17
num_core       = gp_concrete
area_small_cir = 0.0

ele_h = h_section / n_ele_h        # sub-element height = 35 mm

# y-coordinates of the 17 unique GPs (shared-boundary 1D grid)
y_concrete = np.array(
    [-h_section / 2.0 + i * (ele_h / 2.0) for i in range(gp_concrete)],
    dtype=np.float64)

# elem2gp_1d[e] = [bottom_idx, mid_idx, top_idx] for each height sub-element
elem2gp_1d = np.array(
    [[2 * e, 2 * e + 1, 2 * e + 2] for e in range(n_ele_h)],
    dtype=np.int32)

# 3-point Lobatto weights on [-1, 1]: [1/3, 4/3, 1/3] (sum = 2)
w_lab_1d = np.array([1.0 / 3.0, 4.0 / 3.0, 1.0 / 3.0], dtype=np.float64)

# Per-GP section integration weights (b_section already folded in):
#   W0: N = integral sigma dA
#   W1: M = integral sigma*(-y) dA
#   W2: EI tangent = integral E_t*(y^2) dA
W0 = np.zeros(gp_concrete, dtype=np.float64)
W1 = np.zeros(gp_concrete, dtype=np.float64)
W2 = np.zeros(gp_concrete, dtype=np.float64)

for e in range(n_ele_h):
    gp_ids = elem2gp_1d[e]
    y_pts  = y_concrete[gp_ids]
    # (ele_h/2) maps Lobatto weights from [-1,1] to physical sub-element length
    W0[gp_ids] += b_section * (ele_h / 2.0) * w_lab_1d
    W1[gp_ids] += b_section * (ele_h / 2.0) * w_lab_1d * (-y_pts)
    W2[gp_ids] += b_section * (ele_h / 2.0) * w_lab_1d * (y_pts ** 2)

# ========================== Prestress tendon parameters ==========================
Ap = np.pi / 4 * 15.0**2       # ≈176.71 mm²
y_tendon = -280.0/2 + 93.0     # = -47mm (measured from section center)
Ep = 205000.0                   # MPa
fy_tendon = 1080.0              # MPa
P0 = 115000.0                   # N
eps0_tendon = P0 / (Ap * Ep)   # ≈0.003174
eps_yield = fy_tendon / Ep      # ≈0.005268


def compute_tendon(VDISP, IDOF, B_ELE, L_ELE, w_ELE, NELE, L_beam,
                   y_tendon, eps0_tendon, Ep, fy_tendon, Ap):
    """
    Compute the state of the unbonded tendon from the current displacement.
    Returns: sigma_tendon, Et_tendon (tangent modulus), eps_total
    """
    delta_eps = 0.0
    for NE in range(NELE):
        N1, N2 = NE, NE + 1
        NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
        FLAG = NCODE > 0
        DISP_NE = np.zeros(6)
        DISP_NE[FLAG] = VDISP[NCODE[FLAG] - 1]
        for ic in range(5):
            B = B_ELE[10*NE + 2*ic : 10*NE + 2*ic + 2]
            strain_sec = B @ DISP_NE  # [eps_axial, kappa]
            eps_at_tendon = strain_sec[0] + strain_sec[1] * (-y_tendon)
            delta_eps += (L_ELE[NE]/2) * w_ELE[ic] * eps_at_tendon
    delta_eps /= L_beam  # average strain increment

    eps_total = eps0_tendon + delta_eps
    if eps_total >= eps_yield:
        sigma = fy_tendon
        Et = 0.0
    elif eps_total <= 0:
        sigma = 0.0
        Et = 0.0
    else:
        sigma = Ep * eps_total
        Et = Ep

    return sigma, Et, eps_total


def compute_tendon_G(IDOF, B_ELE, L_ELE, w_ELE, NELE, L_beam, y_tendon, NDOF):
    """
    Compute the G vector: G[k] = d(eps_avg)/d(VDISP_k)
    """
    G = np.zeros(NDOF, dtype=np.float64)
    for NE in range(NELE):
        N1, N2 = NE, NE + 1
        NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
        FLAG = NCODE > 0
        for ic in range(5):
            B = B_ELE[10*NE + 2*ic : 10*NE + 2*ic + 2]
            g_local = (L_ELE[NE]/2) * w_ELE[ic] * (np.array([1.0, -y_tendon]) @ B) / L_beam
            for i in range(6):
                if FLAG[i]:
                    G[NCODE[i] - 1] += g_local[i]
    return G


# ========================== Beam element =======================

# Simply supported beam parameters
L_beam = 2100.0  # beam length (mm)
NNODE = 22
COORD = np.linspace(0, L_beam, NNODE, dtype=np.float64)  # 22 nodes, 21 elements
NELE = NNODE - 1  # = 21

n_cro = 4 * NELE + 1  # number of cross-sections (5 per element, shared at boundaries)

# Boundary conditions for simply supported beam:
# - Node 1 (x=0): constrain u (axial, prevent rigid body motion) + v (transverse, simple support)
# - Node 22 (x=2100): constrain v (transverse, simple support)
RESTRAINT = 3
NODE_DIR = np.array([[1, 1], [1, 2], [NNODE, 2]])

IDOF = np.zeros((NNODE, 3), dtype=int)
for i in range(RESTRAINT):
    node, direction = NODE_DIR[i]
    IDOF[node - 1, direction - 1] = -1
free_dof = IDOF == 0
IDOF[free_dof] = np.arange(1, np.count_nonzero(free_dof) + 1)
IDOF = IDOF.T
NDOF = np.count_nonzero(IDOF > 0)

B_ELE = np.zeros((10 * NELE, 6), dtype=np.float64)
L_ELE = np.zeros(NELE, dtype=np.float64)
w_ELE = np.array([1/10, 49/90, 32/45, 49/90, 1/10], dtype=np.float64)

for NE in range(NELE):
    N1, N2 = NE, NE + 1
    L_NE = COORD[N2] - COORD[N1]
    L_ELE[NE] = L_NE
    sqrt37 = np.sqrt(3.0 / 7.0)
    xi_list = [0.0, (1.0 - sqrt37) / 2.0, 0.5, (1.0 + sqrt37) / 2.0, 1.0]
    # five GP rows (2x6 each) are filled below
    for i, xi in enumerate(xi_list):
        row = 10 * NE + 2 * i
        B_ELE[row:row + 2, :] = np.array([
            [-1.0/L_NE, 0, 0, 1.0/L_NE, 0, 0],
            [0, (-6.0 + 12.0 * xi)/L_NE**2, (-4.0 + 6.0 * xi)/L_NE,
             0, (6.0 - 12.0 * xi)/L_NE**2, (6.0 * xi - 2.0)/L_NE]
        ], dtype=np.float64)

# ========================== Modal analysis functions ==========================
# Material density for modal analysis
rho_concrete = 2300e-12  # kg/mm^3 (2300 kg/m^3 = 2300e-12 kg/mm^3)

# Section properties for mass matrix
A_section = b_section * h_section  # mm^2
I_section = b_section * h_section**3 / 12  # mm^4

def assemble_consistent_mass_matrix(NELE, NNODE, COORD, IDOF, NDOF, rho, A, I):
    """
    Assemble consistent mass matrix for Euler-Bernoulli beam.
    Each node has 3 DOFs: u (axial), v (transverse), theta (rotation)
    """
    M_global = np.zeros((NDOF, NDOF), dtype=np.float64)

    for NE in range(NELE):
        N1, N2 = NE, NE + 1
        L = COORD[N2] - COORD[N1]

        # Element mass matrix (6x6): [u1, v1, theta1, u2, v2, theta2]
        m_axial = rho * A * L / 6.0 * np.array([
            [2, 1],
            [1, 2]
        ], dtype=np.float64)

        m_bending = rho * A * L / 420.0 * np.array([
            [156,    22*L,    54,    -13*L],
            [22*L,   4*L**2,  13*L,  -3*L**2],
            [54,     13*L,    156,   -22*L],
            [-13*L,  -3*L**2, -22*L, 4*L**2]
        ], dtype=np.float64)

        M_ele = np.zeros((6, 6), dtype=np.float64)
        M_ele[0, 0] = m_axial[0, 0]
        M_ele[0, 3] = m_axial[0, 1]
        M_ele[3, 0] = m_axial[1, 0]
        M_ele[3, 3] = m_axial[1, 1]
        bending_dofs = [1, 2, 4, 5]
        for i, gi in enumerate(bending_dofs):
            for j, gj in enumerate(bending_dofs):
                M_ele[gi, gj] = m_bending[i, j]

        NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
        for a in range(6):
            ia = NCODE[a] - 1
            if ia < 0:
                continue
            for b in range(6):
                ib = NCODE[b] - 1
                if ib < 0:
                    continue
                M_global[ia, ib] += M_ele[a, b]

    return M_global

def assemble_stiffness_from_tangent(Tangent_modulus_cro, NELE, IDOF, NDOF, B_ELE, L_ELE, w_ELE,
                                     Et_tendon=0.0, Ap=0.0, L_beam=0.0, G_tendon=None):
    """
    Assemble global stiffness matrix from GPU-computed section tangent moduli.
    """
    K_global = np.zeros((NDOF, NDOF), dtype=np.float64)

    for NE in range(NELE):
        N1, N2 = NE, NE + 1
        NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
        K_ele = np.zeros((6, 6), dtype=np.float64)

        for ic in range(5):
            idx = (4 * NE + ic) * 2
            B = B_ELE[10 * NE + 2 * ic : 10 * NE + 2 * ic + 2]
            T = Tangent_modulus_cro[idx:idx+2, :]
            K_ele += (L_ELE[NE] / 2.0) * w_ELE[ic] * (B.T @ T @ B)

        for a in range(6):
            ia = NCODE[a] - 1
            if ia < 0:
                continue
            for b in range(6):
                ib = NCODE[b] - 1
                if ib < 0:
                    continue
                K_global[ia, ib] += K_ele[a, b]

    if G_tendon is not None and Et_tendon > 0:
        K_global += Et_tendon * Ap * L_beam * np.outer(G_tendon, G_tendon)

    return K_global

def solve_modal(K, M, n_modes=5):
    """
    Solve generalized eigenvalue problem K*phi = omega^2 * M * phi
    Returns frequencies (Hz) and mode shapes.
    """
    eigenvalues, eigenvectors = scipy.linalg.eigh(K, M)

    valid_idx = eigenvalues > 1e-6
    eigenvalues = eigenvalues[valid_idx]
    eigenvectors = eigenvectors[:, valid_idx]

    omega = np.sqrt(eigenvalues[:n_modes])
    freq = omega / (2 * np.pi)
    modes = eigenvectors[:, :n_modes]

    for i in range(n_modes):
        modes[:, i] /= np.max(np.abs(modes[:, i]))

    return freq, modes

def extract_transverse_displacement(modes, IDOF, NNODE):
    """Extract transverse displacement (v) component from mode shapes."""
    n_modes = modes.shape[1]
    v_modes = np.zeros((NNODE, n_modes))

    for node in range(NNODE):
        v_dof = IDOF[1, node]
        if v_dof > 0:
            v_modes[node, :] = modes[v_dof - 1, :]
        else:
            v_modes[node, :] = 0.0

    return v_modes

# ========================== Concrete state arrays =================

# GPU memory layout: (n_cro, gp_concrete, n_fiber)
shape_fiber = (n_cro, gp_concrete, n_fiber)
shape_gp    = (n_cro, gp_concrete)

F_prev   = np.zeros(shape_fiber, dtype=np.float64)
u_pl     = np.zeros(shape_fiber, dtype=np.float64)
u_pl_max = np.zeros(shape_fiber, dtype=np.float64)
u_pl_min = np.zeros(shape_fiber, dtype=np.float64)
d_c      = np.zeros(shape_fiber, dtype=np.float64)
d_t      = np.zeros(shape_fiber, dtype=np.float64)

# Initialize x_max, x_min: each fiber has different value, but all (cro,gp) share
x_max    = np.broadcast_to(strain0_pos[None, None, :], shape_fiber).copy()
x_min    = np.broadcast_to(strain0_neg[None, None, :], shape_fiber).copy()

# Initialize threshold forces: all use E0 (no cover distinction)
f_thre_max = np.zeros(shape_fiber, dtype=np.float64)
f_thre_min = np.zeros(shape_fiber, dtype=np.float64)
f_thre_max[:, :, :] = E0 * strain0_pos[None, None, :]
f_thre_min[:, :, :] = E0 * strain0_neg[None, None, :]

# Energy state variables (for energy-based damage model)
W_dissipated_pos = np.zeros(shape_fiber, dtype=np.float64)
W_dissipated_neg = np.zeros(shape_fiber, dtype=np.float64)
W_friction_pos   = np.zeros(shape_fiber, dtype=np.float64)
W_friction_neg   = np.zeros(shape_fiber, dtype=np.float64)
W_plastic_pos    = np.zeros(shape_fiber, dtype=np.float64)
W_plastic_neg    = np.zeros(shape_fiber, dtype=np.float64)
energy_direction = np.ones(shape_fiber, dtype=np.int32)  # Initialize to 1 (positive direction)

# Running peak stress (initialize to zero, will be set in first load)
f_peak_pos = np.zeros(shape_fiber, dtype=np.float64)

# Previous elastic state (1=elastic, 0=plastic/friction/failed)
e_state_prev = np.ones(shape_fiber, dtype=np.int32)  # Initialize to 1 (all elastic)

# trial copies (GPU will write here)
F_prev_trial     = F_prev.copy()
u_pl_trial       = u_pl.copy()
u_pl_max_trial   = u_pl_max.copy()
u_pl_min_trial   = u_pl_min.copy()
d_c_trial        = d_c.copy()
d_t_trial        = d_t.copy()
x_max_trial      = x_max.copy()
x_min_trial      = x_min.copy()
f_thre_max_trial = f_thre_max.copy()
f_thre_min_trial = f_thre_min.copy()

# Energy trial copies
W_dissipated_pos_trial = W_dissipated_pos.copy()
W_dissipated_neg_trial = W_dissipated_neg.copy()
W_friction_pos_trial   = W_friction_pos.copy()
W_friction_neg_trial   = W_friction_neg.copy()
W_plastic_pos_trial    = W_plastic_pos.copy()
W_plastic_neg_trial    = W_plastic_neg.copy()
energy_direction_trial = energy_direction.copy()
f_peak_pos_trial       = f_peak_pos.copy()
e_state_prev_trial     = e_state_prev.copy()

u_trial     = np.zeros(shape_gp, dtype=np.float64)  # trial gp strains (host mirror)
u_prev      = np.zeros(shape_gp, dtype=np.float64)   # previous *converged* gp strains (host mirror)
STRESS_con  = np.zeros(shape_gp, dtype=np.float64)
TAN_con     = np.zeros(shape_gp, dtype=np.float64)

Tangent_modulus_cro = np.zeros((n_cro * 2, 2), dtype=np.float64)
RFORCES_cro         = np.zeros(n_cro * 2, dtype=np.float64)

# ========================== Compile & upload constants ===================
with open(os.path.join(_HERE, "fiber_section.cu"), "r", encoding='utf-8') as f:
    cu_src = f.read()
mod = SourceModule(cu_src, no_extern_c=True, options=["-O3"])

# Allocate fiber parameter arrays in device global memory (instead of constant memory)
# This avoids the 64KB constant memory limit when using float64
d_strain0_pos = cuda.mem_alloc(strain0_pos.size * np.dtype(REAL_GPU).itemsize)
d_strain0_neg = cuda.mem_alloc(strain0_neg.size * np.dtype(REAL_GPU).itemsize)
d_alpha_pos = cuda.mem_alloc(alpha_pos.size * np.dtype(REAL_GPU).itemsize)
d_alpha_neg = cuda.mem_alloc(alpha_neg.size * np.dtype(REAL_GPU).itemsize)
d_strain_peak_pos = cuda.mem_alloc(strain_peak_pos.size * np.dtype(REAL_GPU).itemsize)
d_W_total_pos_core = cuda.mem_alloc(W_total_pos.size * np.dtype(REAL_GPU).itemsize)
d_W_total_neg_core = cuda.mem_alloc(W_total_neg.size * np.dtype(REAL_GPU).itemsize)
d_f_peak_pos_core = cuda.mem_alloc(f_peak_pos_scaled.size * np.dtype(REAL_GPU).itemsize)
d_W_total_pos_cover = cuda.mem_alloc(W_total_pos.size * np.dtype(REAL_GPU).itemsize)
d_W_total_neg_cover = cuda.mem_alloc(W_total_neg.size * np.dtype(REAL_GPU).itemsize)
d_f_peak_pos_cover = cuda.mem_alloc(f_peak_pos_scaled.size * np.dtype(REAL_GPU).itemsize)

# Cover shape-param arrays: rectangular section has no cover, reuse core pointers
# (kernel expects 8 cover params: strain0_pos/neg, alpha_pos/neg, strain_peak_pos,
#  W_total_pos/neg, f_peak_pos — the last 3 are already allocated above)
d_strain0_pos_cover    = d_strain0_pos
d_strain0_neg_cover    = d_strain0_neg
d_alpha_pos_cover      = d_alpha_pos
d_alpha_neg_cover      = d_alpha_neg
d_strain_peak_pos_cover = d_strain_peak_pos

# Upload fiber parameters to device global memory
cuda.memcpy_htod(d_strain0_pos, strain0_pos.astype(REAL_GPU))
cuda.memcpy_htod(d_strain0_neg, strain0_neg.astype(REAL_GPU))
cuda.memcpy_htod(d_alpha_pos, alpha_pos.astype(REAL_GPU))
cuda.memcpy_htod(d_alpha_neg, alpha_neg.astype(REAL_GPU))
cuda.memcpy_htod(d_strain_peak_pos, strain_peak_pos.astype(REAL_GPU))
cuda.memcpy_htod(d_W_total_pos_core, W_total_pos.astype(REAL_GPU))
cuda.memcpy_htod(d_W_total_neg_core, W_total_neg.astype(REAL_GPU))
cuda.memcpy_htod(d_f_peak_pos_core, f_peak_pos_scaled.astype(REAL_GPU))
cuda.memcpy_htod(d_W_total_pos_cover, W_total_pos.astype(REAL_GPU))  # Same as core
cuda.memcpy_htod(d_W_total_neg_cover, W_total_neg.astype(REAL_GPU))  # Same as core
cuda.memcpy_htod(d_f_peak_pos_cover, f_peak_pos_scaled.astype(REAL_GPU))  # Same as core

# Upload scalar constants to __constant__ memory (float32 for fiber computation)
cuda.memcpy_htod(mod.get_global("c_E0")[0],             np.float32(E0))
cuda.memcpy_htod(mod.get_global("c_E0_cover")[0],       np.float32(E0))   # same as E0 (rectangular: no cover distinction)
cuda.memcpy_htod(mod.get_global("c_s_c")[0],            np.float32(s_c))
cuda.memcpy_htod(mod.get_global("c_s_t")[0],            np.float32(s_t))
cuda.memcpy_htod(mod.get_global("c_s_friction_pos")[0], np.float32(s_friction_pos))
cuda.memcpy_htod(mod.get_global("c_s_friction_neg")[0], np.float32(s_friction_neg))
cuda.memcpy_htod(mod.get_global("c_s_u_pl_pos")[0],     np.float32(s_u_pl_pos))
cuda.memcpy_htod(mod.get_global("c_s_u_pl_neg")[0],     np.float32(s_u_pl_neg))
cuda.memcpy_htod(mod.get_global("c_p_decay")[0],        np.float32(p_decay))

print("Fiber params uploaded to global memory; scalar constants to constant memory.")

# ========================== Allocate device buffers ======================
d_F_prev         = d_alloc(F_prev)
d_u_pl           = d_alloc(u_pl)
d_u_pl_min       = d_alloc(u_pl_min)
d_u_pl_max       = d_alloc(u_pl_max)
d_x_max          = d_alloc(x_max)
d_x_min          = d_alloc(x_min)
d_d_c            = d_alloc(d_c)
d_d_t            = d_alloc(d_t)
d_f_thre_max     = d_alloc(f_thre_max)
d_f_thre_min     = d_alloc(f_thre_min)

d_F_prev_trial     = d_alloc(F_prev_trial)
d_u_pl_trial       = d_alloc(u_pl_trial)
d_u_pl_min_trial   = d_alloc(u_pl_min_trial)
d_u_pl_max_trial   = d_alloc(u_pl_max_trial)
d_x_max_trial      = d_alloc(x_max_trial)
d_x_min_trial      = d_alloc(x_min_trial)
d_d_c_trial        = d_alloc(d_c_trial)
d_d_t_trial        = d_alloc(d_t_trial)
d_f_thre_max_trial = d_alloc(f_thre_max_trial)
d_f_thre_min_trial = d_alloc(f_thre_min_trial)

# Energy state device buffers
d_W_dissipated_pos = d_alloc(W_dissipated_pos)
d_W_dissipated_neg = d_alloc(W_dissipated_neg)
d_W_friction_pos   = d_alloc(W_friction_pos)
d_W_friction_neg   = d_alloc(W_friction_neg)
d_W_plastic_pos    = d_alloc(W_plastic_pos)
d_W_plastic_neg    = d_alloc(W_plastic_neg)
d_energy_direction = d_alloc(energy_direction)
d_f_peak_pos       = d_alloc(f_peak_pos)
d_e_state_prev     = d_alloc(e_state_prev)

# Energy trial device buffers
d_W_dissipated_pos_trial = d_alloc(W_dissipated_pos_trial)
d_W_dissipated_neg_trial = d_alloc(W_dissipated_neg_trial)
d_W_friction_pos_trial   = d_alloc(W_friction_pos_trial)
d_W_friction_neg_trial   = d_alloc(W_friction_neg_trial)
d_W_plastic_pos_trial    = d_alloc(W_plastic_pos_trial)
d_W_plastic_neg_trial    = d_alloc(W_plastic_neg_trial)
d_energy_direction_trial = d_alloc(energy_direction_trial)
d_f_peak_pos_trial       = d_alloc(f_peak_pos_trial)
d_e_state_prev_trial     = d_alloc(e_state_prev_trial)

# GP-level arrays: float64 (GP strain computation and accumulation are float64)
d_u_trial    = cuda.mem_alloc(u_trial.nbytes)     # float64
d_u_prev     = cuda.mem_alloc(u_prev.nbytes)      # float64
d_STRESS_con = cuda.mem_alloc(STRESS_con.nbytes)  # float64
d_TAN_con    = cuda.mem_alloc(TAN_con.nbytes)     # float64

# Allocate output arrays with double precision (kernel outputs double)
d_Tangent_modulus_cro = cuda.mem_alloc(Tangent_modulus_cro.nbytes)  # float64
d_RFORCES_cro         = cuda.mem_alloc(RFORCES_cro.nbytes)          # float64

# y_concrete: float64 for accurate GP strain computation
d_y_concrete = cuda.mem_alloc(y_concrete.nbytes)  # float64
cuda.memcpy_htod(d_y_concrete, y_concrete)         # no conversion, keep float64

# Allocate weights with double precision (preserve symmetry: sum(W1)≈0)
d_W0 = cuda.mem_alloc(W0.nbytes)  # float64
d_W1 = cuda.mem_alloc(W1.nbytes)  # float64
d_W2 = cuda.mem_alloc(W2.nbytes)  # float64
cuda.memcpy_htod(d_W0, W0)  # No conversion, keep float64
cuda.memcpy_htod(d_W1, W1)
cuda.memcpy_htod(d_W2, W2)


# zero-fill fiber state device buffers (float32)
for dev, host in [
    (d_F_prev, F_prev), (d_u_pl, u_pl), (d_u_pl_min, u_pl_min), (d_u_pl_max, u_pl_max),
    (d_d_c, d_c), (d_d_t, d_t),
    (d_F_prev_trial, F_prev_trial), (d_u_pl_trial, u_pl_trial),
    (d_u_pl_min_trial, u_pl_min_trial), (d_u_pl_max_trial, u_pl_max_trial),
    (d_d_c_trial, d_c_trial), (d_d_t_trial, d_t_trial),
]:
    memset_zero(dev, host)

# Zero-fill GP-level float64 arrays (use full nbytes, not float32 size)
cuda.memset_d8(d_u_trial,    0, u_trial.nbytes)
cuda.memset_d8(d_u_prev,     0, u_prev.nbytes)
cuda.memset_d8(d_STRESS_con, 0, STRESS_con.nbytes)
cuda.memset_d8(d_TAN_con,    0, TAN_con.nbytes)

# Zero-fill output arrays (float64)
cuda.memset_d8(d_Tangent_modulus_cro, 0, Tangent_modulus_cro.nbytes)
cuda.memset_d8(d_RFORCES_cro, 0, RFORCES_cro.nbytes)

# copy non-zero initial arrays (Host → Device)
cuda.memcpy_htod(d_x_max,            x_max.astype(REAL_GPU))
cuda.memcpy_htod(d_x_min,            x_min.astype(REAL_GPU))
cuda.memcpy_htod(d_x_max_trial,      x_max_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_x_min_trial,      x_min_trial.astype(REAL_GPU))

cuda.memcpy_htod(d_f_thre_max,       f_thre_max.astype(REAL_GPU))
cuda.memcpy_htod(d_f_thre_min,       f_thre_min.astype(REAL_GPU))
cuda.memcpy_htod(d_f_thre_max_trial, f_thre_max_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_f_thre_min_trial, f_thre_min_trial.astype(REAL_GPU))

# Upload energy state variables (all start at zero except energy_direction and e_state_prev)
cuda.memcpy_htod(d_W_dissipated_pos, W_dissipated_pos.astype(REAL_GPU))
cuda.memcpy_htod(d_W_dissipated_neg, W_dissipated_neg.astype(REAL_GPU))
cuda.memcpy_htod(d_W_friction_pos,   W_friction_pos.astype(REAL_GPU))
cuda.memcpy_htod(d_W_friction_neg,   W_friction_neg.astype(REAL_GPU))
cuda.memcpy_htod(d_W_plastic_pos,    W_plastic_pos.astype(REAL_GPU))
cuda.memcpy_htod(d_W_plastic_neg,    W_plastic_neg.astype(REAL_GPU))
cuda.memcpy_htod(d_energy_direction, energy_direction)  # int32, all 1s initially
cuda.memcpy_htod(d_f_peak_pos,       f_peak_pos.astype(REAL_GPU))

# Upload e_state_prev (all 1s initially - all fibers start in elastic state)
cuda.memcpy_htod(d_e_state_prev,       e_state_prev)  # int32, all 1s

# Upload trial copies (same as committed initially)
cuda.memcpy_htod(d_W_dissipated_pos_trial, W_dissipated_pos_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_W_dissipated_neg_trial, W_dissipated_neg_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_W_friction_pos_trial,   W_friction_pos_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_W_friction_neg_trial,   W_friction_neg_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_W_plastic_pos_trial,    W_plastic_pos_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_W_plastic_neg_trial,    W_plastic_neg_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_energy_direction_trial, energy_direction_trial)  # int32
cuda.memcpy_htod(d_f_peak_pos_trial,       f_peak_pos_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_e_state_prev_trial,     e_state_prev_trial)  # int32

print("GPU global memory arrays allocated and initialized.")

# ========================== Prepare kernels & stream =====================
k_update = mod.get_function("concrete_gp_update_kernel")
k_integ  = mod.get_function("section_integrate_kernel")

# Device buffer for Dis_cro (2*n_cro)
Dis_cro = np.zeros(2 * n_cro, dtype=np.float64)
d_Dis_cro = cuda.mem_alloc(Dis_cro.nbytes)

stream = cuda.Stream()
cuda.memcpy_htod_async(d_Dis_cro, Dis_cro, stream)

block_size = 256
grid_update = (int(n_cro), int(gp_concrete), 1)
grid_integ  = (int(n_cro), 1, 1)
block       = (block_size, 1, 1)

# ========================== One warm-up kernel run =======================
k_update(
    d_Dis_cro,
    d_y_concrete,
    # Fiber states (committed, READ-ONLY)
    d_F_prev, d_u_pl, d_u_pl_min, d_u_pl_max,
    d_d_c, d_d_t, d_x_max, d_x_min,
    d_f_thre_max, d_f_thre_min,
    # Energy states (committed, READ-ONLY)
    d_W_dissipated_pos, d_W_dissipated_neg,
    d_W_friction_pos, d_W_friction_neg,
    d_W_plastic_pos, d_W_plastic_neg,
    d_energy_direction, d_f_peak_pos,
    d_e_state_prev,
    # Fiber trial states (WRITE-ONLY)
    d_F_prev_trial, d_u_pl_trial, d_u_pl_min_trial, d_u_pl_max_trial,
    d_d_c_trial, d_d_t_trial, d_x_max_trial, d_x_min_trial,
    d_f_thre_max_trial, d_f_thre_min_trial,
    # Energy trial states (WRITE-ONLY)
    d_W_dissipated_pos_trial, d_W_dissipated_neg_trial,
    d_W_friction_pos_trial, d_W_friction_neg_trial,
    d_W_plastic_pos_trial, d_W_plastic_neg_trial,
    d_energy_direction_trial, d_f_peak_pos_trial,
    d_e_state_prev_trial,
    # GP-major outputs
    d_u_trial, d_u_prev, d_STRESS_con, d_TAN_con,
    # Fiber parameter arrays (global memory)
    d_strain0_pos, d_strain0_neg, d_alpha_pos, d_alpha_neg, d_strain_peak_pos,
    d_W_total_pos_core, d_W_total_neg_core, d_f_peak_pos_core,
    d_strain0_pos_cover, d_strain0_neg_cover, d_alpha_pos_cover, d_alpha_neg_cover, d_strain_peak_pos_cover,
    d_W_total_pos_cover, d_W_total_neg_cover, d_f_peak_pos_cover,
    # Sizes
    np.int32(n_fiber), np.int32(gp_concrete), np.int32(n_cro), np.int32(num_core),
    block=block, grid=grid_update, stream=stream
)

k_integ(
    d_STRESS_con, d_TAN_con,
    d_RFORCES_cro, d_Tangent_modulus_cro,
    d_W0, d_W1, d_W2,
    np.int32(gp_concrete), np.int32(n_cro),
    np.float64(area_small_cir),
    block=block, grid=grid_integ, stream=stream
)

# first warm-up sync & assembly
stream.synchronize()
# Receive GPU results directly in float64 (no type conversion needed)
cuda.memcpy_dtoh(RFORCES_cro, d_RFORCES_cro)
cuda.memcpy_dtoh(Tangent_modulus_cro, d_Tangent_modulus_cro)

# === ST_STRUT Assembly (float64) ===
ST_STRUT = np.zeros((NDOF, NDOF), dtype=np.float64)

for NE in range(NELE):
    N1, N2 = NE, NE + 1
    NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))  # 6 DOFs
    FLAG  = NCODE > 0
    ST_ELE_local = np.zeros((6, 6), dtype=np.float64)

    for ic in range(5):
        idx = (4 * NE + ic) * 2
        B   = B_ELE[10 * NE + 2*ic : 10 * NE + 2*ic + 2]
        T   = Tangent_modulus_cro[idx:idx+2, :]
        ST_ELE_local += (L_ELE[NE] / 2.0) * w_ELE[ic] * (B.T @ T @ B)

    for a in range(6):
        ia = NCODE[a] - 1
        if ia < 0: continue
        for b in range(6):
            ib = NCODE[b] - 1
            if ib < 0: continue
            ST_STRUT[ia, ib] += ST_ELE_local[a, b]

def update_material_state_from_trial():
    """
    Commit: copy trial → committed for concrete, recompute u_prev from current Dis_cro.
    """
    # concrete: device-to-device copies (fiber states)
    cuda.memcpy_dtod(d_F_prev,        d_F_prev_trial,        gpu_nbytes(F_prev))
    cuda.memcpy_dtod(d_u_pl,          d_u_pl_trial,          gpu_nbytes(u_pl))
    cuda.memcpy_dtod(d_d_c,           d_d_c_trial,           gpu_nbytes(d_c))
    cuda.memcpy_dtod(d_d_t,           d_d_t_trial,           gpu_nbytes(d_t))
    cuda.memcpy_dtod(d_x_max,         d_x_max_trial,         gpu_nbytes(x_max))
    cuda.memcpy_dtod(d_x_min,         d_x_min_trial,         gpu_nbytes(x_min))
    cuda.memcpy_dtod(d_f_thre_max,    d_f_thre_max_trial,    gpu_nbytes(f_thre_max))
    cuda.memcpy_dtod(d_f_thre_min,    d_f_thre_min_trial,    gpu_nbytes(f_thre_min))
    cuda.memcpy_dtod(d_u_pl_max,      d_u_pl_max_trial,      gpu_nbytes(u_pl_max))
    cuda.memcpy_dtod(d_u_pl_min,      d_u_pl_min_trial,      gpu_nbytes(u_pl_min))
    cuda.memcpy_dtod(d_u_prev,        d_u_trial,             u_prev.nbytes)  # float64 size

    # concrete: device-to-device copies (energy states)
    cuda.memcpy_dtod(d_W_dissipated_pos, d_W_dissipated_pos_trial, gpu_nbytes(W_dissipated_pos))
    cuda.memcpy_dtod(d_W_dissipated_neg, d_W_dissipated_neg_trial, gpu_nbytes(W_dissipated_neg))
    cuda.memcpy_dtod(d_W_friction_pos,   d_W_friction_pos_trial,   gpu_nbytes(W_friction_pos))
    cuda.memcpy_dtod(d_W_friction_neg,   d_W_friction_neg_trial,   gpu_nbytes(W_friction_neg))
    cuda.memcpy_dtod(d_W_plastic_pos,    d_W_plastic_pos_trial,    gpu_nbytes(W_plastic_pos))
    cuda.memcpy_dtod(d_W_plastic_neg,    d_W_plastic_neg_trial,    gpu_nbytes(W_plastic_neg))
    cuda.memcpy_dtod(d_energy_direction, d_energy_direction_trial, gpu_nbytes(energy_direction))
    cuda.memcpy_dtod(d_f_peak_pos,       d_f_peak_pos_trial,       gpu_nbytes(f_peak_pos))
    cuda.memcpy_dtod(d_e_state_prev,     d_e_state_prev_trial,     gpu_nbytes(e_state_prev))


update_material_state_from_trial()

# Precompute tendon G vector
G_tendon = compute_tendon_G(IDOF, B_ELE, L_ELE, w_ELE, NELE, L_beam, y_tendon, NDOF)

# Add initial tendon stiffness to ST_STRUT (displacement=0, tendon elastic, Et=Ep)
ST_STRUT += Ep * Ap * L_beam * np.outer(G_tendon, G_tendon)

# Early initialization for prestress step
VDISP = np.zeros((NDOF,), dtype=np.float64)
max_iterations = 100
residual_tolerance = 1e-4

# Load point (needed for prestress reporting)
load_node = 15
load_dir = 2
w = IDOF[load_dir - 1, load_node - 1]  # DOF index for load point

# ========================== Prestress equilibrium step ==========================
print("\n=== Prestress equilibrium step ===")
all_dofs = list(range(NDOF))

for ps_iteration in range(max_iterations):
    Dis_cro = np.zeros((2 * n_cro,), dtype=np.float64)
    for NE in range(NELE):
        N1, N2 = NE, NE + 1
        NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
        FLAG = NCODE > 0
        DISP_NE = np.zeros(6, dtype=np.float64)
        DISP_NE[FLAG] = VDISP[NCODE[FLAG] - 1]
        STRAIN_ELE = B_ELE[10 * NE : 10 * NE + 10] @ DISP_NE
        Dis_cro[8 * NE : 8 * NE + 8] = STRAIN_ELE[:8]
    Dis_cro[-2:] = STRAIN_ELE[8:10]

    cuda.memcpy_htod_async(d_Dis_cro, Dis_cro, stream)

    k_update(
        d_Dis_cro, d_y_concrete,
        d_F_prev, d_u_pl, d_u_pl_min, d_u_pl_max,
        d_d_c, d_d_t, d_x_max, d_x_min,
        d_f_thre_max, d_f_thre_min,
        d_W_dissipated_pos, d_W_dissipated_neg,
        d_W_friction_pos, d_W_friction_neg,
        d_W_plastic_pos, d_W_plastic_neg,
        d_energy_direction, d_f_peak_pos,
        d_e_state_prev,
        d_F_prev_trial, d_u_pl_trial, d_u_pl_min_trial, d_u_pl_max_trial,
        d_d_c_trial, d_d_t_trial, d_x_max_trial, d_x_min_trial,
        d_f_thre_max_trial, d_f_thre_min_trial,
        d_W_dissipated_pos_trial, d_W_dissipated_neg_trial,
        d_W_friction_pos_trial, d_W_friction_neg_trial,
        d_W_plastic_pos_trial, d_W_plastic_neg_trial,
        d_energy_direction_trial, d_f_peak_pos_trial,
        d_e_state_prev_trial,
        d_u_trial, d_u_prev, d_STRESS_con, d_TAN_con,
        # Fiber parameter arrays (global memory)
        d_strain0_pos, d_strain0_neg, d_alpha_pos, d_alpha_neg, d_strain_peak_pos,
        d_W_total_pos_core, d_W_total_neg_core, d_f_peak_pos_core,
        d_strain0_pos_cover, d_strain0_neg_cover, d_alpha_pos_cover, d_alpha_neg_cover, d_strain_peak_pos_cover,
        d_W_total_pos_cover, d_W_total_neg_cover, d_f_peak_pos_cover,
        np.int32(n_fiber), np.int32(gp_concrete), np.int32(n_cro), np.int32(num_core),
        block=block, grid=grid_update, stream=stream
    )

    k_integ(
        d_STRESS_con, d_TAN_con,
        d_RFORCES_cro, d_Tangent_modulus_cro,
        d_W0, d_W1, d_W2,
        np.int32(gp_concrete), np.int32(n_cro),
        np.float64(area_small_cir),
        block=block, grid=grid_integ, stream=stream
    )

    # Compute tendon state (CPU, overlaps GPU execution)
    sigma_t, Et_t, eps_t = compute_tendon(
        VDISP, IDOF, B_ELE, L_ELE, w_ELE, NELE, L_beam,
        y_tendon, eps0_tendon, Ep, fy_tendon, Ap)

    stream.synchronize()
    cuda.memcpy_dtoh(RFORCES_cro, d_RFORCES_cro)
    cuda.memcpy_dtoh(Tangent_modulus_cro, d_Tangent_modulus_cro)

    # Assemble global system
    ST_STRUT = np.zeros((NDOF, NDOF), dtype=np.float64)
    ITE_RFORCES = np.zeros((NDOF,), dtype=np.float64)

    for NE in range(NELE):
        N1, N2 = NE, NE + 1
        NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
        FLAG = NCODE > 0
        ST_ELE_local = np.zeros((6, 6), dtype=np.float64)
        ITE_RFORCES_ELE = np.zeros(6, dtype=np.float64)

        for ic in range(5):
            idx = (4 * NE + ic) * 2
            B = B_ELE[10 * NE + 2 * ic : 10 * NE + 2 * ic + 2]
            T = Tangent_modulus_cro[idx:idx+2, :]
            RF = RFORCES_cro[idx:idx+2]
            ST_ELE_local += (L_ELE[NE] / 2.0) * w_ELE[ic] * (B.T @ T @ B)
            ITE_RFORCES_ELE += (L_ELE[NE] / 2.0) * w_ELE[ic] * (B.T @ RF)
            # Tendon internal force contribution
            RF_tendon = np.array([sigma_t * Ap, -sigma_t * Ap * y_tendon])
            ITE_RFORCES_ELE += (L_ELE[NE] / 2.0) * w_ELE[ic] * (B.T @ RF_tendon)

        for i in range(6):
            if not FLAG[i]: continue
            for j in range(6):
                if not FLAG[j]: continue
                ST_STRUT[NCODE[i]-1, NCODE[j]-1] += ST_ELE_local[i, j]
            ITE_RFORCES[NCODE[i]-1] += ITE_RFORCES_ELE[i]

    # Tendon stiffness contribution
    ST_STRUT += Et_t * Ap * L_beam * np.outer(G_tendon, G_tendon)

    # Prestress: no external load, residual = -internal forces
    res_all = -ITE_RFORCES[all_dofs]
    res_abs = np.linalg.norm(res_all)

    print(f"  Iter {ps_iteration+1:3d}  |  residual = {res_abs:.6e}  |  tendon_stress = {sigma_t:.1f} MPa")

    # Converge if absolute residual < 1 N  OR  relative residual < 1e-6 (w.r.t. prestress force)
    res_ref_ps = max(abs(sigma_t * Ap), 1.0)
    if res_abs < 1.0 or res_abs / res_ref_ps < 1e-6:
        print(f"  >> Prestress equilibrium converged at iteration {ps_iteration+1}")
        break

    K_all = ST_STRUT[np.ix_(all_dofs, all_dofs)]
    delta_all = np.linalg.solve(K_all, res_all)
    for i, dof in enumerate(all_dofs):
        VDISP[dof] += delta_all[i]
else:
    print(f"  >> WARNING: prestress equilibrium not converged after {max_iterations} iterations")

# Commit prestress state
update_material_state_from_trial()
VDISP_prestress = VDISP.copy()
print(f"  >> Prestress done. Tendon force = {sigma_t * Ap:.1f} N, mid-span disp = {VDISP[w-1]:.4f} mm")

# === Baseline perturbation: apply tiny load (-200 N = 1% of P_min) to get ===
# === true elastic tangent. Material state is NOT committed afterwards.      ===
P_tiny = -200.0   # Small downward perturbation for baseline tangent
NLOADS_tiny = np.zeros(NDOF, dtype=np.float64)
NLOADS_tiny[w - 1] = P_tiny
print(f"\n=== Baseline perturbation (P_tiny = {P_tiny:.1f} N) ===")

for tiny_iter in range(max_iterations):
    # 1) Form Dis_cro from VDISP
    Dis_cro = np.zeros((2 * n_cro,), dtype=np.float64)
    for NE in range(NELE):
        N1, N2 = NE, NE + 1
        NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
        FLAG = NCODE > 0
        DISP_NE = np.zeros(6, dtype=np.float64)
        DISP_NE[FLAG] = VDISP[NCODE[FLAG] - 1]
        STRAIN_ELE = B_ELE[10 * NE : 10 * NE + 10] @ DISP_NE
        Dis_cro[8 * NE : 8 * NE + 8] = STRAIN_ELE[:8]
    Dis_cro[-2:] = STRAIN_ELE[8:10]

    # 2) Copy Dis_cro to GPU
    cuda.memcpy_htod_async(d_Dis_cro, Dis_cro, stream)

    # 3) GPU concrete update + integration
    k_update(
        d_Dis_cro,
        d_y_concrete,
        d_F_prev, d_u_pl, d_u_pl_min, d_u_pl_max,
        d_d_c, d_d_t, d_x_max, d_x_min,
        d_f_thre_max, d_f_thre_min,
        d_W_dissipated_pos, d_W_dissipated_neg,
        d_W_friction_pos, d_W_friction_neg,
        d_W_plastic_pos, d_W_plastic_neg,
        d_energy_direction, d_f_peak_pos,
        d_e_state_prev,
        d_F_prev_trial, d_u_pl_trial, d_u_pl_min_trial, d_u_pl_max_trial,
        d_d_c_trial, d_d_t_trial, d_x_max_trial, d_x_min_trial,
        d_f_thre_max_trial, d_f_thre_min_trial,
        d_W_dissipated_pos_trial, d_W_dissipated_neg_trial,
        d_W_friction_pos_trial, d_W_friction_neg_trial,
        d_W_plastic_pos_trial, d_W_plastic_neg_trial,
        d_energy_direction_trial, d_f_peak_pos_trial,
        d_e_state_prev_trial,
        d_u_trial, d_u_prev, d_STRESS_con, d_TAN_con,
        d_strain0_pos, d_strain0_neg, d_alpha_pos, d_alpha_neg, d_strain_peak_pos,
        d_W_total_pos_core, d_W_total_neg_core, d_f_peak_pos_core,
        d_strain0_pos_cover, d_strain0_neg_cover, d_alpha_pos_cover, d_alpha_neg_cover, d_strain_peak_pos_cover,
        d_W_total_pos_cover, d_W_total_neg_cover, d_f_peak_pos_cover,
        np.int32(n_fiber), np.int32(gp_concrete), np.int32(n_cro), np.int32(num_core),
        block=block, grid=grid_update, stream=stream
    )
    k_integ(
        d_STRESS_con, d_TAN_con,
        d_RFORCES_cro, d_Tangent_modulus_cro,
        d_W0, d_W1, d_W2,
        np.int32(gp_concrete), np.int32(n_cro),
        np.float64(area_small_cir),
        block=block, grid=grid_integ, stream=stream
    )

    # 4) Compute tendon state (CPU, overlaps GPU execution)
    sigma_t, Et_t, eps_t = compute_tendon(
        VDISP, IDOF, B_ELE, L_ELE, w_ELE, NELE, L_beam,
        y_tendon, eps0_tendon, Ep, fy_tendon, Ap)

    # 5) Sync GPU and download
    stream.synchronize()
    cuda.memcpy_dtoh(RFORCES_cro, d_RFORCES_cro)
    cuda.memcpy_dtoh(Tangent_modulus_cro, d_Tangent_modulus_cro)

    # 6) Assemble global system
    ST_STRUT = np.zeros((NDOF, NDOF), dtype=np.float64)
    ITE_RFORCES = np.zeros((NDOF,), dtype=np.float64)
    for NE in range(NELE):
        N1, N2 = NE, NE + 1
        NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
        FLAG = NCODE > 0
        ST_ELE_local = np.zeros((6, 6), dtype=np.float64)
        ITE_RFORCES_ELE = np.zeros(6, dtype=np.float64)
        for ic in range(5):
            idx = (4 * NE + ic) * 2
            B = B_ELE[10 * NE + 2 * ic : 10 * NE + 2 * ic + 2]
            T = Tangent_modulus_cro[idx:idx+2, :]
            RF = RFORCES_cro[idx:idx+2]
            ST_ELE_local += (L_ELE[NE] / 2.0) * w_ELE[ic] * (B.T @ T @ B)
            ITE_RFORCES_ELE += (L_ELE[NE] / 2.0) * w_ELE[ic] * (B.T @ RF)
            RF_tendon = np.array([sigma_t * Ap, -sigma_t * Ap * y_tendon])
            ITE_RFORCES_ELE += (L_ELE[NE] / 2.0) * w_ELE[ic] * (B.T @ RF_tendon)
        for i in range(6):
            if not FLAG[i]: continue
            for j in range(6):
                if not FLAG[j]: continue
                ST_STRUT[NCODE[i]-1, NCODE[j]-1] += ST_ELE_local[i, j]
            ITE_RFORCES[NCODE[i]-1] += ITE_RFORCES_ELE[i]
    ST_STRUT += Et_t * Ap * L_beam * np.outer(G_tendon, G_tendon)

    # 7) Check convergence (relative to P_tiny magnitude)
    res_tiny = NLOADS_tiny - ITE_RFORCES
    res_abs_tiny = np.linalg.norm(res_tiny)
    res_norm_tiny = res_abs_tiny / max(abs(P_tiny), 1.0)
    if res_norm_tiny < residual_tolerance or res_abs_tiny < 1.0:
        print(f"  >> Tiny-load N-R converged at iteration {tiny_iter+1}, "
              f"res = {res_abs_tiny:.4e}, mid-span disp = {VDISP[w-1]:.4f} mm")
        break

    # 8) Newton update
    delta_tiny = np.linalg.solve(ST_STRUT, res_tiny)
    VDISP += delta_tiny
else:
    print(f"  >> WARNING: tiny-load N-R not converged after {max_iterations} iterations, res_norm = {res_norm_tiny:.6e}")

# Tangent_modulus_cro now reflects tiny-load perturbed state (elastic unloading tangent).
# Material state is NOT committed; trial states are overwritten each iteration of cyclic loop.
# Reset VDISP to prestress equilibrium so cyclic loading starts from the correct base.
VDISP = VDISP_prestress.copy()
print(f"  VDISP reset to prestress equilibrium. Tangent retained for baseline modal analysis.")

# ========================== Modal analysis: Mass matrix and baseline =======
print("\n=== Modal analysis setup ===")

# Assemble consistent mass matrix
M_global = assemble_consistent_mass_matrix(NELE, NNODE, COORD, IDOF, NDOF, rho_concrete, A_section, I_section)
print(f"  Mass matrix assembled: {NDOF}x{NDOF}")

# Calculate baseline frequencies from tiny-load perturbed tangent
K_prestress = assemble_stiffness_from_tangent(Tangent_modulus_cro, NELE, IDOF, NDOF, B_ELE, L_ELE, w_ELE,
                                               Et_tendon=Et_t, Ap=Ap, L_beam=L_beam, G_tendon=G_tendon)
freq_baseline, modes_baseline = solve_modal(K_prestress, M_global, n_modes=5)
v_modes_baseline = extract_transverse_displacement(modes_baseline, IDOF, NNODE)

print(f"  Baseline frequencies (Hz): {freq_baseline}")

# ========================== Loading parameters =============================
P_min_fatigue = 0.0        # Fatigue cycle lower bound (N)
P_max_fatigue = -36000.0   # Fatigue cycle upper bound (N)
n_ramp_steps = 10          # Steps for initial ramp: 0 -> P_min_fatigue
n_cycles = 100             # Number of fatigue cycles
n_steps_per_half_cycle = 20  # Steps per half cycle

# Stage 1: ramp 0 -> P_min_fatigue
load_history = []
for i in range(n_ramp_steps):
    load_history.append(P_min_fatigue * (i + 1) / n_ramp_steps)

# Stage 2: fatigue cycles P_min_fatigue -> P_max_fatigue -> P_min_fatigue
for cycle in range(n_cycles):
    # Loading phase: P_min -> P_max
    for i in range(n_steps_per_half_cycle):
        load_history.append(P_min_fatigue + (P_max_fatigue - P_min_fatigue) * (i + 1) / n_steps_per_half_cycle)
    # Unloading phase: P_max -> P_min
    for i in range(n_steps_per_half_cycle):
        load_history.append(P_max_fatigue + (P_min_fatigue - P_max_fatigue) * (i + 1) / n_steps_per_half_cycle)

n_total_steps = len(load_history)
print(f"Total loading steps: {n_total_steps} (ramp: {n_ramp_steps}, cycles: {n_cycles}x{2*n_steps_per_half_cycle})")

# ========================== Data recording arrays =========================
F_history = np.zeros(n_total_steps + 1, dtype=np.float64)
v_history = np.zeros(n_total_steps + 1, dtype=np.float64)
P_tendon_history = np.zeros(n_total_steps + 1, dtype=np.float64)
eps_top_history = np.zeros(n_total_steps + 1, dtype=np.float64)
stress_top_history = np.zeros(n_total_steps + 1, dtype=np.float64)
eps_bot_history = np.zeros(n_total_steps + 1, dtype=np.float64)
stress_bot_history = np.zeros(n_total_steps + 1, dtype=np.float64)

# Cross-section index at x=1400mm (load point)
# n_cro = 4*21+1 = 85, x=1400mm is at element 14 (0-based) start -> cro = 4*14 = 56
cro_load = 56

# Integration point indices for edges (1D shared-boundary height grid)
# - Bottom edge (y=-h/2): gp_idx = 0
# - Top edge    (y=+h/2): gp_idx = 2*n_ele_h
gp_bot = 0              # bottom GP index (y = -h/2)
gp_top = 2 * n_ele_h   # top    GP index (y = +h/2), = 16

# Edge y-coordinates
y_top = h_section / 2.0   # +140 mm
y_bot = -h_section / 2.0  # -140 mm

# Verify GP indices correspond to correct y-coordinates
print(f"Verification: gp_bot={gp_bot}, y_concrete[gp_bot]={y_concrete[gp_bot]:.2f} mm (expected {y_bot:.2f} mm)")
print(f"Verification: gp_top={gp_top}, y_concrete[gp_top]={y_concrete[gp_top]:.2f} mm (expected {y_top:.2f} mm)")

# Initial state (step 0): prestress state
F_history[0] = 0.0
v_history[0] = VDISP[w - 1]
P_tendon_history[0] = sigma_t * Ap
eps_top_history[0] = 0.0
stress_top_history[0] = 0.0
eps_bot_history[0] = 0.0
stress_bot_history[0] = 0.0

# ========================== Section profile recording ======================
# Record by step number (1-based); 0 = prestress (recorded separately before loop)
# Ramp end at step n_ramp_steps; cycle C peak at step n_ramp_steps + (C-1)*2*n_steps_per_half_cycle + n_steps_per_half_cycle
record_cycles_list = [1, 10] + list(range(100, n_cycles + 1, 100))  # [1, 10, 100, 200, ..., 1000]
record_steps = [0, n_ramp_steps] + [
    n_ramp_steps + (c - 1) * 2 * n_steps_per_half_cycle + n_steps_per_half_cycle
    for c in record_cycles_list]
record_labels = ['Prestress', 'Ramp end'] + [f'Cycle {c} peak' for c in record_cycles_list]
n_records = len(record_steps)
record_step_set = set(record_steps)  # for fast lookup

# Valley recording: cycles 1, 10, 100
valley_cycles_list = [1, 10, 100]
valley_steps = [
    n_ramp_steps + c * 2 * n_steps_per_half_cycle
    for c in valley_cycles_list]
valley_labels = [f'Cycle {c} valley' for c in valley_cycles_list]
n_valley_records = len(valley_steps)
valley_step_set = set(valley_steps)

# Envelope recording cycles (include cycle 1)
env_cycles_list = [1] + list(range(10, n_cycles + 1, 10))  # [1, 10, 20, ..., 1000]
n_env_records = len(env_cycles_list)

# Peak steps for envelope
peak_env_steps = [
    n_ramp_steps + (c - 1) * 2 * n_steps_per_half_cycle + n_steps_per_half_cycle
    for c in env_cycles_list]
peak_env_step_set = set(peak_env_steps)

# Valley steps for envelope (cycle 1 valley = end of cycle 1)
valley_env_steps = [
    n_ramp_steps + c * 2 * n_steps_per_half_cycle
    for c in env_cycles_list]
valley_env_step_set = set(valley_env_steps)

# Center points in z-direction (iz=n_ele_b) for section profile
# Shared-boundary grid has 2*n_ele_h+1 unique y-rows
n_y_points        = 2 * n_ele_h + 1                           # = 17
center_gp_indices = np.arange(gp_concrete, dtype=np.int32)   # all 17 GPs

# y-coordinates for profile points
y_profile = y_concrete[center_gp_indices]

# Section profile arrays: strain and stress distribution along height
strain_profiles = np.zeros((n_records, n_y_points), dtype=np.float64)
stress_profiles = np.zeros((n_records, n_y_points), dtype=np.float64)

# Valley profile arrays
strain_profiles_valley = np.zeros((n_valley_records, n_y_points), dtype=np.float64)
stress_profiles_valley = np.zeros((n_valley_records, n_y_points), dtype=np.float64)

# Bottom edge strain envelope arrays (cycle 1 + every 10 cycles)
eps_bot_peak_env = np.zeros(n_env_records, dtype=np.float64)
eps_bot_valley_env = np.zeros(n_env_records, dtype=np.float64)

# Bottom edge tensile damage d_t history (recorded at peak load)
d_t_peak_history = np.zeros((n_env_records, n_fiber), dtype=np.float64)

# ========================== Modal analysis recording arrays ===================
# Modal recording cycles: prestress (baseline), cycle 1, then every 100 cycles
modal_cycles_list = [0, 1, 10] + list(range(100, n_cycles + 1, 100))  # [0, 1, 10, 100, 200, ..., 1000]
n_modal_records = len(modal_cycles_list)

# Modal recording steps (at P_max for cycles >= 1)
# cycle 0 = prestress (step 0), cycle 1 peak = n_ramp_steps + n_steps_per_half_cycle
modal_steps_Pmax = [0] + [
    n_ramp_steps + (c - 1) * 2 * n_steps_per_half_cycle + n_steps_per_half_cycle
    for c in modal_cycles_list[1:]]  # Skip cycle 0 (prestress)
modal_step_Pmax_set = set(modal_steps_Pmax[1:])  # Exclude prestress (recorded separately)

# Modal recording steps (at P_min for cycles >= 1)
# cycle 1 valley = n_ramp_steps + 1*2*n_steps_per_half_cycle
modal_steps_Pmin = [0] + [
    n_ramp_steps + c * 2 * n_steps_per_half_cycle
    for c in modal_cycles_list[1:]]  # Skip cycle 0 (prestress)
modal_step_Pmin_set = set(modal_steps_Pmin[1:])  # Exclude prestress

# Frequency arrays (5 modes)
n_modes = 5
freq_at_Pmax = np.zeros((n_modal_records, n_modes), dtype=np.float64)
freq_at_Pmin = np.zeros((n_modal_records, n_modes), dtype=np.float64)

# Mode shape arrays (NNODE transverse displacements x 5 modes)
modes_at_Pmax = np.zeros((n_modal_records, NNODE, n_modes), dtype=np.float64)
modes_at_Pmin = np.zeros((n_modal_records, NNODE, n_modes), dtype=np.float64)

# EI distribution recording arrays (same cycles as modal)
EI_baseline = np.zeros(n_cro, dtype=np.float64)      # Baseline EI (after prestress)
EI_at_Pmax = np.zeros((n_modal_records, n_cro), dtype=np.float64)
EI_at_Pmin = np.zeros((n_modal_records, n_cro), dtype=np.float64)

# ========================== Damage distribution recording arrays =============
# Damage recording cycles: same as modal (prestress, cycle 1, every 100 cycles)
damage_cycles_list = [0, 1, 10] + list(range(100, n_cycles + 1, 100))  # [0, 1, 10, 100, 200, ..., 1000]
n_damage_records = len(damage_cycles_list)

# Damage recording steps at P_max (same as modal)
damage_steps_Pmax = [0] + [
    n_ramp_steps + (c - 1) * 2 * n_steps_per_half_cycle + n_steps_per_half_cycle
    for c in damage_cycles_list[1:]]
damage_step_Pmax_set = set(damage_steps_Pmax[1:])  # Exclude prestress

# Damage distribution array: (n_records, n_cro, n_y_points)
# For each cross-section and height position, store mean d_t across all fibers
d_t_distribution = np.zeros((n_damage_records, n_cro, n_y_points), dtype=np.float64)

# x-coordinates for each cross-section (for plotting)
x_cro = np.zeros(n_cro, dtype=np.float64)
for NE in range(NELE):
    L_NE = L_ELE[NE]
    x_start = COORD[NE]
    sqrt37 = np.sqrt(3.0 / 7.0)
    xi_list = [0.0, (1.0 - sqrt37) / 2.0, 0.5, (1.0 + sqrt37) / 2.0, 1.0]
    for ic in range(5):
        cro_idx = 4 * NE + ic
        if cro_idx < n_cro:
            x_cro[cro_idx] = x_start + xi_list[ic] * L_NE

# Section internal forces arrays: axial force (N) and bending moment (M)
N_profiles = np.zeros((n_records, n_cro), dtype=np.float64)
M_profiles = np.zeros((n_records, n_cro), dtype=np.float64)

# Record prestress profile (record index 0)
# Use Dis_cro from the last prestress iteration (still in scope)
eps_0_ps = Dis_cro[2 * cro_load]
kappa_ps = Dis_cro[2 * cro_load + 1]
strain_profiles[0, :] = eps_0_ps - y_profile * kappa_ps
STRESS_con_gpu = np.zeros(shape_gp, dtype=np.float64)
cuda.memcpy_dtoh(STRESS_con_gpu, d_STRESS_con)
stress_profiles[0, :] = STRESS_con_gpu[cro_load, center_gp_indices]
for cro in range(n_cro):
    N_profiles[0, cro] = RFORCES_cro[2 * cro]
    M_profiles[0, cro] = RFORCES_cro[2 * cro + 1]
print("Prestress section profile recorded.")

# Record prestress modal data (index 0: baseline)
freq_at_Pmax[0, :] = freq_baseline
freq_at_Pmin[0, :] = freq_baseline
modes_at_Pmax[0, :, :] = v_modes_baseline
modes_at_Pmin[0, :, :] = v_modes_baseline
print("Prestress modal data recorded (baseline).")

# Record baseline EI (after prestress)
for cro in range(n_cro):
    idx = cro * 2
    EI_baseline[cro] = Tangent_modulus_cro[idx + 1, 1]  # T[1,1] = EI
EI_at_Pmax[0, :] = EI_baseline  # index 0 = prestress
EI_at_Pmin[0, :] = EI_baseline
print("Baseline EI recorded (after prestress).")

# Record prestress damage distribution (index 0: should be all zeros)
d_t_gpu_prestress = np.zeros(shape_fiber, dtype=REAL_GPU)
cuda.memcpy_dtoh(d_t_gpu_prestress, d_d_t_trial)
for cro in range(n_cro):
    d_t_distribution[0, cro, :] = np.mean(d_t_gpu_prestress[cro, center_gp_indices, :], axis=1)
print("Prestress damage distribution recorded (baseline).")

# ========================== Cyclic loading loop ===========================
# VDISP carries over from prestress step (not re-initialized to zero)
NLOADS_STRUT = np.zeros((NDOF,), dtype=np.float64)
P_current = 0.0

print("\nStarting loading analysis...")
print("="*60)

for step in range(n_total_steps):
    P_target = load_history[step]
    dP = P_target - P_current

    # Update load vector
    NLOADS_STRUT[w - 1] = P_target

    # Initial guess: use previous stiffness to estimate displacement increment
    if abs(dP) > 1e-12:
        dV = np.linalg.solve(ST_STRUT, np.array([dP if i == w-1 else 0.0 for i in range(NDOF)]))
        VDISP += dV

    # Newton-Raphson iteration
    for iteration in range(max_iterations):
        # 1) Form Dis_cro from VDISP
        Dis_cro = np.zeros((2 * n_cro,), dtype=np.float64)
        for NE in range(NELE):
            N1, N2 = NE, NE + 1
            NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
            FLAG = NCODE > 0
            DISP_NE = np.zeros(6, dtype=np.float64)
            DISP_NE[FLAG] = VDISP[NCODE[FLAG] - 1]
            STRAIN_ELE = B_ELE[10 * NE : 10 * NE + 10] @ DISP_NE
            Dis_cro[8 * NE : 8 * NE + 8] = STRAIN_ELE[:8]
        Dis_cro[-2:] = STRAIN_ELE[8:10]

        # 2) Copy Dis_cro to GPU
        cuda.memcpy_htod_async(d_Dis_cro, Dis_cro, stream)

        # 3) GPU concrete update + integration
        k_update(
            d_Dis_cro,
            d_y_concrete,
            d_F_prev, d_u_pl, d_u_pl_min, d_u_pl_max,
            d_d_c, d_d_t, d_x_max, d_x_min,
            d_f_thre_max, d_f_thre_min,
            d_W_dissipated_pos, d_W_dissipated_neg,
            d_W_friction_pos, d_W_friction_neg,
            d_W_plastic_pos, d_W_plastic_neg,
            d_energy_direction, d_f_peak_pos,
            d_e_state_prev,
            d_F_prev_trial, d_u_pl_trial, d_u_pl_min_trial, d_u_pl_max_trial,
            d_d_c_trial, d_d_t_trial, d_x_max_trial, d_x_min_trial,
            d_f_thre_max_trial, d_f_thre_min_trial,
            d_W_dissipated_pos_trial, d_W_dissipated_neg_trial,
            d_W_friction_pos_trial, d_W_friction_neg_trial,
            d_W_plastic_pos_trial, d_W_plastic_neg_trial,
            d_energy_direction_trial, d_f_peak_pos_trial,
            d_e_state_prev_trial,
            d_u_trial, d_u_prev, d_STRESS_con, d_TAN_con,
            # Fiber parameter arrays (global memory)
            d_strain0_pos, d_strain0_neg, d_alpha_pos, d_alpha_neg, d_strain_peak_pos,
            d_W_total_pos_core, d_W_total_neg_core, d_f_peak_pos_core,
            d_strain0_pos_cover, d_strain0_neg_cover, d_alpha_pos_cover, d_alpha_neg_cover, d_strain_peak_pos_cover,
            d_W_total_pos_cover, d_W_total_neg_cover, d_f_peak_pos_cover,
            np.int32(n_fiber), np.int32(gp_concrete), np.int32(n_cro), np.int32(num_core),
            block=block, grid=grid_update, stream=stream
        )

        k_integ(
            d_STRESS_con, d_TAN_con,
            d_RFORCES_cro, d_Tangent_modulus_cro,
            d_W0, d_W1, d_W2,
            np.int32(gp_concrete), np.int32(n_cro),
            np.float64(area_small_cir),
            block=block, grid=grid_integ, stream=stream
        )

        # 4) Compute tendon state (CPU, overlaps GPU execution)
        sigma_t, Et_t, eps_t = compute_tendon(
            VDISP, IDOF, B_ELE, L_ELE, w_ELE, NELE, L_beam,
            y_tendon, eps0_tendon, Ep, fy_tendon, Ap)

        # 5) Sync GPU and download
        stream.synchronize()
        cuda.memcpy_dtoh(RFORCES_cro, d_RFORCES_cro)
        cuda.memcpy_dtoh(Tangent_modulus_cro, d_Tangent_modulus_cro)

        # 6) Assemble global system
        ST_STRUT = np.zeros((NDOF, NDOF), dtype=np.float64)
        ITE_RFORCES = np.zeros((NDOF,), dtype=np.float64)

        for NE in range(NELE):
            N1, N2 = NE, NE + 1
            NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
            FLAG = NCODE > 0
            ST_ELE_local = np.zeros((6, 6), dtype=np.float64)
            ITE_RFORCES_ELE = np.zeros(6, dtype=np.float64)

            for ic in range(5):
                idx = (4 * NE + ic) * 2
                B = B_ELE[10 * NE + 2 * ic : 10 * NE + 2 * ic + 2]
                T = Tangent_modulus_cro[idx:idx+2, :]
                RF = RFORCES_cro[idx:idx+2]
                ST_ELE_local += (L_ELE[NE] / 2.0) * w_ELE[ic] * (B.T @ T @ B)
                ITE_RFORCES_ELE += (L_ELE[NE] / 2.0) * w_ELE[ic] * (B.T @ RF)
                # Tendon internal force contribution
                RF_tendon = np.array([sigma_t * Ap, -sigma_t * Ap * y_tendon])
                ITE_RFORCES_ELE += (L_ELE[NE] / 2.0) * w_ELE[ic] * (B.T @ RF_tendon)

            for i in range(6):
                if not FLAG[i]: continue
                for j in range(6):
                    if not FLAG[j]: continue
                    ST_STRUT[NCODE[i]-1, NCODE[j]-1] += ST_ELE_local[i, j]
                ITE_RFORCES[NCODE[i]-1] += ITE_RFORCES_ELE[i]

        # Tendon stiffness contribution
        ST_STRUT += Et_t * Ap * L_beam * np.outer(G_tendon, G_tendon)

        # 6) Check convergence
        res = NLOADS_STRUT - ITE_RFORCES
        res_abs = np.linalg.norm(res)
        load_norm = np.linalg.norm(NLOADS_STRUT)

        # Use absolute tolerance when load is near zero, relative otherwise
        if load_norm > 1.0:
            res_norm = res_abs / load_norm
        else:
            res_norm = res_abs / (abs(P_max_fatigue) + 1.0)  # Normalize by max load

        if res_norm < residual_tolerance or res_abs < 1.0:
            break

        # 7) Newton update
        delta = np.linalg.solve(ST_STRUT, res)
        VDISP += delta

    # Warning if not converged
    if iteration >= max_iterations - 1:
        print(f"  Warning: Step {step+1} did not converge! res_norm = {res_norm:.6e}")

    # Download stress from GPU
    cuda.memcpy_dtoh(STRESS_con_gpu, d_STRESS_con)

    # Calculate edge strains: strain(y) = eps_0 - y * kappa
    eps_0 = Dis_cro[2 * cro_load]
    kappa = Dis_cro[2 * cro_load + 1]
    eps_top = eps_0 - y_top * kappa
    eps_bot = eps_0 - y_bot * kappa

    # Get edge stresses
    stress_top = float(STRESS_con_gpu[cro_load, gp_top])
    stress_bot = float(STRESS_con_gpu[cro_load, gp_bot])

    # Record data
    F_history[step + 1] = P_target
    v_history[step + 1] = VDISP[w - 1]
    P_tendon_history[step + 1] = sigma_t * Ap
    eps_top_history[step + 1] = eps_top
    stress_top_history[step + 1] = stress_top
    eps_bot_history[step + 1] = eps_bot
    stress_bot_history[step + 1] = stress_bot

    # Record section profile at specified steps
    step_1based = step + 1
    if step_1based in record_step_set:
        rec_idx = record_steps.index(step_1based)
        strain_profiles[rec_idx, :] = eps_0 - y_profile * kappa
        stress_profiles[rec_idx, :] = STRESS_con_gpu[cro_load, center_gp_indices]
        for cro in range(n_cro):
            N_profiles[rec_idx, cro] = RFORCES_cro[2 * cro]
            M_profiles[rec_idx, cro] = RFORCES_cro[2 * cro + 1]
        print(f"  >> Section profile recorded: {record_labels[rec_idx]} (step {step_1based})")

    # Record valley profile at specified steps
    if step_1based in valley_step_set:
        val_idx = valley_steps.index(step_1based)
        strain_profiles_valley[val_idx, :] = eps_0 - y_profile * kappa
        stress_profiles_valley[val_idx, :] = STRESS_con_gpu[cro_load, center_gp_indices]
        print(f"  >> Valley profile recorded: {valley_labels[val_idx]} (step {step_1based})")

    # Record bottom edge strain envelope and damage
    if step_1based in peak_env_step_set:
        env_idx = peak_env_steps.index(step_1based)
        eps_bot_peak_env[env_idx] = eps_bot
        # Download d_t from GPU and record bottom edge fiber damage
        d_t_gpu = np.zeros(shape_fiber, dtype=REAL_GPU)
        cuda.memcpy_dtoh(d_t_gpu, d_d_t_trial)
        d_t_peak_history[env_idx, :] = d_t_gpu[cro_load, gp_bot, :]

        # Record damage distribution if this step is in damage recording list
        if step_1based in damage_step_Pmax_set:
            damage_idx = damage_steps_Pmax.index(step_1based)
            for cro in range(n_cro):
                d_t_distribution[damage_idx, cro, :] = np.mean(d_t_gpu[cro, center_gp_indices, :], axis=1)
            print(f"  >> Damage distribution recorded: Cycle {damage_cycles_list[damage_idx]} (step {step_1based})")

    if step_1based in valley_env_step_set:
        env_idx2 = valley_env_steps.index(step_1based)
        eps_bot_valley_env[env_idx2] = eps_bot

    # Record modal data at P_max
    if step_1based in modal_step_Pmax_set:
        modal_idx = modal_steps_Pmax.index(step_1based)
        K_modal = assemble_stiffness_from_tangent(
            Tangent_modulus_cro, NELE, IDOF, NDOF, B_ELE, L_ELE, w_ELE,
            Et_tendon=Et_t, Ap=Ap, L_beam=L_beam, G_tendon=G_tendon)
        freq_modal, modes_modal = solve_modal(K_modal, M_global, n_modes=5)
        v_modes_modal = extract_transverse_displacement(modes_modal, IDOF, NNODE)
        freq_at_Pmax[modal_idx, :] = freq_modal
        modes_at_Pmax[modal_idx, :, :] = v_modes_modal
        for cro in range(n_cro):
            idx = cro * 2
            EI_at_Pmax[modal_idx, cro] = Tangent_modulus_cro[idx + 1, 1]
        print(f"  >> Modal data recorded at P_max: Cycle {modal_cycles_list[modal_idx]} (step {step_1based})")

    # Record modal data at P_min
    if step_1based in modal_step_Pmin_set:
        modal_idx = modal_steps_Pmin.index(step_1based)
        K_modal = assemble_stiffness_from_tangent(
            Tangent_modulus_cro, NELE, IDOF, NDOF, B_ELE, L_ELE, w_ELE,
            Et_tendon=Et_t, Ap=Ap, L_beam=L_beam, G_tendon=G_tendon)
        freq_modal, modes_modal = solve_modal(K_modal, M_global, n_modes=5)
        v_modes_modal = extract_transverse_displacement(modes_modal, IDOF, NNODE)
        freq_at_Pmin[modal_idx, :] = freq_modal
        modes_at_Pmin[modal_idx, :, :] = v_modes_modal
        for cro in range(n_cro):
            idx = cro * 2
            EI_at_Pmin[modal_idx, cro] = Tangent_modulus_cro[idx + 1, 1]
        print(f"  >> Modal data recorded at P_min: Cycle {modal_cycles_list[modal_idx]} (step {step_1based})")

    # Commit material state
    update_material_state_from_trial()
    P_current = P_target

    # Progress output
    if step_1based <= n_ramp_steps:
        if step_1based == n_ramp_steps:
            print(f"Ramp completed ({n_ramp_steps} steps), "
                  f"P = {P_target:.0f} N, v = {VDISP[w-1]:.4f} mm")
    else:
        cyc_step = step_1based - n_ramp_steps
        # Check if at peak load (end of loading phase, P_max)
        if cyc_step % (2 * n_steps_per_half_cycle) == n_steps_per_half_cycle:
            current_cycle = cyc_step // (2 * n_steps_per_half_cycle) + 1
            # Print every 10 cycles
            if current_cycle % 10 == 0 or current_cycle == 1:
                print(f"Cycle {current_cycle}/{n_cycles} peak (P_max), "
                      f"v = {VDISP[w-1]:.4f} mm, iterations = {iteration + 1}")

print("="*60)
print("Loading analysis completed!")
print(f"Ramp steps: {n_ramp_steps}, Fatigue cycles: {n_cycles}")
print(f"Final displacement at load point: v = {VDISP[w-1]:.6f} mm")


d_t_peak_mean = np.mean(d_t_peak_history, axis=1)

fig_data_dir = os.path.join(_HERE, 'results')
os.makedirs(fig_data_dir, exist_ok=True)
profile_record_cycles = np.array([-1, 0] + record_cycles_list, dtype=np.int32)
fig_data = {
    'L_beam': np.array([[L_beam]], dtype=np.float64),
    'b_section': np.array([[b_section]], dtype=np.float64),
    'h_section': np.array([[h_section]], dtype=np.float64),
    'load_x': np.array([[COORD[load_node - 1]]], dtype=np.float64),
    'load_node': np.array([[load_node]], dtype=np.int32),
    'x_cro': x_cro,
    'y_profile': y_profile,
    'damage_cycles': np.array(damage_cycles_list, dtype=np.int32),
    'd_t_distribution': d_t_distribution,
    'profile_record_cycles': profile_record_cycles,
    'strain_profiles_peak': strain_profiles,
    'stress_profiles_peak': stress_profiles,
    'eps_bot_history': eps_bot_history,
    'stress_bot_history': stress_bot_history,
    'F_history': F_history,
    'v_history': v_history,
    'EI_baseline': EI_baseline,
    'EI_at_Pmax': EI_at_Pmax,
    'EI_at_Pmin': EI_at_Pmin,
    'modal_cycles': np.array(modal_cycles_list, dtype=np.int32),
}
mat_path = os.path.join(fig_data_dir, 'pc_beam_fatigue_fig6_8_data.mat')
npz_path = os.path.join(fig_data_dir, 'pc_beam_fatigue_fig6_8_data.npz')
scipy.io.savemat(mat_path, fig_data, do_compression=True)
np.savez_compressed(npz_path, **fig_data)
print(f"Saved ES figure data:\n  {mat_path}\n  {npz_path}")

print("Legacy Python plotting removed. Use utils/plot_fig6_fig7_fig8_pc_beam_fatigue_es.m for final figures.")
