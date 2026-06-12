"""
fem_cuda_T_girder.py
PyCUDA 2D fiber beam analysis for RC T-girder bridge (Song et al. 2002, Bridge 1).

Structure:
  - 13 nodes at x = 0, 1000, ..., 12000 mm  (12 elements, L=12000 mm)
  - Node  1: pin (ux, uy fixed, rz free)
  - Node 13: roller (uy fixed) + rotational spring at rz-DOF
             k_rot = k_horiz * d_bottom^2 = 1200 kN/mm * 660^2 mm^2 ≈ 5.23e11 N·mm/rad
             (horizontal spring k=1200 kN/mm at section bottom; Song 2002 paper nominal = 600)
  - Load:  displacement-controlled at node 7 (midspan, y-direction)

Section (T-section):
  - Core  concrete: mat 11, Ec = 31000 MPa  (fiber_params_2d_T_girder_core.mat)
  - Cover concrete: mat 12, Ec = 26470 MPa  (fiber_params_2d_T_girder_cover.mat)
  - 171 unique GPs (39 core + 132 cover), 3-point Gauss-Lobatto

Steel (CPU, Steel02):
  - fy=435.8 MPa, E=200000 MPa, b=0.0065, R0=17.5, cR1=0.95, cR2=0.15
  - MinMax clip: strain ∈ [-0.13, 0.13]
  - 18 bars: 10 flange (As=78.5), 2 compression (490.6), 2 mid (490.6), 4 bottom (706.5)
  - No prestress
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import time
import scipy
import pycuda.driver as cuda
import pycuda.autoinit
from pycuda.compiler import SourceModule
from utils.steel_model import f_steel_model
import threading

_HERE    = os.path.dirname(os.path.abspath(__file__))
_RESULTS = os.path.join(_HERE, 'results')
os.makedirs(_RESULTS, exist_ok=True)

# ========================== Precision helpers ==============================
REAL_GPU = np.float32

def d_alloc(arr):
    return cuda.mem_alloc(arr.size * np.dtype(REAL_GPU).itemsize)

def gpu_nbytes(host_array):
    if host_array.dtype == np.int32:
        return host_array.nbytes
    return host_array.size * np.dtype(REAL_GPU).itemsize

def memset_zero(devptr, host_array):
    cuda.memset_d8(devptr, 0, gpu_nbytes(host_array))

# ========================== Load fiber params ==============================
# Core concrete: fiber_params_2d_T_girder_core.mat  (Ec0_base = 29000 MPa)
mat_core             = scipy.io.loadmat(os.path.join(_HERE, 'utils', 'fiber_params_2d_T_girder_core.mat'))
Ec_core              = float(mat_core['Ec0_base'][0, 0])
n_fiber              = int(mat_core['n'][0, 0])
strain0_pos_core     = mat_core['strain0_pos'].flatten().astype(np.float64)
strain0_neg_core     = mat_core['strain0_neg'].flatten().astype(np.float64)
alpha_pos_core       = mat_core['alpha_pos'].flatten().astype(np.float64)
alpha_neg_core       = mat_core['alpha_neg'].flatten().astype(np.float64)
strain_peak_pos_core = mat_core['strain_peak_pos'].flatten().astype(np.float64)
W_total_pos_core     = mat_core['W_total_pos_base'].flatten().astype(np.float64)
W_total_neg_core     = mat_core['W_total_neg_base'].flatten().astype(np.float64)
f_peak_pos_core      = mat_core['f_peak_pos_base'].flatten().astype(np.float64)
E0_core              = Ec_core / n_fiber

assert n_fiber <= 1024, "Constant memory only supports up to 1024 fibers"

# Cover concrete: fiber_params_2d_T_girder_cover.mat  (Ec0_base = 26470 MPa)
mat_cover               = scipy.io.loadmat(os.path.join(_HERE, 'utils', 'fiber_params_2d_T_girder_cover.mat'))
Ec_cover                = float(mat_cover['Ec0_base'][0, 0])
strain0_pos_cover       = mat_cover['strain0_pos'].flatten().astype(np.float64)
strain0_neg_cover       = mat_cover['strain0_neg'].flatten().astype(np.float64)
alpha_pos_cover         = mat_cover['alpha_pos'].flatten().astype(np.float64)
alpha_neg_cover         = mat_cover['alpha_neg'].flatten().astype(np.float64)
strain_peak_pos_cover   = mat_cover['strain_peak_pos'].flatten().astype(np.float64)
W_total_pos_cover       = mat_cover['W_total_pos_base'].flatten().astype(np.float64)
W_total_neg_cover       = mat_cover['W_total_neg_base'].flatten().astype(np.float64)
f_peak_pos_cover        = mat_cover['f_peak_pos_base'].flatten().astype(np.float64)
E0_cover                = Ec_cover / n_fiber

# --- Damage parameters (same as Lehman column) ---
s_c, s_t            = 0.8, 0.2
s_friction_pos      = 0.4
s_friction_neg      = 0.8
s_u_pl_pos, s_u_pl_neg = 0.4, 0.8
p_decay             = 0.6

# ========================== Section: 171 Lobatto GPs ======================
xi_lob = np.array([-1.0, 0.0, 1.0])
w_lob  = np.array([1/3,  4/3, 1/3])

def lob_nodes(lo, hi, N):
    edges = np.linspace(lo, hi, N + 1)
    nodes = np.empty(2 * N + 1)
    for k in range(N):
        nodes[2*k]   = edges[k]
        nodes[2*k+1] = 0.5 * (edges[k] + edges[k+1])
    nodes[-1] = edges[-1]
    return nodes, edges

def rect_patch_gps(y_lo, y_hi, z_lo, z_hi, NY, NZ):
    """y = vertical (bending arm), z = horizontal."""
    y_nodes, y_edges = lob_nodes(y_lo, y_hi, NY)
    z_nodes, z_edges = lob_nodes(z_lo, z_hi, NZ)
    nYu, nZu = len(y_nodes), len(z_nodes)
    W0 = np.zeros((nYu, nZu)); W1 = np.zeros((nYu, nZu)); W2 = np.zeros((nYu, nZu))
    for ney in range(NY):
        hy = (y_edges[ney+1] - y_edges[ney]) / 2
        for nez in range(NZ):
            hz = (z_edges[nez+1] - z_edges[nez]) / 2
            jac = hy * hz
            for iloc, wi in enumerate(w_lob):
                iy = 2*ney + iloc; yg = y_nodes[iy]
                for jloc, wj in enumerate(w_lob):
                    iz = 2*nez + jloc; w0 = wi * wj * jac
                    W0[iy,iz] += w0; W1[iy,iz] -= yg*w0; W2[iy,iz] += yg**2*w0
    y_grid = np.tile(y_nodes[:,None], (1, nZu))
    z_grid = np.tile(z_nodes[None,:], (nYu, 1))
    return y_grid, z_grid, W0, W1, W2

def build_gp_list(patches):
    gp_store = {}
    for pname, (y_lo, y_hi, z_lo, z_hi, NY, NZ) in patches.items():
        yg, zg, W0g, W1g, W2g = rect_patch_gps(y_lo, y_hi, z_lo, z_hi, NY, NZ)
        for iy in range(yg.shape[0]):
            for iz in range(yg.shape[1]):
                key = (round(float(yg[iy,iz]), 4), round(float(zg[iy,iz]), 4))
                if key in gp_store:
                    gp_store[key][0] += W0g[iy,iz]
                    gp_store[key][1] += W1g[iy,iz]
                    gp_store[key][2] += W2g[iy,iz]
                else:
                    gp_store[key] = [W0g[iy,iz], W1g[iy,iz], W2g[iy,iz], pname]
    keys   = list(gp_store.keys())
    y_arr  = np.array([k[0]           for k in keys], dtype=np.float64)
    W0_arr = np.array([gp_store[k][0] for k in keys], dtype=np.float64)
    W1_arr = np.array([gp_store[k][1] for k in keys], dtype=np.float64)
    W2_arr = np.array([gp_store[k][2] for k in keys], dtype=np.float64)
    return y_arr, W0_arr, W1_arr, W2_arr

# --- Core: PK1 ---
core_patches = {'PK1': (-612, 130, -185, 185, 6, 1)}
# --- Cover: PC1-PC6 ---
cover_patches = {
    'PC1': (90,   340,  -900, -225, 3, 1),
    'PC2': (90,   340,   225,  975, 3, 1),
    'PC3': (-660, 340,  -225, -185, 6, 1),
    'PC4': (-660, 340,   185,  225, 6, 1),
    'PC5': (130,  340,  -185,  185, 2, 1),
    'PC6': (-660, -612, -185,  185, 1, 1),
}
y_core, W0_core, W1_core, W2_core = build_gp_list(core_patches)
y_cov,  W0_cov,  W1_cov,  W2_cov  = build_gp_list(cover_patches)

# Concatenate: CORE first (matches GPU kernel: gp_idx < num_core → core material)
y_concrete  = np.concatenate([y_core, y_cov])
W0          = np.concatenate([W0_core, W0_cov])
W1          = np.concatenate([W1_core, W1_cov])
W2          = np.concatenate([W2_core, W2_cov])
num_core    = len(y_core)
gp_concrete = len(y_concrete)
area_small_cir = 0.0

print(f"Section GPs: {gp_concrete}  (core={num_core}, cover={gp_concrete-num_core})")
print(f"Area = {W0.sum():.1f} mm2  I_centroid = {(np.sum(W2) - W0.sum()*((-np.sum(W1)/W0.sum())**2)):.4e} mm4")

# ========================== Steel: 18 bars (CPU) ==========================
# y-coordinates in Python convention (y = vertical = z_TCL from TCL file)
# fiber z_TCL y_TCL Area matTag -> y_py = z_TCL
y_steel = np.array([
     130.,  130.,  130.,  130.,  130.,  130.,  130.,  130.,  130.,  130.,  # 10 flange bars
     260.,  260.,                                                           # 2 compression bars
    -510., -510.,                                                           # 2 mid bars
    -590., -590., -590., -590.,                                             # 4 bottom bars
], dtype=np.float64)
A_steel = np.array([
    78.5, 78.5, 78.5, 78.5, 78.5, 78.5, 78.5, 78.5, 78.5, 78.5,
    490.6, 490.6,
    490.6, 490.6,
    706.5, 706.5, 706.5, 706.5,
], dtype=np.float64)
num_steel = len(y_steel)   # 18

# Steel02 params (from T_girder.tcl Steel02 101)
E_steel = 200000.0
fy_steel = 435.8
b_E      = 0.0065
R0       = 17.5
cR1      = 0.95
cR2      = 0.15
a1, a2, a3, a4 = 0.10, 0.30, 0.10, 0.30
strain_clip = 0.13     # MinMax clip (±0.13)
strain0_steel = fy_steel / E_steel

# ========================== Spring at node 13 (elastoplastic, section bottom) ========
# Song 2002 Bridge 1: horizontal spring at section bottom (y = -d_bottom from centroid).
# Spring displacement (E-B kinematics): u_sp = ux_13 + d_bottom * rz_13
# Model: bilinear elastoplastic (Spring01), yields when bottom tension bars yield.
#   Elastic:    F = k * u_sp                        (|F| ≤ Fy)
#   Post-yield: perfectly plastic  F = ±Fy          (b ≈ 0)
# Fy = k * u_sp_yield, where u_sp_yield = Fy / k is calibrated from steel yield point.
# Tune _k_horiz_eff for initial stiffness; Fy is set automatically when bars yield.

_k_horiz_eff   = 1200000.0   # N/mm  ← tune for initial stiffness (paper nominal: 600)
_d_bottom      = 660.0       # mm    ← geometry (centroid to bearing contact)
_spring_b      = 1e-2        # post-yield hardening ratio (≈ perfectly plastic)

# --- Spring yield force ---
# Option A: set directly in N (earlier yield → smaller value)
# Option B: None → set automatically when bottom bars yield (later)
_sp_Fy_override = 13e5       # N  ← directly control when spring yields; None = auto

# Spring committed state (kinematic hardening, 1-D)
_sp_u_c  = 0.0   # committed spring displacement  u_sp = ux_13 + d*rz_13
_sp_F_c  = 0.0   # committed spring force
_sp_ep_c = 0.0   # committed plastic displacement
_sp_Fy   = _sp_Fy_override   # initialized from override; auto-detection only if None

# Spring trial state (updated in assemble, committed in commit())
_sp_u_t  = 0.0
_sp_F_t  = 0.0
_sp_Et_t = _k_horiz_eff
_sp_ep_t = 0.0

def _spring_update(u_sp):
    """Elastoplastic return-mapping for the 1-D spring."""
    global _sp_u_t, _sp_F_t, _sp_Et_t, _sp_ep_t
    k    = _k_horiz_eff
    b    = _spring_b
    Fy   = _sp_Fy if _sp_Fy is not None else 1e30   # elastic until Fy is set
    kp   = b * k
    F_pr = _sp_F_c + k * (u_sp - _sp_u_c)           # elastic predictor
    xi   = F_pr - kp * _sp_ep_c                      # overstress
    _sp_u_t = u_sp
    if abs(xi) <= Fy:                                 # elastic
        _sp_F_t, _sp_Et_t, _sp_ep_t = F_pr, k, _sp_ep_c
    else:                                             # plastic return
        sgn      = 1.0 if xi > 0 else -1.0
        dp       = (abs(xi) - Fy) / (k + kp)
        _sp_ep_t = _sp_ep_c + sgn * dp
        _sp_F_t  = F_pr - sgn * k * dp
        _sp_Et_t = kp

# ========================== Beam element ==================================
COORD = np.array([0,1000,2000,3000,4000,5000,6000,7000,8000,9000,10000,11000,12000],
                 dtype=np.float64)
NNODE = 13
NELE  = 12
n_cro = 4 * NELE + 1   # 49

# Boundary conditions (1-indexed node, 1-indexed direction)
# Node 1 pin: ux(1), uy(2) fixed, rz free
# Node 13 roller: uy(2) fixed; ux and rz are FREE (spring handles ux)
NODE_DIR = np.array([[1,1],[1,2],[13,2]])

IDOF = np.zeros((NNODE, 3), dtype=int)
for node, direction in NODE_DIR:
    IDOF[node-1, direction-1] = -1
free_dof = (IDOF == 0)
IDOF[free_dof] = np.arange(1, np.count_nonzero(free_dof) + 1)
IDOF = IDOF.T      # shape (3, NNODE): row=direction(0=x,1=y,2=rz), col=node
NDOF = np.count_nonzero(IDOF > 0)

# Key DOFs (0-indexed for array indexing)
w_ctrl      = int(IDOF[1, 6])  - 1   # node 7  y-direction (midspan control)
w_spring_ux = int(IDOF[0, 12]) - 1   # node 13 x-direction (spring ux component)
w_spring_rz = int(IDOF[2, 12]) - 1   # node 13 rz-direction (spring rz component)

print(f"NDOF={NDOF}  w_ctrl={w_ctrl} (node7-y)  "
      f"w_spring_ux={w_spring_ux} (node13-ux)  w_spring_rz={w_spring_rz} (node13-rz)")

# 5-point Gauss-Lobatto B-matrices
B_ELE = np.zeros((10 * NELE, 6), dtype=np.float64)
L_ELE = np.zeros(NELE, dtype=np.float64)
w_ELE = np.array([1/10, 49/90, 32/45, 49/90, 1/10], dtype=np.float64)
sqrt37 = np.sqrt(3.0 / 7.0)
xi_list = [0.0, (1.0-sqrt37)/2.0, 0.5, (1.0+sqrt37)/2.0, 1.0]

for NE in range(NELE):
    N1, N2 = NE, NE+1
    L_NE   = COORD[N2] - COORD[N1]
    L_ELE[NE] = L_NE
    for i, xi in enumerate(xi_list):
        row = 10*NE + 2*i
        B_ELE[row:row+2, :] = np.array([
            [-1./L_NE, 0, 0, 1./L_NE, 0, 0],
            [0, (-6.+12.*xi)/L_NE**2, (-4.+6.*xi)/L_NE,
             0, (6.-12.*xi)/L_NE**2, (6.*xi-2.)/L_NE]
        ])

# ========================== State arrays ==================================
shape_steel = (num_steel, n_cro)
shape_fiber = (n_cro, gp_concrete, n_fiber)
shape_gp    = (n_cro, gp_concrete)

# Steel state (zero initial state — no prestress)
strain_pre       = np.zeros(shape_steel, dtype=np.float64)
inc_strain_pre   = np.zeros(shape_steel, dtype=np.float64)
stress_pre       = np.zeros(shape_steel, dtype=np.float64)
strain_r         = np.zeros(shape_steel, dtype=np.float64)
stress_r         = np.zeros(shape_steel, dtype=np.float64)
strain_0         = np.full(shape_steel, strain0_steel, dtype=np.float64)
stress_0         = np.full(shape_steel, fy_steel,      dtype=np.float64)
R_s              = np.full(shape_steel, R0,            dtype=np.float64)
yield_status     = np.zeros(shape_steel, dtype=np.float64)
stiffness_pre    = np.full(shape_steel, E_steel,       dtype=np.float64)

strain_pre_trial     = strain_pre.copy()
inc_strain_pre_trial = inc_strain_pre.copy()
stress_pre_trial     = stress_pre.copy()
strain_r_trial       = strain_r.copy()
stress_r_trial       = stress_r.copy()
strain_0_trial       = strain_0.copy()
stress_0_trial       = stress_0.copy()
R_s_trial            = R_s.copy()
yield_status_trial   = yield_status.copy()
stiffness_pre_trial  = stiffness_pre.copy()

# Concrete fiber state
F_prev   = np.zeros(shape_fiber, dtype=np.float64)
u_pl     = np.zeros(shape_fiber, dtype=np.float64)
u_pl_max = np.zeros(shape_fiber, dtype=np.float64)
u_pl_min = np.zeros(shape_fiber, dtype=np.float64)
d_c      = np.zeros(shape_fiber, dtype=np.float64)
d_t      = np.zeros(shape_fiber, dtype=np.float64)
x_max    = np.zeros(shape_fiber, dtype=np.float64)
x_max[:, :num_core, :] = strain0_pos_core[None, None, :]
x_max[:, num_core:, :] = strain0_pos_cover[None, None, :]
x_min    = np.zeros(shape_fiber, dtype=np.float64)
x_min[:, :num_core, :] = strain0_neg_core[None, None, :]
x_min[:, num_core:, :] = strain0_neg_cover[None, None, :]

# Core/cover threshold forces: gp_idx < num_core → E0_core, else → E0_cover
f_thre_max = np.zeros(shape_fiber, dtype=np.float64)
f_thre_min = np.zeros(shape_fiber, dtype=np.float64)
f_thre_max[:, :num_core, :] = (E0_core  * strain0_pos_core)[None, None, :]
f_thre_min[:, :num_core, :] = (E0_core  * strain0_neg_core)[None, None, :]
f_thre_max[:, num_core:, :] = (E0_cover * strain0_pos_cover)[None, None, :]
f_thre_min[:, num_core:, :] = (E0_cover * strain0_neg_cover)[None, None, :]

W_dissipated_pos = np.zeros(shape_fiber, dtype=np.float64)
W_dissipated_neg = np.zeros(shape_fiber, dtype=np.float64)
W_friction_pos   = np.zeros(shape_fiber, dtype=np.float64)
W_friction_neg   = np.zeros(shape_fiber, dtype=np.float64)
W_plastic_pos    = np.zeros(shape_fiber, dtype=np.float64)
W_plastic_neg    = np.zeros(shape_fiber, dtype=np.float64)
energy_direction = np.ones(shape_fiber, dtype=np.int32)
f_peak_pos       = np.zeros(shape_fiber, dtype=np.float64)
e_state_prev     = np.ones(shape_fiber,  dtype=np.int32)

# Trial concrete copies
F_prev_trial           = F_prev.copy()
u_pl_trial             = u_pl.copy()
u_pl_max_trial         = u_pl_max.copy()
u_pl_min_trial         = u_pl_min.copy()
d_c_trial              = d_c.copy()
d_t_trial              = d_t.copy()
x_max_trial            = x_max.copy()
x_min_trial            = x_min.copy()
f_thre_max_trial       = f_thre_max.copy()
f_thre_min_trial       = f_thre_min.copy()
W_dissipated_pos_trial = W_dissipated_pos.copy()
W_dissipated_neg_trial = W_dissipated_neg.copy()
W_friction_pos_trial   = W_friction_pos.copy()
W_friction_neg_trial   = W_friction_neg.copy()
W_plastic_pos_trial    = W_plastic_pos.copy()
W_plastic_neg_trial    = W_plastic_neg.copy()
energy_direction_trial = energy_direction.copy()
f_peak_pos_trial       = f_peak_pos.copy()
e_state_prev_trial     = e_state_prev.copy()

u_trial    = np.zeros(shape_gp, dtype=np.float64)
u_prev     = np.zeros(shape_gp, dtype=np.float64)
STRESS_con = np.zeros(shape_gp, dtype=np.float64)
TAN_con    = np.zeros(shape_gp, dtype=np.float64)

Tangent_modulus_cro = np.zeros((n_cro*2, 2), dtype=np.float64)
RFORCES_cro         = np.zeros(n_cro*2,      dtype=np.float64)

# ========================== Compile GPU kernel ============================
with open(os.path.join(_HERE, "fiber_section.cu"), "r", encoding='utf-8') as f:
    cu_src = f.read()
mod      = SourceModule(cu_src, no_extern_c=True, options=["-O3"])
k_update = mod.get_function("concrete_gp_update_kernel")
k_integ  = mod.get_function("section_integrate_kernel")

cuda.memcpy_htod(mod.get_global("c_E0")[0],             np.float32(E0_core))
cuda.memcpy_htod(mod.get_global("c_E0_cover")[0],       np.float32(E0_cover))
cuda.memcpy_htod(mod.get_global("c_s_c")[0],            np.float32(s_c))
cuda.memcpy_htod(mod.get_global("c_s_t")[0],            np.float32(s_t))
cuda.memcpy_htod(mod.get_global("c_s_friction_pos")[0], np.float32(s_friction_pos))
cuda.memcpy_htod(mod.get_global("c_s_friction_neg")[0], np.float32(s_friction_neg))
cuda.memcpy_htod(mod.get_global("c_s_u_pl_pos")[0],     np.float32(s_u_pl_pos))
cuda.memcpy_htod(mod.get_global("c_s_u_pl_neg")[0],     np.float32(s_u_pl_neg))
cuda.memcpy_htod(mod.get_global("c_p_decay")[0],        np.float32(p_decay))
print("GPU constants uploaded.")

# ========================== Allocate device buffers =======================
d_F_prev          = d_alloc(F_prev)
d_u_pl            = d_alloc(u_pl)
d_u_pl_min        = d_alloc(u_pl_min)
d_u_pl_max        = d_alloc(u_pl_max)
d_d_c             = d_alloc(d_c)
d_d_t             = d_alloc(d_t)
d_x_max           = d_alloc(x_max)
d_x_min           = d_alloc(x_min)
d_f_thre_max      = d_alloc(f_thre_max)
d_f_thre_min      = d_alloc(f_thre_min)

d_F_prev_trial    = d_alloc(F_prev_trial)
d_u_pl_trial      = d_alloc(u_pl_trial)
d_u_pl_min_trial  = d_alloc(u_pl_min_trial)
d_u_pl_max_trial  = d_alloc(u_pl_max_trial)
d_d_c_trial       = d_alloc(d_c_trial)
d_d_t_trial       = d_alloc(d_t_trial)
d_x_max_trial     = d_alloc(x_max_trial)
d_x_min_trial     = d_alloc(x_min_trial)
d_f_thre_max_trial = d_alloc(f_thre_max_trial)
d_f_thre_min_trial = d_alloc(f_thre_min_trial)

d_W_dissipated_pos = d_alloc(W_dissipated_pos)
d_W_dissipated_neg = d_alloc(W_dissipated_neg)
d_W_friction_pos   = d_alloc(W_friction_pos)
d_W_friction_neg   = d_alloc(W_friction_neg)
d_W_plastic_pos    = d_alloc(W_plastic_pos)
d_W_plastic_neg    = d_alloc(W_plastic_neg)
d_energy_direction = d_alloc(energy_direction)
d_f_peak_pos       = d_alloc(f_peak_pos)
d_e_state_prev     = d_alloc(e_state_prev)

d_W_dissipated_pos_trial = d_alloc(W_dissipated_pos_trial)
d_W_dissipated_neg_trial = d_alloc(W_dissipated_neg_trial)
d_W_friction_pos_trial   = d_alloc(W_friction_pos_trial)
d_W_friction_neg_trial   = d_alloc(W_friction_neg_trial)
d_W_plastic_pos_trial    = d_alloc(W_plastic_pos_trial)
d_W_plastic_neg_trial    = d_alloc(W_plastic_neg_trial)
d_energy_direction_trial = d_alloc(energy_direction_trial)
d_f_peak_pos_trial       = d_alloc(f_peak_pos_trial)
d_e_state_prev_trial     = d_alloc(e_state_prev_trial)

d_u_trial    = cuda.mem_alloc(u_trial.nbytes)
d_u_prev     = cuda.mem_alloc(u_prev.nbytes)
d_STRESS_con = cuda.mem_alloc(STRESS_con.nbytes)
d_TAN_con    = cuda.mem_alloc(TAN_con.nbytes)

d_Tangent_modulus_cro = cuda.mem_alloc(Tangent_modulus_cro.nbytes)
d_RFORCES_cro         = cuda.mem_alloc(RFORCES_cro.nbytes)

d_y_concrete = cuda.mem_alloc(y_concrete.nbytes)
cuda.memcpy_htod(d_y_concrete, y_concrete)

d_W0 = cuda.mem_alloc(W0.nbytes); cuda.memcpy_htod(d_W0, W0)
d_W1 = cuda.mem_alloc(W1.nbytes); cuda.memcpy_htod(d_W1, W1)
d_W2 = cuda.mem_alloc(W2.nbytes); cuda.memcpy_htod(d_W2, W2)

_f32 = np.dtype(np.float32).itemsize
# Core arrays
d_gpu_strain0_pos_core      = cuda.mem_alloc(strain0_pos_core.size      * _f32)
d_gpu_strain0_neg_core      = cuda.mem_alloc(strain0_neg_core.size      * _f32)
d_gpu_alpha_pos_core        = cuda.mem_alloc(alpha_pos_core.size        * _f32)
d_gpu_alpha_neg_core        = cuda.mem_alloc(alpha_neg_core.size        * _f32)
d_gpu_strain_peak_pos_core  = cuda.mem_alloc(strain_peak_pos_core.size  * _f32)
d_gpu_W_total_pos_core      = cuda.mem_alloc(W_total_pos_core.size      * _f32)
d_gpu_W_total_neg_core      = cuda.mem_alloc(W_total_neg_core.size      * _f32)
d_gpu_f_peak_pos_core       = cuda.mem_alloc(f_peak_pos_core.size       * _f32)
# Cover arrays (fully separate)
d_gpu_strain0_pos_cover     = cuda.mem_alloc(strain0_pos_cover.size       * _f32)
d_gpu_strain0_neg_cover     = cuda.mem_alloc(strain0_neg_cover.size       * _f32)
d_gpu_alpha_pos_cover       = cuda.mem_alloc(alpha_pos_cover.size         * _f32)
d_gpu_alpha_neg_cover       = cuda.mem_alloc(alpha_neg_cover.size         * _f32)
d_gpu_strain_peak_pos_cover = cuda.mem_alloc(strain_peak_pos_cover.size   * _f32)
d_gpu_W_total_pos_cover     = cuda.mem_alloc(W_total_pos_cover.size       * _f32)
d_gpu_W_total_neg_cover     = cuda.mem_alloc(W_total_neg_cover.size       * _f32)
d_gpu_f_peak_pos_cover      = cuda.mem_alloc(f_peak_pos_cover.size        * _f32)

cuda.memcpy_htod(d_gpu_strain0_pos_core,      strain0_pos_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_strain0_neg_core,      strain0_neg_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_alpha_pos_core,        alpha_pos_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_alpha_neg_core,        alpha_neg_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_strain_peak_pos_core,  strain_peak_pos_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_W_total_pos_core,      W_total_pos_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_W_total_neg_core,      W_total_neg_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_f_peak_pos_core,       f_peak_pos_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_strain0_pos_cover,     strain0_pos_cover.astype(np.float32))
cuda.memcpy_htod(d_gpu_strain0_neg_cover,     strain0_neg_cover.astype(np.float32))
cuda.memcpy_htod(d_gpu_alpha_pos_cover,       alpha_pos_cover.astype(np.float32))
cuda.memcpy_htod(d_gpu_alpha_neg_cover,       alpha_neg_cover.astype(np.float32))
cuda.memcpy_htod(d_gpu_strain_peak_pos_cover, strain_peak_pos_cover.astype(np.float32))
cuda.memcpy_htod(d_gpu_W_total_pos_cover,     W_total_pos_cover.astype(np.float32))
cuda.memcpy_htod(d_gpu_W_total_neg_cover,     W_total_neg_cover.astype(np.float32))
cuda.memcpy_htod(d_gpu_f_peak_pos_cover,      f_peak_pos_cover.astype(np.float32))

# Zero-fill committed fiber state buffers
for dev, host in [
    (d_F_prev, F_prev), (d_u_pl, u_pl), (d_u_pl_min, u_pl_min), (d_u_pl_max, u_pl_max),
    (d_d_c, d_c), (d_d_t, d_t),
    (d_F_prev_trial, F_prev_trial), (d_u_pl_trial, u_pl_trial),
    (d_u_pl_min_trial, u_pl_min_trial), (d_u_pl_max_trial, u_pl_max_trial),
    (d_d_c_trial, d_c_trial), (d_d_t_trial, d_t_trial),
]:
    memset_zero(dev, host)

cuda.memset_d8(d_u_trial,    0, u_trial.nbytes)
cuda.memset_d8(d_u_prev,     0, u_prev.nbytes)
cuda.memset_d8(d_STRESS_con, 0, STRESS_con.nbytes)
cuda.memset_d8(d_TAN_con,    0, TAN_con.nbytes)
cuda.memset_d8(d_Tangent_modulus_cro, 0, Tangent_modulus_cro.nbytes)
cuda.memset_d8(d_RFORCES_cro, 0, RFORCES_cro.nbytes)

cuda.memcpy_htod(d_x_max,            x_max.astype(REAL_GPU))
cuda.memcpy_htod(d_x_min,            x_min.astype(REAL_GPU))
cuda.memcpy_htod(d_x_max_trial,      x_max_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_x_min_trial,      x_min_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_f_thre_max,       f_thre_max.astype(REAL_GPU))
cuda.memcpy_htod(d_f_thre_min,       f_thre_min.astype(REAL_GPU))
cuda.memcpy_htod(d_f_thre_max_trial, f_thre_max_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_f_thre_min_trial, f_thre_min_trial.astype(REAL_GPU))

cuda.memcpy_htod(d_W_dissipated_pos, W_dissipated_pos.astype(REAL_GPU))
cuda.memcpy_htod(d_W_dissipated_neg, W_dissipated_neg.astype(REAL_GPU))
cuda.memcpy_htod(d_W_friction_pos,   W_friction_pos.astype(REAL_GPU))
cuda.memcpy_htod(d_W_friction_neg,   W_friction_neg.astype(REAL_GPU))
cuda.memcpy_htod(d_W_plastic_pos,    W_plastic_pos.astype(REAL_GPU))
cuda.memcpy_htod(d_W_plastic_neg,    W_plastic_neg.astype(REAL_GPU))
cuda.memcpy_htod(d_energy_direction, energy_direction)
cuda.memcpy_htod(d_f_peak_pos,       f_peak_pos.astype(REAL_GPU))
cuda.memcpy_htod(d_e_state_prev,     e_state_prev)
cuda.memcpy_htod(d_W_dissipated_pos_trial, W_dissipated_pos_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_W_dissipated_neg_trial, W_dissipated_neg_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_W_friction_pos_trial,   W_friction_pos_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_W_friction_neg_trial,   W_friction_neg_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_W_plastic_pos_trial,    W_plastic_pos_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_W_plastic_neg_trial,    W_plastic_neg_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_energy_direction_trial, energy_direction_trial)
cuda.memcpy_htod(d_f_peak_pos_trial,       f_peak_pos_trial.astype(REAL_GPU))
cuda.memcpy_htod(d_e_state_prev_trial,     e_state_prev_trial)
print("GPU buffers allocated and initialized.")

# ========================== Kernel launch params ==========================
Dis_cro   = np.zeros(2 * n_cro, dtype=np.float64)
d_Dis_cro = cuda.mem_alloc(Dis_cro.nbytes)
stream    = cuda.Stream()
cuda.memcpy_htod_async(d_Dis_cro, Dis_cro, stream)

block_size  = 256
grid_update = (int(n_cro), int(gp_concrete), 1)
grid_integ  = (int(n_cro), 1, 1)
block       = (block_size, 1, 1)

def _call_kernels(stream):
    k_update(
        d_Dis_cro, d_y_concrete,
        d_F_prev, d_u_pl, d_u_pl_min, d_u_pl_max, d_d_c, d_d_t, d_x_max, d_x_min,
        d_f_thre_max, d_f_thre_min,
        d_W_dissipated_pos, d_W_dissipated_neg, d_W_friction_pos, d_W_friction_neg,
        d_W_plastic_pos, d_W_plastic_neg, d_energy_direction, d_f_peak_pos, d_e_state_prev,
        d_F_prev_trial, d_u_pl_trial, d_u_pl_min_trial, d_u_pl_max_trial,
        d_d_c_trial, d_d_t_trial, d_x_max_trial, d_x_min_trial,
        d_f_thre_max_trial, d_f_thre_min_trial,
        d_W_dissipated_pos_trial, d_W_dissipated_neg_trial,
        d_W_friction_pos_trial, d_W_friction_neg_trial,
        d_W_plastic_pos_trial, d_W_plastic_neg_trial,
        d_energy_direction_trial, d_f_peak_pos_trial, d_e_state_prev_trial,
        d_u_trial, d_u_prev, d_STRESS_con, d_TAN_con,
        d_gpu_strain0_pos_core, d_gpu_strain0_neg_core,
        d_gpu_alpha_pos_core,   d_gpu_alpha_neg_core,   d_gpu_strain_peak_pos_core,
        d_gpu_W_total_pos_core, d_gpu_W_total_neg_core, d_gpu_f_peak_pos_core,
        d_gpu_strain0_pos_cover, d_gpu_strain0_neg_cover,
        d_gpu_alpha_pos_cover,   d_gpu_alpha_neg_cover,  d_gpu_strain_peak_pos_cover,
        d_gpu_W_total_pos_cover, d_gpu_W_total_neg_cover, d_gpu_f_peak_pos_cover,
        np.int32(n_fiber), np.int32(gp_concrete), np.int32(n_cro), np.int32(num_core),
        block=block, grid=grid_update, stream=stream
    )
    k_integ(
        d_STRESS_con, d_TAN_con, d_RFORCES_cro, d_Tangent_modulus_cro,
        d_W0, d_W1, d_W2,
        np.int32(gp_concrete), np.int32(n_cro), np.float64(area_small_cir),
        block=block, grid=grid_integ, stream=stream
    )

# ========================== Steel thread ==================================
RF_steel_add = np.zeros_like(RFORCES_cro)
TM_steel_add = np.zeros_like(Tangent_modulus_cro)

def compute_steel_thread(Dis_cro_local, RF_add, TM_add):
    for cro in range(n_cro):
        strain_00 = float(Dis_cro_local[2*cro])
        zeta      = float(Dis_cro_local[2*cro+1])
        strain_pts = strain_00 - y_steel * zeta   # no prestrain offset
        # Apply MinMax clip
        strain_pts = np.clip(strain_pts, -strain_clip, strain_clip)
        for i in range(num_steel):
            sigma_s, Et_s, \
            strain_pre_trial[i,cro], inc_strain_pre_trial[i,cro], stress_pre_trial[i,cro], \
            strain_r_trial[i,cro],   stress_r_trial[i,cro], \
            strain_0_trial[i,cro],   stress_0_trial[i,cro], \
            R_s_trial[i,cro],        yield_status_trial[i,cro], \
            stiffness_pre_trial[i,cro] = f_steel_model(
                strain_pts[i],
                strain_pre[i,cro], inc_strain_pre[i,cro], stress_pre[i,cro],
                strain0_steel, fy_steel, E_steel, b_E, R0, cR1, cR2, a1, a2, a3, a4,
                strain_r[i,cro],  stress_r[i,cro],
                strain_0[i,cro],  stress_0[i,cro],
                R_s[i,cro], yield_status[i,cro], stiffness_pre[i,cro]
            )
            RF_add[2*cro]     += sigma_s * A_steel[i]
            RF_add[2*cro+1]   += (-y_steel[i]) * sigma_s * A_steel[i]
            TM_add[2*cro:2*cro+2, :] += Et_s * A_steel[i] * np.array(
                [[1.0, -y_steel[i]], [-y_steel[i], y_steel[i]**2]]
            )

# ========================== Commit material state ========================
def commit():
    cuda.memcpy_dtod(d_F_prev,     d_F_prev_trial,     gpu_nbytes(F_prev))
    cuda.memcpy_dtod(d_u_pl,       d_u_pl_trial,       gpu_nbytes(u_pl))
    cuda.memcpy_dtod(d_d_c,        d_d_c_trial,        gpu_nbytes(d_c))
    cuda.memcpy_dtod(d_d_t,        d_d_t_trial,        gpu_nbytes(d_t))
    cuda.memcpy_dtod(d_x_max,      d_x_max_trial,      gpu_nbytes(x_max))
    cuda.memcpy_dtod(d_x_min,      d_x_min_trial,      gpu_nbytes(x_min))
    cuda.memcpy_dtod(d_f_thre_max, d_f_thre_max_trial, gpu_nbytes(f_thre_max))
    cuda.memcpy_dtod(d_f_thre_min, d_f_thre_min_trial, gpu_nbytes(f_thre_min))
    cuda.memcpy_dtod(d_u_pl_max,   d_u_pl_max_trial,   gpu_nbytes(u_pl_max))
    cuda.memcpy_dtod(d_u_pl_min,   d_u_pl_min_trial,   gpu_nbytes(u_pl_min))
    cuda.memcpy_dtod(d_u_prev,     d_u_trial,          u_prev.nbytes)
    cuda.memcpy_dtod(d_W_dissipated_pos, d_W_dissipated_pos_trial, gpu_nbytes(W_dissipated_pos))
    cuda.memcpy_dtod(d_W_dissipated_neg, d_W_dissipated_neg_trial, gpu_nbytes(W_dissipated_neg))
    cuda.memcpy_dtod(d_W_friction_pos,   d_W_friction_pos_trial,   gpu_nbytes(W_friction_pos))
    cuda.memcpy_dtod(d_W_friction_neg,   d_W_friction_neg_trial,   gpu_nbytes(W_friction_neg))
    cuda.memcpy_dtod(d_W_plastic_pos,    d_W_plastic_pos_trial,    gpu_nbytes(W_plastic_pos))
    cuda.memcpy_dtod(d_W_plastic_neg,    d_W_plastic_neg_trial,    gpu_nbytes(W_plastic_neg))
    cuda.memcpy_dtod(d_energy_direction, d_energy_direction_trial, gpu_nbytes(energy_direction))
    cuda.memcpy_dtod(d_f_peak_pos,       d_f_peak_pos_trial,       gpu_nbytes(f_peak_pos))
    cuda.memcpy_dtod(d_e_state_prev,     d_e_state_prev_trial,     gpu_nbytes(e_state_prev))
    strain_pre[:]       = strain_pre_trial
    inc_strain_pre[:]   = inc_strain_pre_trial
    stress_pre[:]       = stress_pre_trial
    strain_r[:]         = strain_r_trial
    stress_r[:]         = stress_r_trial
    strain_0[:]         = strain_0_trial
    stress_0[:]         = stress_0_trial
    R_s[:]              = R_s_trial
    yield_status[:]     = yield_status_trial
    stiffness_pre[:]    = stiffness_pre_trial
    # Commit spring state
    global _sp_u_c, _sp_F_c, _sp_ep_c, _sp_Fy
    _sp_u_c  = _sp_u_t
    _sp_F_c  = _sp_F_t
    _sp_ep_c = _sp_ep_t
    # Auto-detect yield force only when _sp_Fy_override is None
    if _sp_Fy_override is None and _sp_Fy is None:
        bottom_strain = strain_pre[14:18, :]
        if np.any(np.abs(bottom_strain) >= strain0_steel * 0.98):
            _sp_Fy = abs(_sp_F_c)
            print(f"  [Spring] Bottom bars yielded -> Fy auto-set = {_sp_Fy/1000:.1f} kN")

# ========================== Assemble global system =======================
def assemble(VDISP):
    K = np.zeros((NDOF, NDOF), dtype=np.float64)
    R = np.zeros(NDOF,         dtype=np.float64)
    for NE in range(NELE):
        N1, N2 = NE, NE+1
        NCODE  = np.concatenate((IDOF[:,N1], IDOF[:,N2]))
        K_e    = np.zeros((6,6), dtype=np.float64)
        R_e    = np.zeros(6,     dtype=np.float64)
        for ic in range(5):
            idx   = (4*NE + ic) * 2
            B     = B_ELE[10*NE + 2*ic : 10*NE + 2*ic + 2]
            T     = Tangent_modulus_cro[idx:idx+2, :]
            RF    = RFORCES_cro[idx:idx+2]
            coeff = (L_ELE[NE]/2.0) * w_ELE[ic]
            K_e  += coeff * (B.T @ T @ B)
            R_e  += coeff * (B.T @ RF)
        for a in range(6):
            ia = NCODE[a] - 1
            if ia < 0: continue
            R[ia] += R_e[a]
            for b in range(6):
                ib = NCODE[b] - 1
                if ib < 0: continue
                K[ia,ib] += K_e[a,b]
    # Elastoplastic spring at section bottom: u_sp = ux_13 + d * rz_13
    d    = _d_bottom
    u_sp = VDISP[w_spring_ux] + d * VDISP[w_spring_rz]
    _spring_update(u_sp)
    Et = _sp_Et_t    # tangent stiffness (k elastic, kp post-yield)
    F  = _sp_F_t     # spring force
    R[w_spring_ux] += F
    R[w_spring_rz] += d * F
    K[w_spring_ux, w_spring_ux] += Et
    K[w_spring_ux, w_spring_rz] += Et * d
    K[w_spring_rz, w_spring_ux] += Et * d
    K[w_spring_rz, w_spring_rz] += Et * d**2
    return K, R

# ========================== Build Dis_cro from VDISP =====================
def build_Dis_cro(VDISP):
    Dc = np.zeros(2 * n_cro, dtype=np.float64)
    for NE in range(NELE):
        N1, N2  = NE, NE+1
        NCODE   = np.concatenate((IDOF[:,N1], IDOF[:,N2]))
        DISP_NE = np.zeros(6, dtype=np.float64)
        FLAG    = NCODE > 0
        DISP_NE[FLAG] = VDISP[NCODE[FLAG] - 1]
        SE = B_ELE[10*NE:10*NE+10] @ DISP_NE
        Dc[8*NE:8*NE+8] = SE[:8]
    Dc[-2:] = SE[8:10]
    return Dc

# ========================== Warm-up =======================================
Dis_cro = np.zeros(2 * n_cro, dtype=np.float64)
VDISP_init = np.zeros(NDOF, dtype=np.float64)
cuda.memcpy_htod_async(d_Dis_cro, Dis_cro, stream)
_call_kernels(stream)
RF_steel_add = np.zeros(2*n_cro,      dtype=np.float64)
TM_steel_add = np.zeros((2*n_cro,2), dtype=np.float64)
t_steel = threading.Thread(target=compute_steel_thread, args=(Dis_cro, RF_steel_add, TM_steel_add))
t_steel.start()
stream.synchronize()
cuda.memcpy_dtoh(RFORCES_cro, d_RFORCES_cro)
cuda.memcpy_dtoh(Tangent_modulus_cro, d_Tangent_modulus_cro)
t_steel.join()
RFORCES_cro[:] += RF_steel_add
Tangent_modulus_cro[:] += TM_steel_add
commit()
K_init, _ = assemble(VDISP_init)
print("Warm-up complete.  K_init trace =", np.trace(K_init))

# ========================== Cyclic loading ================================
# Displacement targets at node 7 (midspan y), 0.1 mm step size
# Loading path (absolute mm), synced with rc_T_girder_song_2d_cyclic.tcl:
#   0 -> -12 -> -1 -> -29 -> -9 -> -50 -> -25
disp_targets = [0.0, -12.0, -1.0, -29.0, -9.0, -50.0, -25.0]
step_size = 0.1   # mm per step

F_ref_inc  = 1000.0   # N (reference force increment for displacement control)
NLOADS_inc = np.zeros(NDOF, dtype=np.float64)
NLOADS_inc[w_ctrl] = F_ref_inc

VDISP    = np.zeros(NDOF, dtype=np.float64)
NLOADS   = np.zeros(NDOF, dtype=np.float64)
F_applied = 0.0       # current applied load at control DOF
K_cur    = K_init.copy()

x_history = [0.0]
F_history = [0.0]

max_iter   = 100
tol_cyclic = 1e-3
MAX_BISECT = 3   # up to 2^3 = 8 sub-steps per original step

def _do_step(x_from, x_to, label=""):
    """Arc-length predictor + Newton corrector for one displacement sub-step.
    Saves and reverts VDISP/NLOADS/K_cur on failure (no commit on failure).
    Returns True and commits on convergence; False and reverts otherwise.
    """
    global VDISP, NLOADS, F_applied, K_cur, RFORCES_cro, Tangent_modulus_cro

    VDISP_save   = VDISP.copy()
    F_save       = float(F_applied)
    NLOADS_save  = NLOADS.copy()
    K_save       = K_cur.copy()

    # Predictor
    VDISP_inc = np.linalg.solve(K_cur, NLOADS_inc)
    par       = (x_to - x_from) / VDISP_inc[w_ctrl]
    VDISP    += par * VDISP_inc
    F_applied += par * F_ref_inc
    NLOADS[w_ctrl] = F_applied

    for it in range(max_iter):
        Dis_cro = build_Dis_cro(VDISP)
        cuda.memcpy_htod_async(d_Dis_cro, Dis_cro, stream)
        _call_kernels(stream)
        RF_steel_add = np.zeros(2*n_cro,      dtype=np.float64)
        TM_steel_add = np.zeros((2*n_cro, 2), dtype=np.float64)
        t_st = threading.Thread(
            target=compute_steel_thread, args=(Dis_cro, RF_steel_add, TM_steel_add))
        t_st.start()
        stream.synchronize()
        cuda.memcpy_dtoh(RFORCES_cro, d_RFORCES_cro)
        cuda.memcpy_dtoh(Tangent_modulus_cro, d_Tangent_modulus_cro)
        t_st.join()
        RFORCES_cro[:] += RF_steel_add
        Tangent_modulus_cro[:] += TM_steel_add
        K_cur, R_int = assemble(VDISP)

        res      = NLOADS - R_int
        res_norm = np.linalg.norm(res) / (np.linalg.norm(NLOADS) + 1e-12)

        if it > 0:
            print(f"    {label} iter {it+1:2d}  |res|={res_norm:.3e}")

        if res_norm < tol_cyclic:
            commit()
            return True

        if it + 1 == max_iter:
            print(f"  {label}: NOT CONV after {max_iter} iters  |res|={res_norm:.3e}")
            VDISP[:]       = VDISP_save
            F_applied      = F_save
            NLOADS[:]      = NLOADS_save
            K_cur[:]       = K_save
            return False

        # Arc-length corrector
        dV_T = np.linalg.solve(K_cur, NLOADS_inc)
        dV_R = np.linalg.solve(K_cur, res)
        dp   = -dV_R[w_ctrl] / dV_T[w_ctrl]
        NLOADS[w_ctrl] += dp * F_ref_inc
        F_applied       = NLOADS[w_ctrl]
        VDISP          += dp * dV_T + dV_R

    return False

def _advance_bisect(x_from, x_to, label, depth=0):
    """Try _do_step; on failure bisect recursively up to MAX_BISECT levels."""
    ok = _do_step(x_from, x_to, label)
    if ok:
        return True
    if depth >= MAX_BISECT:
        print(f"  {label}: bisection limit reached — committing best-effort trial")
        commit()
        return False
    x_mid = 0.5 * (x_from + x_to)
    print(f"  {label}: bisecting (depth {depth+1}): [{x_from:.3f}→{x_mid:.3f}]+[{x_mid:.3f}→{x_to:.3f}]")
    ok1 = _advance_bisect(x_from, x_mid, label + "a", depth + 1)
    if not ok1:
        return False
    return _advance_bisect(x_mid, x_to, label + "b", depth + 1)

print("\n=== Cyclic Displacement Control (node 7, midspan) ===")
t_start = time.perf_counter()
x_prev  = 0.0

for seg_idx in range(1, len(disp_targets)):
    target = disp_targets[seg_idx]
    delta_total = target - x_prev
    if abs(delta_total) < 1e-10:
        continue
    n_steps   = max(1, int(round(abs(delta_total) / step_size)))
    delta_inc = delta_total / n_steps
    print(f"\n  Segment {seg_idx}: {x_prev:.1f} -> {target:.1f} mm  ({n_steps} steps)")

    for s in range(n_steps):
        x_from_s = float(VDISP[w_ctrl])
        x_to_s   = x_from_s + delta_inc
        label    = f"Seg{seg_idx} s{s+1}/{n_steps}"

        t_s0 = time.perf_counter()
        ok   = _advance_bisect(x_from_s, x_to_s, label)
        elapsed_s = (time.perf_counter() - t_s0) * 1000

        if (s+1) % 50 == 0 or not ok or s == n_steps-1:
            print(f"  => Seg{seg_idx} step {s+1:4d}/{n_steps}  "
                  f"d7={VDISP[w_ctrl]:7.3f} mm  "
                  f"F={F_applied/1e3:7.3f} kN  "
                  f"[{elapsed_s:.0f} ms]  [{'OK' if ok else 'bisect-limit'}]")

        x_history.append(VDISP[w_ctrl])
        F_history.append(NLOADS[w_ctrl])

    x_prev = VDISP[w_ctrl]

t_total = time.perf_counter() - t_start
print(f"\nTotal wall time: {t_total:.1f} s")

# ========================== Save results ==================================
x_arr = np.array(x_history, dtype=np.float64)
F_arr = np.array(F_history, dtype=np.float64)

out = np.column_stack([x_arr, F_arr * 1e-3])
np.savetxt(os.path.join(_RESULTS, 'rc_T_girder_song2002_force_disp.txt'), out, fmt='%.6f',
           header='disp_node7_y[mm]  Force_node7[kN]')
print("Results saved -> T_girder_pycuda.txt")

# ========================== Plot ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(-x_arr, -F_arr * 1e-3, 'b-', linewidth=1.5, label='PyCUDA simulation')
axes[0].set_xlabel('Midspan deflection (mm)', fontsize=12)
axes[0].set_ylabel('Load (kN)',               fontsize=12)
axes[0].set_title('T-Girder: Load vs. Midspan Deflection', fontsize=12)
axes[0].legend(fontsize=10)
axes[0].grid(True)

axes[1].plot(x_arr, F_arr * 1e-3, 'k-', linewidth=1.2, label='Raw (signed)')
axes[1].set_xlabel('Node 7 displacement (mm)', fontsize=12)
axes[1].set_ylabel('Applied force (kN)',        fontsize=12)
axes[1].set_title('Force-Displacement (signed)', fontsize=12)
axes[1].legend(fontsize=10)
axes[1].grid(True)

plt.tight_layout()
plt.savefig(os.path.join(_RESULTS, 'rc_T_girder_song2002_force_disp.png'), dpi=150, bbox_inches='tight')
plt.show()
print("Plot saved -> T_girder_pycuda.png")
