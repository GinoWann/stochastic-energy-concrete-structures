import numpy as np
import matplotlib.pyplot as plt
import os
import time
import pycuda.driver as cuda
import scipy
import pycuda.autoinit
from pycuda.compiler import SourceModule
from utils.f_GP_section import f_generate_circular_gauss_points_lobatto
from utils.steel_model import f_steel_model

_HERE    = os.path.dirname(os.path.abspath(__file__))
_RESULTS = os.path.join(_HERE, 'results')
os.makedirs(_RESULTS, exist_ok=True)

LOG_FILE = os.path.join(_RESULTS, 'lehman_rc_pier_cyclic_run.log')
log_fh   = open(LOG_FILE, 'w', buffering=1, encoding='utf-8')

def log(msg):
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode('ascii', errors='replace').decode('ascii'), flush=True)
    log_fh.write(msg + '\n')

log("=" * 60)
log("RC Pier Cyclic GPU Analysis  (Lehman)")
log("=" * 60)

# ========================== Precision & helpers ==========================
# CPU uses float64 for all computations
# GPU uses float32 for performance (convert at transfer boundary)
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

# Load fiber parameters for cover concrete
mat_cover = scipy.io.loadmat(os.path.join(_HERE, 'utils', 'fiber_params_lehman_cover.mat'))
n_fiber  = int(mat_cover['n'][0, 0])
strain0_pos_cover  = mat_cover['strain0_pos'].flatten().astype(np.float64)
strain0_neg_cover  = mat_cover['strain0_neg'].flatten().astype(np.float64)
alpha_pos_cover    = mat_cover['alpha_pos'].flatten().astype(np.float64)
alpha_neg_cover    = mat_cover['alpha_neg'].flatten().astype(np.float64)
W_total_pos_cover  = mat_cover['W_total_pos_base'].flatten().astype(np.float64)
W_total_neg_cover  = mat_cover['W_total_neg_base'].flatten().astype(np.float64)
f_peak_pos_cover   = mat_cover['f_peak_pos_base'].flatten().astype(np.float64)
strain_peak_pos_cover = mat_cover['strain_peak_pos'].flatten().astype(np.float64)

# Load fiber parameters for core concrete
mat_core = scipy.io.loadmat(os.path.join(_HERE, 'utils', 'fiber_params_lehman_core.mat'))
strain0_pos_core  = mat_core['strain0_pos'].flatten().astype(np.float64)
strain0_neg_core  = mat_core['strain0_neg'].flatten().astype(np.float64)
alpha_pos_core    = mat_core['alpha_pos'].flatten().astype(np.float64)
alpha_neg_core    = mat_core['alpha_neg'].flatten().astype(np.float64)
W_total_pos_core  = mat_core['W_total_pos_base'].flatten().astype(np.float64)
W_total_neg_core  = mat_core['W_total_neg_base'].flatten().astype(np.float64)
f_peak_pos_core   = mat_core['f_peak_pos_base'].flatten().astype(np.float64)
strain_peak_pos_core = mat_core['strain_peak_pos'].flatten().astype(np.float64)

assert n_fiber <= 1024, "Constant memory only supports up to 1024 fibers"

# seta_group parameters aligned with MATLAB Beam_lehman_pier_dis_based_5ele.m
s_c, s_t, s_friction_pos, s_friction_neg, s_u_pl_pos, s_u_pl_neg = 0.8, 0.2, 0.4, 0.8, 0.4, 0.8
p_decay = 0.6

# Core concrete elastic modulus and per-fiber modulus (read from mat)
Ec   = float(mat_core['Ec0_base'][0, 0])
E0   = Ec / n_fiber

# Cover concrete elastic modulus and per-fiber modulus (read from mat)
Ec_cover = float(mat_cover['Ec0_base'][0, 0])
E0_cover = Ec_cover / n_fiber

# ========================== Section geometry =============================
# Circular RC pier cross-section, pure 3-point Gauss-Lobatto quadrature.
#
# Inner concrete core:
#   r in [rhos_small_cir, r_con_cor] = [5, 290] mm
#   d_radial=6 elements radially, d_circular=8 elements circumferentially
#   Structured (2*d_radial+1) x (2*d_circular) = 13 x 16 = 208 unique GPs
#   with angular deduplication (periodicity via modulo 2*d_circular).
#
# Protective cover:
#   r in [r_con_cor, rhos_column] = [290, 305] mm, 1 radial element
#   Structured 3 x (2*d_circular) = 3 x 16 = 48 unique GPs (same scheme).
#
# Core/cover boundary at r=r_con_cor is NOT shared: each region has its own
# independent GPs at that radius with independent material states.
#
# GP index layout after gaussCon = vstack([[0,0], gaussPos]):
#   idx 0          : center circle  (area handled separately via area_small_cir)
#   idx 1 .. 208   : inner concrete -> core material  (gp_idx < num_core)
#   idx 209 .. 256 : cover          -> cover material (gp_idx >= num_core)
rhos_column = 305.0
cover = 19.0
R_spiral_steel = 6.0
d_spiral_steel = 32.0
# r_con_cor = (rhos_column - cover - R_spiral_steel / 2.0) * \
            # (1.0 - 0.5 * (d_spiral_steel - R_spiral_steel) / (2.0 * rhos_column - 2.0 * cover - R_spiral_steel))
r_con_cor = 290.0
cover_con = rhos_column - r_con_cor   # concrete cover thickness = 15.0 mm

rhos_small_cir = 5.0
area_small_cir = np.pi * rhos_small_cir ** 2
d_circular = 8
d_radial   = 6

gaussCon, elem2gp_core, elem2gp_cover, n_arc_core, n_arc_cover = \
    f_generate_circular_gauss_points_lobatto(
        rhos_column, rhos_small_cir, cover_con, d_radial, d_circular)
gaussCon = np.vstack([[0.0, 0.0], gaussCon]).astype(np.float64)
sin_theta_concrete = np.sin(gaussCon[:, 1])
y_concrete = gaussCon[:, 0] * sin_theta_concrete

# num_core  = center(1) + inner grid (2*d_radial+1)*(2*d_circular) = 1 + 208 = 209
# num_cover = cover grid 3*(2*d_circular) = 48
num_core    = (2 * d_radial + 1) * (2 * d_circular) + 1   # = 13*16 + 1 = 209
num_cover   = 3 * (2 * d_circular)                         # = 3*16  = 48
gp_concrete = num_core + num_cover                          # = 257

# Jacobian scaling per element type: h_r * h_theta = (dr/2) * (dtheta/2)
#   dr_core  = (r_con_cor - rhos_small_cir) / d_radial = 285/6 mm
#   dr_cover = cover_con = 15 mm
#   dtheta   = 2*pi / d_circular  (same for both)
area_arc_core  = (r_con_cor - rhos_small_cir) / d_radial * 2.0 * np.pi / d_circular / 4.0
area_arc_cover = cover_con                                 * 2.0 * np.pi / d_circular / 4.0

# 3x3 Gauss-Lobatto product weights (outer loop: radial, inner loop: angular).
# 3-pt Lobatto: xi=[-1,0,1], w=[1/3,4/3,1/3]; 9-pt product for (r, theta) plane.
w_lab = np.array([1/3*1/3, 1/3*4/3, 1/3*1/3,
                  1/3*4/3, 4/3*4/3, 1/3*4/3,
                  1/3*1/3, 1/3*4/3, 1/3*1/3], dtype=np.float64)

# Pre-accumulate per-GP section weights W0/W1/W2.
# Polar area element: dA = r * dr * dtheta.
#   W0[gp] = sum(w * r)           -> axial force:   N = sum(sigma * W0)
#   W1[gp] = sum(w * (-y) * r)   -> bending moment: M = sum(sigma * W1)
#   W2[gp] = sum(w * y^2 * r)    -> bending stiffness
# Shared-boundary GPs accumulate contributions from all adjacent elements.
W0 = np.zeros(gp_concrete, dtype=np.float64)
W1 = np.zeros(gp_concrete, dtype=np.float64)
W2 = np.zeros(gp_concrete, dtype=np.float64)

for i in range(n_arc_core):
    gp_ids = elem2gp_core[i]
    r_vals = gaussCon[gp_ids, 0]
    yc     = y_concrete[gp_ids]
    W0[gp_ids] += area_arc_core * w_lab * r_vals
    W1[gp_ids] += area_arc_core * w_lab * (-r_vals * yc)
    W2[gp_ids] += area_arc_core * w_lab * (r_vals * yc**2)

for i in range(n_arc_cover):
    gp_ids = elem2gp_cover[i]
    r_vals = gaussCon[gp_ids, 0]
    yc     = y_concrete[gp_ids]
    W0[gp_ids] += area_arc_cover * w_lab * r_vals
    W1[gp_ids] += area_arc_cover * w_lab * (-r_vals * yc)
    W2[gp_ids] += area_arc_cover * w_lab * (r_vals * yc**2)

# ========================== Steel ==============================
E = 2.02e5
stress0 = 497.0
strain0 = stress0 / E
b_E = 0.012
R0 = 20.0
cR1 = 0.9
cR2 = 0.08
a1, a2, a3, a4 = 0.039, 1.0, 0.029, 1.0

num_steel = 22
r_steel = 16.0
As = 200.0
rhos_steel = rhos_column - cover - R_spiral_steel - r_steel / 2.0
theta_steel = np.linspace(0.0, 2.0 * np.pi, num_steel + 1)[:-1]
sin_theta_steel = np.sin(theta_steel)
y_steel = rhos_steel * sin_theta_steel

# ========================== Beam element =======================
h_column = 4877.0
NNODE = 6
COORD = np.array([0, 800, 1800, 2800, 3800, h_column], dtype=np.float64)
NELE = NNODE - 1
RESTRAINT = 3
NODE_DIR = np.array([[1, 1], [1, 2], [1, 3]])

n_gp_ele  = [7, 5, 5, 5, 5]       # GP count per element (element 0 → 7-pt GL)
cro_start = [0, 6, 10, 14, 18]    # starting cro index for each element
n_cro = 23                         # 6+4+4+4+4+1 unique cross-sections

IDOF = np.zeros((NNODE, 3), dtype=int)
for i in range(RESTRAINT):
    node, direction = NODE_DIR[i]
    IDOF[node - 1, direction - 1] = -1
free_dof = IDOF == 0
IDOF[free_dof] = np.arange(1, np.count_nonzero(free_dof) + 1)
IDOF = IDOF.T
NDOF = np.count_nonzero(IDOF > 0)

L_ELE = np.zeros(NELE, dtype=np.float64)

# 5-point Gauss-Lobatto quadrature (elements 1-4)
_sqrt37   = np.sqrt(3.0 / 7.0)
xi_list_5 = [0.0, (1.0 - _sqrt37) / 2.0, 0.5, (1.0 + _sqrt37) / 2.0, 1.0]
w_ELE_5   = np.array([1/10, 49/90, 32/45, 49/90, 1/10], dtype=np.float64)

# 7-point Gauss-Lobatto quadrature (element 0, 0→800 mm)
_sqrt15   = np.sqrt(15.0)
_u1       = (105 - 14 * _sqrt15) / 231
_u2       = (105 + 14 * _sqrt15) / 231
xi_list_7 = [0.0,
             (1 - np.sqrt(_u2)) / 2,
             (1 - np.sqrt(_u1)) / 2,
             0.5,
             (1 + np.sqrt(_u1)) / 2,
             (1 + np.sqrt(_u2)) / 2,
             1.0]
w_ELE_7   = np.array([1/21,
                      (124 - 7*_sqrt15) / 350,
                      (124 + 7*_sqrt15) / 350,
                      256 / 525,
                      (124 + 7*_sqrt15) / 350,
                      (124 - 7*_sqrt15) / 350,
                      1/21], dtype=np.float64)

xi_list_per = [xi_list_7, xi_list_5, xi_list_5, xi_list_5, xi_list_5]
w_ELE_per   = [w_ELE_7,   w_ELE_5,   w_ELE_5,   w_ELE_5,   w_ELE_5]

B_ELE_list = []
for NE in range(NELE):
    N1, N2 = NE, NE + 1
    L_NE   = COORD[N2] - COORD[N1]
    L_ELE[NE] = L_NE
    xi_list = xi_list_per[NE]
    n_gp    = n_gp_ele[NE]
    B_NE    = np.zeros((2 * n_gp, 6), dtype=np.float64)
    for i, xi in enumerate(xi_list):
        B_NE[2*i : 2*i + 2, :] = np.array([
            [-1.0/L_NE, 0, 0, 1.0/L_NE, 0, 0],
            [0, (-6.0 + 12.0 * xi)/L_NE**2, (-4.0 + 6.0 * xi)/L_NE,
             0, (6.0 - 12.0 * xi)/L_NE**2, (6.0 * xi - 2.0)/L_NE]
        ], dtype=np.float64)
    B_ELE_list.append(B_NE)

# ========================== Steel state arrays =================
shape_steel = (num_steel, n_cro)
strain_pre        = np.zeros(shape_steel, dtype=np.float64)
inc_strain_pre    = np.zeros(shape_steel, dtype=np.float64)
stress_pre        = np.zeros(shape_steel, dtype=np.float64)
strain_r          = np.zeros(shape_steel, dtype=np.float64)
stress_r          = np.zeros(shape_steel, dtype=np.float64)
strain_0          = np.full(shape_steel, strain0, dtype=np.float64)
stress_0          = np.full(shape_steel, stress0, dtype=np.float64)
R                 = np.full(shape_steel, R0, dtype=np.float64)
yield_status      = np.zeros(shape_steel, dtype=np.float64)
stiffness_pre     = np.full(shape_steel, E, dtype=np.float64)

# trial copies (CPU side for steel)
strain_pre_trial     = strain_pre.copy()
inc_strain_pre_trial = inc_strain_pre.copy()
stress_pre_trial     = stress_pre.copy()
strain_r_trial       = strain_r.copy()
stress_r_trial       = stress_r.copy()
strain_0_trial       = strain_0.copy()
stress_0_trial       = stress_0.copy()
R_trial              = R.copy()
yield_status_trial   = yield_status.copy()
stiffness_pre_trial  = stiffness_pre.copy()

# ========================== Concrete big arrays (host) ===================
# GPU memory layout: (n_cro, gp_concrete, n_fiber) - fiber varies fastest, gp next, cro slowest
# This keeps all fibers of each (cro, gp) contiguous in memory for parallel GPU access
shape_fiber = (n_cro, gp_concrete, n_fiber)  # GPU layout
shape_gp    = (n_cro, gp_concrete)           # GPU layout

F_prev   = np.zeros(shape_fiber, dtype=np.float64)
u_pl     = np.zeros(shape_fiber, dtype=np.float64)
u_pl_max = np.zeros(shape_fiber, dtype=np.float64)
u_pl_min = np.zeros(shape_fiber, dtype=np.float64)
d_c      = np.zeros(shape_fiber, dtype=np.float64)
d_t      = np.zeros(shape_fiber, dtype=np.float64)

# Initialize x_max, x_min: shape (n_cro, gp_concrete, n_fiber), core and cover use their own parameters
x_max = np.zeros(shape_fiber, dtype=np.float64)
x_min = np.zeros(shape_fiber, dtype=np.float64)
x_max[:, :num_core, :] = strain0_pos_core[None, None, :]
x_max[:, num_core:, :] = strain0_pos_cover[None, None, :]
x_min[:, :num_core, :] = strain0_neg_core[None, None, :]
x_min[:, num_core:, :] = strain0_neg_cover[None, None, :]

# Initialize threshold forces: core and cover use their own E0 and strain0 parameters
f_thre_max = np.zeros(shape_fiber, dtype=np.float64)
f_thre_min = np.zeros(shape_fiber, dtype=np.float64)
f_thre_max[:, :num_core, :] = E0       * strain0_pos_core[None, None, :]
f_thre_max[:, num_core:, :] = E0_cover * strain0_pos_cover[None, None, :]
f_thre_min[:, :num_core, :] = E0       * strain0_neg_core[None, None, :]
f_thre_min[:, num_core:, :] = E0_cover * strain0_neg_cover[None, None, :]

# Energy state variables (NEW for energy-based damage model)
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

# Upload scalar constants to constant memory (float32 for fiber computation)
cuda.memcpy_htod(mod.get_global("c_E0")[0],             np.float32(E0))
cuda.memcpy_htod(mod.get_global("c_E0_cover")[0],       np.float32(E0_cover))
cuda.memcpy_htod(mod.get_global("c_s_c")[0],            np.float32(s_c))
cuda.memcpy_htod(mod.get_global("c_s_t")[0],            np.float32(s_t))
cuda.memcpy_htod(mod.get_global("c_s_friction_pos")[0], np.float32(s_friction_pos))
cuda.memcpy_htod(mod.get_global("c_s_friction_neg")[0], np.float32(s_friction_neg))
cuda.memcpy_htod(mod.get_global("c_s_u_pl_pos")[0],     np.float32(s_u_pl_pos))
cuda.memcpy_htod(mod.get_global("c_s_u_pl_neg")[0],     np.float32(s_u_pl_neg))
cuda.memcpy_htod(mod.get_global("c_p_decay")[0],        np.float32(p_decay))

log("Constant memory uploaded (scalar seta_group parameters).")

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
cuda.memcpy_htod(d_y_concrete, y_concrete)         # No conversion, keep float64

# Allocate weights with double precision (preserve symmetry: sum(W1)≈0)
d_W0 = cuda.mem_alloc(W0.nbytes)  # float64
d_W1 = cuda.mem_alloc(W1.nbytes)  # float64
d_W2 = cuda.mem_alloc(W2.nbytes)  # float64
cuda.memcpy_htod(d_W0, W0)  # No conversion, keep float64
cuda.memcpy_htod(d_W1, W1)
cuda.memcpy_htod(d_W2, W2)

# Fiber parameter GPU buffers (float32, passed as kernel arguments)
# Core and cover each have a fully independent set of 5 fiber parameter arrays.
_f32 = np.dtype(np.float32).itemsize
d_gpu_strain0_pos_core    = cuda.mem_alloc(strain0_pos_core.size    * _f32)
d_gpu_strain0_neg_core    = cuda.mem_alloc(strain0_neg_core.size    * _f32)
d_gpu_alpha_pos_core      = cuda.mem_alloc(alpha_pos_core.size      * _f32)
d_gpu_alpha_neg_core      = cuda.mem_alloc(alpha_neg_core.size      * _f32)
d_gpu_strain_peak_pos_core  = cuda.mem_alloc(strain_peak_pos_core.size  * _f32)
d_gpu_W_total_pos_core    = cuda.mem_alloc(W_total_pos_core.size    * _f32)
d_gpu_W_total_neg_core    = cuda.mem_alloc(W_total_neg_core.size    * _f32)
d_gpu_f_peak_pos_core     = cuda.mem_alloc(f_peak_pos_core.size     * _f32)
d_gpu_strain0_pos_cover   = cuda.mem_alloc(strain0_pos_cover.size   * _f32)
d_gpu_strain0_neg_cover   = cuda.mem_alloc(strain0_neg_cover.size   * _f32)
d_gpu_alpha_pos_cover     = cuda.mem_alloc(alpha_pos_cover.size     * _f32)
d_gpu_alpha_neg_cover     = cuda.mem_alloc(alpha_neg_cover.size     * _f32)
d_gpu_strain_peak_pos_cover = cuda.mem_alloc(strain_peak_pos_cover.size * _f32)
d_gpu_W_total_pos_cover   = cuda.mem_alloc(W_total_pos_cover.size   * _f32)
d_gpu_W_total_neg_cover   = cuda.mem_alloc(W_total_neg_cover.size   * _f32)
d_gpu_f_peak_pos_cover    = cuda.mem_alloc(f_peak_pos_cover.size    * _f32)
cuda.memcpy_htod(d_gpu_strain0_pos_core,    strain0_pos_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_strain0_neg_core,    strain0_neg_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_alpha_pos_core,      alpha_pos_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_alpha_neg_core,      alpha_neg_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_strain_peak_pos_core,  strain_peak_pos_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_W_total_pos_core,    W_total_pos_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_W_total_neg_core,    W_total_neg_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_f_peak_pos_core,     f_peak_pos_core.astype(np.float32))
cuda.memcpy_htod(d_gpu_strain0_pos_cover,   strain0_pos_cover.astype(np.float32))
cuda.memcpy_htod(d_gpu_strain0_neg_cover,   strain0_neg_cover.astype(np.float32))
cuda.memcpy_htod(d_gpu_alpha_pos_cover,     alpha_pos_cover.astype(np.float32))
cuda.memcpy_htod(d_gpu_alpha_neg_cover,     alpha_neg_cover.astype(np.float32))
cuda.memcpy_htod(d_gpu_strain_peak_pos_cover, strain_peak_pos_cover.astype(np.float32))
cuda.memcpy_htod(d_gpu_W_total_pos_cover,   W_total_pos_cover.astype(np.float32))
cuda.memcpy_htod(d_gpu_W_total_neg_cover,   W_total_neg_cover.astype(np.float32))
cuda.memcpy_htod(d_gpu_f_peak_pos_cover,    f_peak_pos_cover.astype(np.float32))
log("Fiber parameter GPU buffers allocated (float32).")


# zero-fill fiber state device buffers (float32)
for dev, host in [
    (d_F_prev, F_prev), (d_u_pl, u_pl), (d_u_pl_min, u_pl_min), (d_u_pl_max, u_pl_max),
    (d_d_c, d_c), (d_d_t, d_t),
    (d_F_prev_trial, F_prev_trial), (d_u_pl_trial, u_pl_trial),
    (d_u_pl_min_trial, u_pl_min_trial), (d_u_pl_max_trial, u_pl_max_trial),
    (d_d_c_trial, d_c_trial), (d_d_t_trial, d_t_trial),
]:
    memset_zero(dev, host)

# Zero-fill float64 GP arrays (use full nbytes, not float32 size)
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

log("GPU global memory allocated.")

import threading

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
    # GP-major outputs (float64)
    d_u_trial, d_u_prev, d_STRESS_con, d_TAN_con,
    # Fiber parameter arrays (float32) — core and cover fully independent
    d_gpu_strain0_pos_core, d_gpu_strain0_neg_core,
    d_gpu_alpha_pos_core, d_gpu_alpha_neg_core,
    d_gpu_strain_peak_pos_core,
    d_gpu_W_total_pos_core, d_gpu_W_total_neg_core, d_gpu_f_peak_pos_core,
    d_gpu_strain0_pos_cover, d_gpu_strain0_neg_cover,
    d_gpu_alpha_pos_cover, d_gpu_alpha_neg_cover,
    d_gpu_strain_peak_pos_cover,
    d_gpu_W_total_pos_cover, d_gpu_W_total_neg_cover, d_gpu_f_peak_pos_cover,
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

# ========================== Steel constitutive thread ====================
RF_steel_add = np.zeros_like(RFORCES_cro, dtype=np.float64)
TM_steel_add = np.zeros_like(Tangent_modulus_cro, dtype=np.float64)

def compute_steel_thread(Dis_cro, RF_steel_add, TM_steel_add):
    for cro in range(n_cro):
        strain_00 = float(Dis_cro[2 * cro])
        zeta      = float(Dis_cro[2 * cro + 1])
        strain_steel_pts = (strain_00 - y_steel * zeta)

        for i in range(num_steel):
            sigma_s, Et_s, \
            strain_pre_trial[i, cro],  inc_strain_pre_trial[i, cro],  stress_pre_trial[i, cro], \
            strain_r_trial[i, cro],    stress_r_trial[i, cro], \
            strain_0_trial[i, cro],    stress_0_trial[i, cro], \
            R_trial[i, cro],           yield_status_trial[i, cro], \
            stiffness_pre_trial[i, cro] = f_steel_model(
                strain_steel_pts[i],
                strain_pre[i, cro], inc_strain_pre[i, cro], stress_pre[i, cro],
                strain0, stress0, E, b_E, R0, cR1, cR2, a1, a2, a3, a4,
                strain_r[i, cro],  stress_r[i, cro],
                strain_0[i, cro],  stress_0[i, cro],
                R[i, cro], yield_status[i, cro], stiffness_pre[i, cro]
            )

            diff_sigma = sigma_s
            diff_Et    = Et_s 

            RF_steel_add[2*cro + 0] += diff_sigma * As
            RF_steel_add[2*cro + 1] += (-y_steel[i]) * diff_sigma * As

            TM_steel_add[2*cro:2*cro+2, :] += diff_Et * As * np.array(
                [[ 1.0,        -y_steel[i]],
                 [-y_steel[i],  y_steel[i]**2]], dtype=np.float64
            )

# first warm-up sync & assembly
steel_thread = threading.Thread(target=compute_steel_thread, args=(Dis_cro, RF_steel_add, TM_steel_add))
steel_thread.start()
stream.synchronize()
# Receive GPU results directly in float64 (no type conversion needed)
cuda.memcpy_dtoh(RFORCES_cro, d_RFORCES_cro)
cuda.memcpy_dtoh(Tangent_modulus_cro, d_Tangent_modulus_cro)
steel_thread.join()

# Add steel contributions (both already in float64)
RFORCES_cro         += RF_steel_add
Tangent_modulus_cro += TM_steel_add




# === ST_STRUT Assembly (float64) ===
ST_STRUT = np.zeros((NDOF, NDOF), dtype=np.float64)

for NE in range(NELE):
    N1, N2 = NE, NE + 1
    NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))  # 6 DOFs
    FLAG  = NCODE > 0
    ST_ELE_local = np.zeros((6, 6), dtype=np.float64)

    for ic in range(n_gp_ele[NE]):
        idx = (cro_start[NE] + ic) * 2
        B   = B_ELE_list[NE][2*ic : 2*ic + 2, :]
        T   = Tangent_modulus_cro[idx:idx+2, :]
        ST_ELE_local += (L_ELE[NE] / 2.0) * w_ELE_per[NE][ic] * (B.T @ T @ B)

    for a in range(6):
        ia = NCODE[a] - 1
        if ia < 0: continue
        for b in range(6):
            ib = NCODE[b] - 1
            if ib < 0: continue
            ST_STRUT[ia, ib] += ST_ELE_local[a, b]

def update_material_state_from_trial():
    """
    Commit: copy trial → committed for concrete, recompute u_prev from current Dis_cro,
    and update steel committed states. Also push u_prev to device.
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

    # steel: commit host states
    strain_pre[:, :]         = strain_pre_trial
    inc_strain_pre[:, :]     = inc_strain_pre_trial
    stress_pre[:, :]         = stress_pre_trial
    strain_r[:, :]           = strain_r_trial
    stress_r[:, :]           = stress_r_trial
    strain_0[:, :]           = strain_0_trial
    stress_0[:, :]           = stress_0_trial
    R[:, :]                  = R_trial
    yield_status[:, :]       = yield_status_trial
    stiffness_pre[:, :]      = stiffness_pre_trial

update_material_state_from_trial()

# ========================== First load step (force control) ==============
N_load = 654500.0  # N
NLOADS_STRUT = np.zeros((NDOF,), dtype=np.float64)
axial_dof = IDOF[0, NNODE - 1]
NLOADS_STRUT[axial_dof - 1] = -N_load

# Initial guess from linear solve
VDISP = np.linalg.solve(ST_STRUT, NLOADS_STRUT)


max_iterations = 100
residual_tolerance = 1e-3

t_total = time.time()
log("\n[Pre-load 1: force control]")
for iteration in range(max_iterations):
    # 1) form Dis_cro from VDISP
    Dis_cro = np.zeros((2 * n_cro,), dtype=np.float64)
    for NE in range(NELE):
        N1, N2 = NE, NE + 1
        NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
        FLAG = NCODE > 0
        DISP_NE = np.zeros(6, dtype=np.float64)
        DISP_NE[FLAG] = VDISP[NCODE[FLAG] - 1]
        n_gp = n_gp_ele[NE]
        STRAIN_ELE = B_ELE_list[NE] @ DISP_NE
        n_fill = (n_gp - 1) * 2
        Dis_cro[cro_start[NE]*2 : cro_start[NE]*2 + n_fill] = STRAIN_ELE[:n_fill]
    Dis_cro[-2:] = STRAIN_ELE[-2:]

    # 2) copy Dis_cro to GPU
    cuda.memcpy_htod_async(d_Dis_cro, Dis_cro, stream)

    # 3) GPU concrete update + integration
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
        # GP-major outputs (float64)
        d_u_trial, d_u_prev, d_STRESS_con, d_TAN_con,
        # Fiber parameter arrays (float32) — core and cover fully independent
        d_gpu_strain0_pos_core, d_gpu_strain0_neg_core,
        d_gpu_alpha_pos_core, d_gpu_alpha_neg_core,
        d_gpu_strain_peak_pos_core,
        d_gpu_W_total_pos_core, d_gpu_W_total_neg_core, d_gpu_f_peak_pos_core,
        d_gpu_strain0_pos_cover, d_gpu_strain0_neg_cover,
        d_gpu_alpha_pos_cover, d_gpu_alpha_neg_cover,
        d_gpu_strain_peak_pos_cover,
        d_gpu_W_total_pos_cover, d_gpu_W_total_neg_cover, d_gpu_f_peak_pos_cover,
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

    # 4) steel thread
    RF_steel_add = np.zeros((2 * n_cro,), dtype=np.float64)
    TM_steel_add = np.zeros((2 * n_cro, 2), dtype=np.float64)
    steel_thread = threading.Thread(target=compute_steel_thread, args=(Dis_cro, RF_steel_add, TM_steel_add))
    steel_thread.start()

    # 5) sync GPU and download (directly to float64 arrays)
    stream.synchronize()
    cuda.memcpy_dtoh(RFORCES_cro, d_RFORCES_cro)
    cuda.memcpy_dtoh(Tangent_modulus_cro, d_Tangent_modulus_cro)

    # 6) wait steel
    steel_thread.join()

    # 7) sum steel contributions (both already in float64)
    RFORCES_cro         += RF_steel_add
    Tangent_modulus_cro += TM_steel_add

    # 8) assemble global system
    ST_STRUT = np.zeros((NDOF, NDOF), dtype=np.float64)
    ITE_RFORCES = np.zeros((NDOF,), dtype=np.float64)

    for NE in range(NELE):
        N1, N2 = NE, NE + 1
        NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
        FLAG = NCODE > 0
        ST_ELE_local = np.zeros((6, 6), dtype=np.float64)
        ITE_RFORCES_ELE = np.zeros(6, dtype=np.float64)

        for ic in range(n_gp_ele[NE]):
            idx = (cro_start[NE] + ic) * 2
            B = B_ELE_list[NE][2*ic : 2*ic + 2, :]
            T = Tangent_modulus_cro[idx:idx+2, :]
            RF= RFORCES_cro[idx:idx+2]
            ST_ELE_local  += (L_ELE[NE] / 2.0) * w_ELE_per[NE][ic] * (B.T @ T @ B)
            ITE_RFORCES_ELE += (L_ELE[NE] / 2.0) * w_ELE_per[NE][ic] * (B.T @ RF)

        for i in range(6):
            if not FLAG[i]: continue
            for j in range(6):
                if not FLAG[j]: continue
                ST_STRUT[NCODE[i]-1, NCODE[j]-1] += ST_ELE_local[i, j]
            ITE_RFORCES[NCODE[i]-1] += ITE_RFORCES_ELE[i]

    # 9) convergence
    res = NLOADS_STRUT - ITE_RFORCES
    res_norm = np.linalg.norm(res) / (np.linalg.norm(NLOADS_STRUT) + 1e-12)
    log(f"  iter {iteration+1:3d}: |R|={res_norm:.3e}")
    if res_norm < residual_tolerance:
        log(f"  CONV in {iteration+1} iters  |R|={res_norm:.3e}")
        update_material_state_from_trial()
        break

    # 10) Newton update
    delta = np.linalg.solve(ST_STRUT, res)
    VDISP += delta
else:
    raise RuntimeError(
        f"Pre-load 1 (axial load) did not converge after {max_iterations} iterations  |R|={res_norm:.3e}")

# ========================== Imposed displacement step ====================
dis_P = 1000.0
CIM_DIS = [NNODE, 2, dis_P]
w = IDOF[CIM_DIS[1] - 1, CIM_DIS[0] - 1]
NLOADS_STRUT[w - 1] = dis_P
VDISP = np.linalg.solve(ST_STRUT, NLOADS_STRUT)

log("\n[Pre-load 2: displacement control]")
for iteration in range(max_iterations):
    Dis_cro = np.zeros((2 * n_cro,), dtype=np.float64)
    for NE in range(NELE):
        N1, N2 = NE, NE + 1
        NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
        FLAG = NCODE > 0
        DISP_NE = np.zeros(6, dtype=np.float64)
        DISP_NE[FLAG] = VDISP[NCODE[FLAG] - 1]
        n_gp = n_gp_ele[NE]
        STRAIN_ELE = B_ELE_list[NE] @ DISP_NE
        n_fill = (n_gp - 1) * 2
        Dis_cro[cro_start[NE]*2 : cro_start[NE]*2 + n_fill] = STRAIN_ELE[:n_fill]
    Dis_cro[-2:] = STRAIN_ELE[-2:]

    cuda.memcpy_htod_async(d_Dis_cro, Dis_cro, stream)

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
        # GP-major outputs (float64)
        d_u_trial, d_u_prev, d_STRESS_con, d_TAN_con,
        # Fiber parameter arrays (float32) — core and cover fully independent
        d_gpu_strain0_pos_core, d_gpu_strain0_neg_core,
        d_gpu_alpha_pos_core, d_gpu_alpha_neg_core,
        d_gpu_strain_peak_pos_core,
        d_gpu_W_total_pos_core, d_gpu_W_total_neg_core, d_gpu_f_peak_pos_core,
        d_gpu_strain0_pos_cover, d_gpu_strain0_neg_cover,
        d_gpu_alpha_pos_cover, d_gpu_alpha_neg_cover,
        d_gpu_strain_peak_pos_cover,
        d_gpu_W_total_pos_cover, d_gpu_W_total_neg_cover, d_gpu_f_peak_pos_cover,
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

    RF_steel_add = np.zeros((2 * n_cro,), dtype=np.float64)
    TM_steel_add = np.zeros((2 * n_cro, 2), dtype=np.float64)
    steel_thread = threading.Thread(target=compute_steel_thread, args=(Dis_cro, RF_steel_add, TM_steel_add))
    steel_thread.start()

    stream.synchronize()
    cuda.memcpy_dtoh(RFORCES_cro, d_RFORCES_cro)
    cuda.memcpy_dtoh(Tangent_modulus_cro, d_Tangent_modulus_cro)

    steel_thread.join()

    RFORCES_cro         += RF_steel_add
    Tangent_modulus_cro += TM_steel_add

    ST_STRUT = np.zeros((NDOF, NDOF), dtype=np.float64)
    ITE_RFORCES = np.zeros((NDOF,), dtype=np.float64)

    for NE in range(NELE):
        N1, N2 = NE, NE + 1
        NCODE = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
        FLAG = NCODE > 0
        ST_ELE_local = np.zeros((6, 6), dtype=np.float64)
        ITE_RFORCES_ELE = np.zeros(6, dtype=np.float64)

        for ic in range(n_gp_ele[NE]):
            idx = (cro_start[NE] + ic) * 2
            B = B_ELE_list[NE][2*ic : 2*ic + 2, :]
            T = Tangent_modulus_cro[idx:idx+2, :]
            RF= RFORCES_cro[idx:idx+2]
            ST_ELE_local  += (L_ELE[NE] / 2.0) * w_ELE_per[NE][ic] * (B.T @ T @ B)
            ITE_RFORCES_ELE += (L_ELE[NE] / 2.0) * w_ELE_per[NE][ic] * (B.T @ RF)

        for i in range(6):
            if not FLAG[i]: continue
            for j in range(6):
                if not FLAG[j]: continue
                ST_STRUT[NCODE[i]-1, NCODE[j]-1] += ST_ELE_local[i, j]
            ITE_RFORCES[NCODE[i]-1] += ITE_RFORCES_ELE[i]

    res = NLOADS_STRUT - ITE_RFORCES
    res_norm = np.linalg.norm(res) / (np.linalg.norm(NLOADS_STRUT) + 1e-12)
    log(f"  iter {iteration+1:3d}: |R|={res_norm:.3e}")
    if res_norm < residual_tolerance:
        log(f"  CONV in {iteration+1} iters  |R|={res_norm:.3e}")
        update_material_state_from_trial()
        break

    delta = np.linalg.solve(ST_STRUT, res)
    VDISP += delta
else:
    raise RuntimeError(
        f"Pre-load 2 (lateral reference load) did not converge after {max_iterations} iterations  |R|={res_norm:.3e}")

# ========================== Cyclic/displacement history ==================
data = np.loadtxt(os.path.join(_HERE, 'utils', 'c815.txt'))
xx1 = data[:, 0] * 25.4
yy1 = data[:, 1] * 4.44822

def _amp_cycles(A, n_cycles=3):
    A = int(round(A))
    up   = np.arange(1,     A + 1,      dtype=np.float64)
    down = np.arange(A - 1, -A - 1, -1, dtype=np.float64)
    back = np.arange(-A + 1, 1,         dtype=np.float64)
    return np.tile(np.concatenate([up, down, back]), n_cycles)

_base_amps = np.array([4, 15, 45, 89, 133, 178, 267, 445], dtype=np.float64)
load_cycles = np.concatenate([[0.0]] + [_amp_cycles(0.6 * A) for A in _base_amps])

# ---- identify snapshot steps: positive peak of the last cycle at each amplitude ----
_lc = load_cycles
_reversal_steps = []
for _i in range(1, len(_lc) - 1):
    _pd = np.sign(_lc[_i] - _lc[_i - 1])
    _nd = np.sign(_lc[_i + 1] - _lc[_i])
    if _pd != 0 and _nd != 0 and _pd != _nd:
        _reversal_steps.append(_i)
if not _reversal_steps or _reversal_steps[-1] != len(_lc) - 1:
    _reversal_steps.append(len(_lc) - 1)

# 6 amplitudes × 2 cycles → 4 reversals per amplitude
# last cycle peaks: reversal index 4k+2 (pos) and 4k+3 (neg) for amplitude k
_snap_info = {}  # step_idx -> amp_idx
for _k in range(len(_base_amps)):
    _idx = 6 * _k + 4
    if _idx < len(_reversal_steps):
        _s = _reversal_steps[_idx]
        if _lc[_s] > 0:
            _snap_info[_s] = _k
snapshot_steps = set(_snap_info)

log(f"Reversal count: {len(_reversal_steps)}")
log(f"Snapshot steps ({len(snapshot_steps)}): {sorted(snapshot_steps)}")
log(f"Snapshot displacements: {[round(float(_lc[s]), 1) for s in sorted(snapshot_steps)]}")

_damage_snapshots = []

def _take_damage_snapshot(_ii, _disp_mm, _force_N):
    _amp_idx = _snap_info[_ii]
    _dc_dev = np.empty(shape_fiber, dtype=np.float32)
    cuda.memcpy_dtoh(_dc_dev, d_d_c)
    _dc_avg = _dc_dev.mean(axis=2).astype(np.float64)   # (n_cro, gp_concrete)
    _damage_snapshots.append({
        'step':      _ii,
        'amp_idx':   _amp_idx,
        'disp_mm':   _disp_mm,
        'force_kN':  _force_N * 1e-3,
        'd_c_avg':   _dc_avg,
    })
    log(f"  [SNAPSHOT] amp={_amp_idx} pos "
        f"disp={_disp_mm:+.2f}mm F={_force_N*1e-3:+.1f}kN")

F_ref_inc = dis_P
Dis_ref_inc = float(VDISP[w - 1])

F_OUT = np.zeros(len(load_cycles) + 1, dtype=np.float64)
x_dis = np.zeros(len(load_cycles) + 1, dtype=np.float64)
F_OUT[1] = ITE_RFORCES[w - 1]
x_dis[1] = VDISP[w - 1]
x_prev = VDISP[w - 1]
F_OUT0 = F_OUT[1]

count_steel_strain = np.zeros((num_steel, len(load_cycles) + 1))
count_steel_stress = np.zeros((num_steel, len(load_cycles) + 1))

count_steel_strain[:, 0] = strain_pre[:, 0]
count_steel_stress[:, 0] = stress_pre[:, 0]

# ========================== Sub-stepping helpers =========================
MAX_BISECT = 3   # allow up to 2^MAX_BISECT sub-steps per original step

def _do_nr_arc(x_from, x_to, label=""):
    """
    Run one arc-length predictor + N-R corrector attempt from x_from to x_to.
    Reads module-level: VDISP, NLOADS_STRUT, ST_STRUT, F_OUT0, w, F_ref_inc.
    Writes: VDISP (in-place +=), NLOADS_STRUT[w-1], ST_STRUT (global reassign).
    GPU committed state must already reflect x_from on entry.
    Returns True and commits on convergence; False and does NOT commit otherwise.
    """
    global ST_STRUT, VDISP, RFORCES_cro, Tangent_modulus_cro

    # --- Predictor ---
    _NLOADS_inc        = np.zeros(NDOF, dtype=np.float64)
    _NLOADS_inc[w - 1] = F_ref_inc
    _VDISP_inc         = np.linalg.solve(ST_STRUT, _NLOADS_inc)
    _par               = (x_to - x_from) / _VDISP_inc[w - 1]
    VDISP             += _par * _VDISP_inc
    NLOADS_STRUT[w - 1] = _par * F_ref_inc + F_OUT0

    for _it in range(max_iterations):
        # 1) form Dis_cro from current VDISP
        _Dis_cro = np.zeros(2 * n_cro, dtype=np.float64)
        for NE in range(NELE):
            N1, N2 = NE, NE + 1
            NCODE      = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
            FLAG       = NCODE > 0
            DISP_NE    = np.zeros(6, dtype=np.float64)
            DISP_NE[FLAG] = VDISP[NCODE[FLAG] - 1]
            n_gp       = n_gp_ele[NE]
            STRAIN_ELE = B_ELE_list[NE] @ DISP_NE
            n_fill     = (n_gp - 1) * 2
            _Dis_cro[cro_start[NE]*2 : cro_start[NE]*2 + n_fill] = STRAIN_ELE[:n_fill]
        _Dis_cro[-2:] = STRAIN_ELE[-2:]

        # 2) GPU concrete update + integration
        cuda.memcpy_htod_async(d_Dis_cro, _Dis_cro, stream)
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
            d_gpu_strain0_pos_core, d_gpu_strain0_neg_core,
            d_gpu_alpha_pos_core, d_gpu_alpha_neg_core,
            d_gpu_strain_peak_pos_core,
            d_gpu_W_total_pos_core, d_gpu_W_total_neg_core, d_gpu_f_peak_pos_core,
            d_gpu_strain0_pos_cover, d_gpu_strain0_neg_cover,
            d_gpu_alpha_pos_cover, d_gpu_alpha_neg_cover,
            d_gpu_strain_peak_pos_cover,
            d_gpu_W_total_pos_cover, d_gpu_W_total_neg_cover, d_gpu_f_peak_pos_cover,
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

        # 3) steel thread (parallel with GPU)
        _RF_steel = np.zeros(2 * n_cro, dtype=np.float64)
        _TM_steel = np.zeros((2 * n_cro, 2), dtype=np.float64)
        _t = threading.Thread(target=compute_steel_thread, args=(_Dis_cro, _RF_steel, _TM_steel))
        _t.start()
        stream.synchronize()
        cuda.memcpy_dtoh(RFORCES_cro,         d_RFORCES_cro)
        cuda.memcpy_dtoh(Tangent_modulus_cro, d_Tangent_modulus_cro)
        _t.join()
        RFORCES_cro         += _RF_steel
        Tangent_modulus_cro += _TM_steel

        # 4) assemble global stiffness and internal forces
        ST_STRUT      = np.zeros((NDOF, NDOF), dtype=np.float64)
        _ITE_RFORCES  = np.zeros(NDOF,         dtype=np.float64)
        for NE in range(NELE):
            N1, N2 = NE, NE + 1
            NCODE  = np.concatenate((IDOF[:, N1], IDOF[:, N2]))
            FLAG   = NCODE > 0
            _ST_ELE = np.zeros((6, 6), dtype=np.float64)
            _RF_ELE = np.zeros(6,      dtype=np.float64)
            for ic in range(n_gp_ele[NE]):
                idx  = (cro_start[NE] + ic) * 2
                B    = B_ELE_list[NE][2*ic : 2*ic + 2, :]
                T    = Tangent_modulus_cro[idx:idx+2, :]
                RF   = RFORCES_cro[idx:idx+2]
                _ST_ELE += (L_ELE[NE]/2.) * w_ELE_per[NE][ic] * (B.T @ T @ B)
                _RF_ELE += (L_ELE[NE]/2.) * w_ELE_per[NE][ic] * (B.T @ RF)
            for i in range(6):
                if not FLAG[i]: continue
                for j in range(6):
                    if not FLAG[j]: continue
                    ST_STRUT[NCODE[i]-1, NCODE[j]-1] += _ST_ELE[i, j]
                _ITE_RFORCES[NCODE[i]-1] += _RF_ELE[i]

        # 5) convergence check
        _res      = NLOADS_STRUT - _ITE_RFORCES
        _res_norm = np.linalg.norm(_res) / (np.linalg.norm(NLOADS_STRUT) + 1e-12)

        if _res_norm < residual_tolerance:
            if _it > 2:
                log(f"  {label} CONV in {_it+1} iters  |R|={_res_norm:.3e}")
            update_material_state_from_trial()
            return True

        if _it + 1 == max_iterations:
            log(f"  {label}: NOT CONV after {max_iterations} iters  |R|={_res_norm:.3e}")
            return False

        # 6) arc-length corrector
        _d_T = scipy.linalg.solve(ST_STRUT, _NLOADS_inc)
        _d_R = scipy.linalg.solve(ST_STRUT, _res)
        _dp  = -_d_R[w - 1] / _d_T[w - 1]
        NLOADS_STRUT[w - 1] += _dp * F_ref_inc
        VDISP += _dp * _d_T + _d_R

    return False  # unreachable, but keeps linters happy


def _advance_bisect(x_from, x_to, label, depth=0):
    """
    Advance structural state from x_from to x_to using arc-length N-R.
    On non-convergence, bisects the increment and retries recursively
    up to MAX_BISECT levels (i.e. at most 2^MAX_BISECT sub-steps).
    After the last bisection level, accepts the unconverged trial state
    with a warning so that subsequent steps remain consistent.
    Returns True if fully converged, False if gave up after bisection.
    """
    global F_OUT0, ST_STRUT

    # Save CPU state at entry so we can revert on failure
    _VDISP_save    = VDISP.copy()
    _NLOADS_w_save = NLOADS_STRUT[w - 1]
    _ST_save       = ST_STRUT.copy()

    ok = _do_nr_arc(x_from, x_to, label)

    if ok:
        F_OUT0 = NLOADS_STRUT[w - 1]   # update reference force for next predictor
        return True

    # ---- Not converged ----
    if depth >= MAX_BISECT:
        # Bisection limit: accept best-effort trial to keep states consistent
        log(f"  {label}: bisection limit ({2**MAX_BISECT} sub-steps) reached — "
            f"committing best-effort trial state")
        update_material_state_from_trial()
        F_OUT0 = NLOADS_STRUT[w - 1]
        return False

    # Revert CPU state to entry and split the increment in two
    VDISP[:]            = _VDISP_save
    NLOADS_STRUT[w - 1] = _NLOADS_w_save
    ST_STRUT            = _ST_save

    x_mid = 0.5 * (x_from + x_to)
    log(f"  {label}: not converged — bisecting (depth {depth+1}): "
        f"[{x_from:.2f}→{x_mid:.2f}] + [{x_mid:.2f}→{x_to:.2f}] mm")

    ok1 = _advance_bisect(x_from, x_mid, label + "↓", depth + 1)
    if not ok1:
        # First half failed even after deeper bisection — give up on full step
        return False

    ok2 = _advance_bisect(x_mid, x_to, label + "↑", depth + 1)
    return ok2


log("\n" + "=" * 60)
log(f"CYCLIC ANALYSIS  ({len(load_cycles)-1} load steps)")
log("=" * 60)
t_cyc = time.perf_counter()

for ii in range(1, len(load_cycles)):
    t_step = time.perf_counter()

    ok = _advance_bisect(x_prev, load_cycles[ii], f"Step {ii:4d}")
    if not ok:
        log(f"  Step {ii:4d}: WARNING — bisection exhausted, "
            f"results from here may be inaccurate")

    if ii % 10 == 0:
        log(f"  Step {ii:4d} | d={VDISP[w-1]:+8.3f} mm | "
            f"F={NLOADS_STRUT[w-1]/1e3:+7.2f} kN | "
            f"{(time.perf_counter()-t_step)*1000:.0f}ms")

    x_dis[ii + 1] = VDISP[w - 1]
    F_OUT[ii + 1] = NLOADS_STRUT[w - 1]
    F_OUT0        = F_OUT[ii + 1]
    x_prev        = x_dis[ii + 1]

    if ii in snapshot_steps:
        _take_damage_snapshot(ii, VDISP[w - 1], NLOADS_STRUT[w - 1])

    count_steel_strain[:, ii + 1] = strain_pre[:, 0]
    count_steel_stress[:, ii + 1] = stress_pre[:, 0]

log(f"\nTotal cyclic analysis time: {time.perf_counter()-t_cyc:.1f} s")

# ========================== Save damage snapshots ========================
if _damage_snapshots:
    _save_data = {}
    for _snap in _damage_snapshots:
        _key = f"amp{_snap['amp_idx']}"
        _save_data[_key + '_d_c_avg']  = _snap['d_c_avg']
        _save_data[_key + '_disp_mm']  = np.array([_snap['disp_mm']])
        _save_data[_key + '_force_kN'] = np.array([_snap['force_kN']])
    _snap_path = os.path.join(_RESULTS, 'damage_snapshots.npz')
    np.savez(_snap_path, **_save_data)
    log(f"Damage snapshots saved: {_snap_path}  ({len(_damage_snapshots)} snapshots)")

# ========================== Save results to txt ==========================
out_data = np.column_stack([x_dis, F_OUT * 1e-3])
np.savetxt(os.path.join(_RESULTS, 'lehman_rc_pier_force_disp_pycuda.txt'), out_data, fmt='%.6f')
log("Results saved to results/lehman_rc_pier_force_disp_pycuda.txt")
log(f"\nTotal analysis time: {time.time()-t_total:.1f} s")

# ========================== Plot ========================================
F = F_OUT * 1e-3
x = x_dis

plt.figure()
plt.plot(x, F, 'k--', linewidth=1.5, label='Numerical')
plt.plot(xx1 * 0.6, yy1, 'b-', linewidth=0.5, label='Experimental')
plt.xlabel('Midspan deflection / mm', fontsize=20)
plt.ylabel('Load P / kN', fontsize=20)
plt.legend(fontsize=20)
plt.grid(True)
plt.savefig(os.path.join(_RESULTS, 'lehman_rc_pier_force_disp.png'), dpi=150, bbox_inches='tight')
plt.show()
