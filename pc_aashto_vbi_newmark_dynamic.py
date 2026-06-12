"""
pc_aashto_vbi_newmark_dynamic.py  --  VBI dynamic analysis, TWO-LAYER model (GPU only)
=================================================================================
New self-contained pipeline (does NOT modify any existing file, GPU mode only):

  * Girder layer : nonlinear GPU damage fibre section (+ prestress steel).
  * Deck   layer : elastic, separate layer, partial-composite shear-slip
                   interface (stiffness k_s) -> NOT forced full-composite.
  * Bearings     : fixed (left) + expansion (right, k_x, arch), engage Phase 1B.
  * Lane on G5   : moving_load_aashto (already corrected to straddle G5).
  * Monitor S4   : G4, 0.305 m off mid-span; strain read from GPU, deflection
                   interpolated; compared to Deng & Cai field data.

Rayleigh damping is re-calibrated automatically from the 2-layer composite
tangent at equilibrium.

k_s (interface) is the partial-composite calibration knob (top of file).
"""

import numpy as np
import scipy.linalg as sla
import os, time

_HERE    = os.path.dirname(os.path.abspath(__file__))
_RESULTS = os.path.join(_HERE, 'results')
os.makedirs(_RESULTS, exist_ok=True)
LOG_FILE = os.path.join(_RESULTS, 'aashto_vbi_run.log')
log_fh   = open(LOG_FILE, 'w', buffering=1, encoding='utf-8')

def log(msg):
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        print(msg.encode('ascii', 'replace').decode('ascii'), flush=True)
    log_fh.write(msg + '\n')

from utils import model_composite as m2
from utils import model_aashto as ga
from utils.section_aashto import (
    gp_concrete, y_gp, z_gp, W0, W1, W2, W3, W4, W5,
    y_steel_c, z_steel_c, eps_init, As_strand, E_steel, num_steel,
)
from utils.gpu_section_aashto import GpuSectionManagerAashto
from utils.construction_composite import run_construction_composite
from utils import moving_load_aashto as ml
from utils.moving_load_aashto import build_load_vector, vehicle_on_bridge, vehicle_head_pos

# ===================================================================== #
#  Parameters                                                           #
# ===================================================================== #
# Two updated parameter sets (following Deng & Cai's dual-criterion approach):
#   'A' = stiffer set, matches the measured STRAIN      (deck E=35 GPa, h=260)
#   'B' = softer  set, matches the (sand-inflated) DEFLECTION
#         (deck E=24.77 GPa = Deng & Cai's deflection-updated value, h=200)
# Both share k_s / fs / composite-T / lane-on-G5; they differ only in deck E & h.
PARAM_SET  = os.environ.get('PARAM_SET', 'A').strip().upper()   # 'A' (strain) or 'B' (displacement); env-overridable for HPC
_SETS = {
    'A': dict(E_deck=35000.0, h_deck=260.0),   # -> strain ~33 microstrain (vs exp 30)
    'B': dict(E_deck=24770.0, h_deck=200.0),   # -> deflection ~-1.8 mm (vs exp -1.79)
}
E_DECK_VAL = _SETS[PARAM_SET]['E_deck']
H_DECK_VAL = _SETS[PARAM_SET]['h_deck']

K_S        = 1.0e5      # interface shear-slip stiffness per node (partial composite -> eps/delta)
K_X        = 300.0e3    # bearing longitudinal stiffness (expansion end)
FS         = 4.0        # transverse deck-strip vertical-stiffness amplifier (1D->2D plate)
COMP_T_BEFF = 1000.0    # composite-T diaphragm deck-flange width (mm); None = bare web
LANE_CENTRED_G5 = True  # centre the vehicle on G5 (symmetric) instead of Fig-9 asymmetric
dt         = 0.01
TotalTime  = 2.5
N_steps    = int(TotalTime / dt)
xi         = 0.02
beta_nm, gamma_nm = 0.25, 0.50
MAX_NR     = 15
TOL_NR     = 1.0e-5
NR_FORCE_ABS_TOL = 200.0
OUT_FILE   = os.path.join(_RESULTS, f"aashto_vbi_s4_set{PARAM_SET}.txt")

log("=" * 70)
log(f"  TWO-LAYER VBI  (GPU)   PARAM_SET={PARAM_SET}  "
    f"(deck E={E_DECK_VAL:.0f} MPa, h={H_DECK_VAL:.0f} mm)")
log(f"  k_s={K_S:.2e}  k_x={K_X:.2e}  fs={FS}  comp_T_beff={COMP_T_BEFF}  dt={dt}s")
log("=" * 70)

# Vehicle centred on G5 (symmetric lever rule) -- runtime override of the lane
# fractions (does NOT modify moving_load_aashto.py).  Fig-9 shows the axle ~0.5 m
# off G5; within the figure's precision we centre it on G5 so G4 carries less.
if LANE_CENTRED_G5:
    ml.LANE_FRAC = {ml.G5: 0.577, ml.G4: 0.211, ml.G6: 0.211}
    log(f"[Load] lane centred on G5: LANE_FRAC={ml.LANE_FRAC}")

a0 = 1.0 / (beta_nm * dt**2);  a1 = gamma_nm / (beta_nm * dt)
a2 = 1.0 / (beta_nm * dt);     a3 = 1.0 / (2 * beta_nm) - 1.0
a4 = gamma_nm / beta_nm - 1.0; a5 = dt * (gamma_nm / (2 * beta_nm) - 1.0)

# ===================================================================== #
#  GPU (girder only: deck NOT activated, gp_deck = 0)                    #
# ===================================================================== #
gpu = GpuSectionManagerAashto(
    n_cro=ga.n_cro, gp_concrete=gp_concrete, num_core=gp_concrete,
    y_gp=y_gp, z_gp=z_gp, W0=W0, W1=W1, W2=W2, W3=W3, W4=W4, W5=W5,
    y_steel_c=y_steel_c, z_steel_c=z_steel_c, eps_init=eps_init,
    As_strand=As_strand, E_steel=E_steel, n_steel=num_steel, verbose=False)

# ===================================================================== #
#  2-layer elastic matrices (constant)                                  #
# ===================================================================== #
m2.set_deck_properties(E_DECK_VAL, H_DECK_VAL)   # override deck E / thickness
K_deck_long = m2.build_K_deck_long()
K_trans2    = m2.build_K_trans2(fs=FS, comp_t_beff=COMP_T_BEFF)
K_interface = m2.build_K_interface(K_S)
K_bearing2  = m2.build_K_bearing2(K_X)
K_ref2      = m2.build_K_ref2(K_deck_long, K_trans2, K_interface)
M2          = m2.build_M2()
K_ref2_d    = K_ref2.toarray()

# ===================================================================== #
#  Construction (Phase 1A girder -> Phase 1B partial composite)         #
# ===================================================================== #
con = run_construction_composite(gpu, k_s=K_S, k_x=K_X, fs=FS,
                              comp_t_beff=COMP_T_BEFF, verbose=True)
U_eq2  = con.U_eq2
U2_ref = con.U2_ref
K_2nd  = con.K_2nd
K_2nd_d = K_2nd.toarray()
disp_0 = con.disp_0

# equilibrium fibre state
hD_eq = m2.compute_dis_cro2(U_eq2)
sF_eq, sK_eq = gpu.update(hD_eq)
# reference strain = AVERAGE over the gauge footprint (a few cross-sections)
strain_0 = m2.s4m_strain_from_gpu(gpu)
log(f"[S4 ref] disp_0={disp_0:.4f} mm  strain_0={strain_0:.3f} microstrain "
    f"(avg over {len(m2.S4M_AVG_CROS)} sections, k_s={K_S:.2e})")
ff_eq = m2.girder_fiber_force(sF_eq, U_eq2)
# second-stage force balanced at equilibrium: ff_eq + K_2nd*(U_eq-U_ref) ~ P_dead
f2nd_eq = K_2nd_d @ (U_eq2 - U2_ref)

# ===================================================================== #
#  Rayleigh: re-calibrate from the 2-layer composite tangent at eq      #
# ===================================================================== #
K_eq = np.zeros((m2.N2, m2.N2))
K_eq[:m2.NG, :m2.NG] = m2.girder_fiber_tangent_block(sK_eq, U_eq2)
K_eq += K_2nd_d
K_eq = 0.5 * (K_eq + K_eq.T)
vals, vecs = sla.eigh(K_eq, np.diag(M2))
order = np.argsort(np.abs(vals)); vals = np.abs(vals[order]); vecs = vecs[:, order]
freqs = np.sqrt(vals) / (2 * np.pi)
# classify vertical-dominant modes (girder Uy energy fraction)
gd = ga.free_idx % 6
uy_mask = np.zeros(m2.N2, dtype=bool); uy_mask[:m2.NG] = (gd == 1)
vert = [k for k in range(min(15, len(freqs)))
        if np.sum(vecs[uy_mask, k]**2) / max(np.sum(vecs[:, k]**2), 1e-30) > 0.5]
iv1, iv2 = vert[0], vert[3] if len(vert) >= 4 else vert[-1]
w1, w2 = 2*np.pi*freqs[iv1], 2*np.pi*freqs[iv2]
a0_ray = 2.0 * xi * w1 * w2 / (w1 + w2)
a1_ray = 2.0 * xi / (w1 + w2)
C_M = a0_ray * M2
log(f"[Modal] vertical modes f1={freqs[iv1]:.3f}Hz f2={freqs[iv2]:.3f}Hz "
    f"-> w1={w1:.2f} w2={w2:.2f} rad/s")
log(f"[Rayleigh] a0={a0_ray:.4e} a1={a1_ray:.4e} (xi={xi})")

# ===================================================================== #
#  Time integration (incremental dU2 = U2 - U_eq2)                      #
# ===================================================================== #
dU = np.zeros(m2.N2); dV = np.zeros(m2.N2); dA = np.zeros(m2.N2)
sF_cached, sK_cached = sF_eq, sK_eq
hD_cached = hD_eq
results = []
t_wall = time.time()
vehicle_on = True; t_exit = None
_nr_tot = 0; _nsteps = 0

log(f"\n[Phase 2] 2-layer Newmark full-NR  MAX_NR={MAX_NR}  TOL={TOL_NR:.0e}")
log(f"  {'k':>4s} {'t':>6s} {'x_head':>9s} {'incr':>9s} {'total':>9s} {'eps':>8s} {'nr':>3s}  wall")
log("-" * 78)

for k in range(N_steps + 1):
    t = k * dt
    disp_incr  = m2.compute_S4m_disp2(dU)
    disp_total = disp_0 + disp_incr
    strain_mic = m2.s4m_strain_from_gpu(gpu) - strain_0   # gauge-footprint average
    results.append((t, disp_incr, disp_total, strain_mic))

    if k % 25 == 0:
        xh = vehicle_head_pos(t)
        ons = "ON " if vehicle_on_bridge(t) else "OFF"
        log(f"  {k:4d} {t:6.3f} {xh:7.2f}m[{ons}] incr={disp_incr:+8.4f} "
            f"tot={disp_total:+8.4f} eps={strain_mic:+7.2f} NR~{_nr_tot//max(_nsteps,1)} "
            f"[{time.time()-t_wall:.0f}s]")
    if k == N_steps:
        break

    # external vehicle load (girder nodes -> embed N2)
    P2 = np.zeros(m2.N2)
    if vehicle_on_bridge(t + dt):
        P2[:m2.NG] = build_load_vector(t + dt)
    else:
        if vehicle_on and t_exit is None:
            t_exit = t + dt; vehicle_on = False
            log(f"  *** vehicle cleared bridge at t={t_exit:.3f}s ***")

    hist = a1 * dU + a4 * dV + a5 * dA
    P_eff = (P2 + M2 * (a0 * dU + a2 * dV + a3 * dA)
             + C_M * hist + a1_ray * (K_ref2_d @ hist))

    dU_it = dU.copy()
    sF_it, sK_it = sF_cached, sK_cached
    converged = False; delta = np.zeros(m2.N2); nr_it = 0
    for nr_it in range(MAX_NR):
        U2_it = U_eq2 + dU_it
        ff_it = m2.girder_fiber_force(sF_it, U2_it)
        R = (P_eff + ff_eq - ff_it
             - (a0 * M2 + a1 * C_M) * dU_it
             - a1 * a1_ray * (K_ref2_d @ dU_it)
             - K_2nd_d @ dU_it)
        nr = np.linalg.norm(R)
        nd = (np.linalg.norm(delta) / max(np.linalg.norm(dU_it), 1.0)) if nr_it > 0 else 1.0
        if nr < max(NR_FORCE_ABS_TOL, TOL_NR * max(np.linalg.norm(P_eff), 1.0)) and \
           (nr_it == 0 or nd < TOL_NR or nr < NR_FORCE_ABS_TOL):
            converged = True; break
        Ktan = np.zeros((m2.N2, m2.N2))
        Ktan[:m2.NG, :m2.NG] = m2.girder_fiber_tangent_block(sK_it, U2_it)
        Ktan += K_2nd_d + a1 * a1_ray * K_ref2_d + np.diag(a0 * M2 + a1 * C_M)
        delta = sla.solve(Ktan, R, assume_a='pos')
        dU_it += delta
        hD_it = m2.compute_dis_cro2(U_eq2 + dU_it)
        sF_it, sK_it = gpu.update(hD_it)
    if not converged:
        log(f"  [k={k}] NR not converged, |R|={nr:.3e}")
    _nr_tot += nr_it + 1; _nsteps += 1

    if converged and nr_it == 0:
        hD_it = m2.compute_dis_cro2(U_eq2 + dU_it)
        sF_it, sK_it = gpu.update(hD_it)
    gpu.commit()
    sF_cached, sK_cached = sF_it, sK_it
    hD_cached = m2.compute_dis_cro2(U_eq2 + dU_it)
    dU_new = dU_it

    dA_new = a0 * (dU_new - dU) - a2 * dV - a3 * dA
    dV_new = dV + dt * ((1 - gamma_nm) * dA + gamma_nm * dA_new)
    dU, dV, dA = dU_new, dV_new, dA_new

# ===================================================================== #
#  Save + plot + compare to experiment                                  #
# ===================================================================== #
results = np.array(results)
np.savetxt(OUT_FILE, results, fmt="%.6f",
           header="t(s)  disp_incr(mm)  disp_total(mm)  strain(microstrain)", comments="")
log(f"\nSaved: {OUT_FILE}")
log(f"Peak incr disp: {results[:,1].min():.4f} mm @ t={results[results[:,1].argmin(),0]:.3f}s")
log(f"Peak strain   : {results[:,3].max():.2f} microstrain @ t={results[results[:,3].argmax(),0]:.3f}s")
log(f"wall: {time.time()-t_wall:.0f}s")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
exp_d = os.path.join(_HERE, 'exp', 'vbi_deng_exp_displace.txt')
exp_s = os.path.join(_HERE, 'exp', 'vbi_deng_exp_strain.txt')
fig, ax = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
fig.suptitle(f"2-layer Set {PARAM_SET} (deck E={E_DECK_VAL/1000:.1f}GPa h={H_DECK_VAL:.0f}mm, "
             f"k_s={K_S:.1e}) vs Deng&Cai  |  S4=G4, lane on G5", fontsize=10)
ax[0].plot(results[:,0], results[:,1], 'r-', lw=2, label=f"Sim ΔU peak {results[:,1].min():.3f} mm")
if os.path.exists(exp_d):
    ed = np.loadtxt(exp_d); ax[0].plot(ed[:,0], ed[:,1], 'ko--', ms=4, lw=1.2,
        label=f"Exp peak {ed[:,1].min():.3f} mm")
ax[0].set_xlim(0, 1.5); ax[0].set_ylabel("ΔU (mm)"); ax[0].grid(alpha=.3); ax[0].legend(); ax[0].set_title("Displacement")
ax[1].plot(results[:,0], results[:,3], 'm-', lw=2, label=f"Sim peak {results[:,3].max():.2f} με")
if os.path.exists(exp_s):
    es = np.loadtxt(exp_s); ax[1].plot(es[:,0], es[:,1], 'ko--', ms=4, lw=1.2,
        label=f"Exp peak {es[:,1].max():.2f} με")
    r = results[:,3].max()/es[:,1].max(); ax[1].set_title(f"Strain  Sim/Exp={r:.2f}")
ax[1].set_xlim(0, 1.5); ax[1].set_ylabel("Δε (με)"); ax[1].set_xlabel("Time (s)"); ax[1].grid(alpha=.3); ax[1].legend()
plt.tight_layout()
out_png = os.path.join(_RESULTS, f"aashto_vbi_vs_exp_set{PARAM_SET}.png")
plt.savefig(out_png, dpi=150, bbox_inches='tight')
log(f"Figure: {out_png}")
