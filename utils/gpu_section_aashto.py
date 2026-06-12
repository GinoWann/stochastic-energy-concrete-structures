"""
gpu_section_aashto.py  --  GPU Section Manager for AASHTO Type II
==================================================================
Compiles fiber_section_3d.cu (concrete damage model) and evaluates
section response {N, Mz, My} and 3x3 tangent at all n_cro = 882
cross-sections simultaneously.

Prestressed steel strand contribution is computed on the CPU (linear
elastic, 16 strands) and added directly to the section force and
tangent arrays returned by update().  No CUDA kernel is used for steel.

Call sequence per time step / Newton iteration:
  1. gpu.update(h_Dis)     -> (RFORCES [n_cro,3], TANGENT [n_cro,3,3])
  2. gpu.commit()          -> advance trial state to committed

Must run in conda env:  fem_gpu
"""

import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit
from pycuda.compiler import SourceModule
import scipy.io as sio
import os
import time

# ------------------------------------------------------------------ #
#  Paths                                                               #
# ------------------------------------------------------------------ #
_HERE    = os.path.dirname(os.path.abspath(__file__))   # utils/
_ROOT    = os.path.dirname(_HERE)                        # project root
_CU_3D   = os.path.join(_ROOT, "fiber_section_3d.cu")
_MAT_F   = os.path.join(_HERE, "fiber_params.mat")


class GpuSectionManagerAashto:
    """
    Manages GPU state for all n_cro AASHTO Type II cross-sections.

    Parameters
    ----------
    n_cro : int
        Total number of cross-sections (7 girders * 42 elem * 3 IP = 882).
    gp_concrete : int
        Number of concrete Gauss points per section (from section_aashto).
    num_core : int
        Number of core GPs (rest are cover).
    y_gp, z_gp : (gp_concrete,) float64
        Centroid-adjusted coordinates of concrete GPs.
    W0..W5 : (gp_concrete,) float64
        Integration weights for 3D section (same convention as fiber_section_3d.cu).
    y_steel_c, z_steel_c : (n_steel,) float64
        Centroid-adjusted coordinates of prestressed strands.
    eps_init : float
        Prestress strain offset per strand (constant for all strands).
    As_strand : float
        Area per strand (mm²).
    E_steel : float
        Elastic modulus of prestressing strand (MPa).
    n_steel : int
        Number of strands (16).
    verbose : bool
        Print timing information.
    """

    def __init__(self, n_cro, gp_concrete, num_core,
                 y_gp, z_gp, W0, W1, W2, W3, W4, W5,
                 y_steel_c, z_steel_c, eps_init, As_strand,
                 E_steel=195000.0, n_steel=16,
                 verbose=True):

        self.n_cro       = n_cro
        self.gp_concrete = gp_concrete
        self.num_core    = num_core
        self.n_steel     = n_steel
        self.E_steel     = E_steel
        self.verbose     = verbose

        N3 = n_cro * gp_concrete * 1000   # upper bound for state arrays
        # actual: n_cro * gp_concrete * n_fiber
        # We load n_fiber from fiber_params.mat below.

        # ---- Load material parameters from fiber_params.mat ----
        if verbose:
            print("[GPU] Loading fiber_params.mat ...")
        mat = sio.loadmat(_MAT_F)

        n_fiber  = int(mat['n'].flat[0])
        E0_core  = float(mat['Ec0_base'].flat[0])
        _cov_r   = 23530.0 / 28240.0          # cover/core ratio (same as T-girder)
        E0_cover = E0_core * _cov_r

        sp  = mat['strain0_pos'].flatten().astype(np.float32)
        sn  = mat['strain0_neg'].flatten().astype(np.float32)
        ap  = mat['alpha_pos'].flatten().astype(np.float32)
        an  = mat['alpha_neg'].flatten().astype(np.float32)
        spp = mat['strain_peak_pos'].flatten().astype(np.float32)
        fp  = mat['f_peak_pos_base'].flatten().astype(np.float32)
        wp  = mat['W_total_pos_base'].flatten().astype(np.float32)
        wn  = mat['W_total_neg_base'].flatten().astype(np.float32)

        esc = np.float32(E0_cover / E0_core)
        W_pos_cov = (wp * esc).astype(np.float32)
        W_neg_cov = (wn * esc).astype(np.float32)
        fp_cov    = (fp * esc).astype(np.float32)

        self.n_fiber  = n_fiber
        self.E0_core  = E0_core
        self.E0_cover = E0_cover

        if verbose:
            print(f"  n_fiber={n_fiber}  E0_core={E0_core:.0f} MPa  "
                  f"E0_cover={E0_cover:.0f} MPa")

        # ---- Per-fiber threshold forces ----
        _E0pf_c = np.float32(E0_core  / n_fiber)
        _E0pf_v = np.float32(E0_cover / n_fiber)
        f_thr_max_core  = (_E0pf_c * sp).astype(np.float32)
        f_thr_min_core  = (_E0pf_c * sn).astype(np.float32)
        f_thr_max_cover = (_E0pf_v * sp).astype(np.float32)
        f_thr_min_cover = (_E0pf_v * sn).astype(np.float32)

        _thre_gp_max = np.empty((gp_concrete, n_fiber), dtype=np.float32)
        _thre_gp_max[:num_core, :]  = f_thr_max_core[np.newaxis, :]
        _thre_gp_max[num_core:, :]  = f_thr_max_cover[np.newaxis, :]
        _thre_gp_min = np.empty((gp_concrete, n_fiber), dtype=np.float32)
        _thre_gp_min[:num_core, :]  = f_thr_min_core[np.newaxis, :]
        _thre_gp_min[num_core:, :]  = f_thr_min_cover[np.newaxis, :]

        h_fthre_max = np.broadcast_to(
            _thre_gp_max[np.newaxis], (n_cro, gp_concrete, n_fiber)).copy().ravel()
        h_fthre_min = np.broadcast_to(
            _thre_gp_min[np.newaxis], (n_cro, gp_concrete, n_fiber)).copy().ravel()

        # ---- Allocate GPU memory ----
        N3 = n_cro * gp_concrete * n_fiber
        N2 = n_cro * gp_concrete

        if verbose:
            mem_mb = (N3 * 4 * 20 + N2 * 8 * 4 + n_cro * 8 * (3 + 9)) / 1e6
            print(f"[GPU] Allocating ~{mem_mb:.0f} MB GPU memory ...")

        def _af32(n, v=0.0):
            h = np.full(n, v, dtype=np.float32)
            d = cuda.mem_alloc(h.nbytes)
            cuda.memcpy_htod(d, h)
            return d, h

        def _ai32(n, v=0):
            h = np.full(n, v, dtype=np.int32)
            d = cuda.mem_alloc(h.nbytes)
            cuda.memcpy_htod(d, h)
            return d, h

        def _af64(n, v=0.0):
            h = np.full(n, v, dtype=np.float64)
            d = cuda.mem_alloc(h.nbytes)
            cuda.memcpy_htod(d, h)
            return d, h

        def _sf32(arr):
            a = arr.astype(np.float32)
            d = cuda.mem_alloc(a.nbytes)
            cuda.memcpy_htod(d, a)
            return d

        def _sf64(arr):
            a = arr.astype(np.float64)
            d = cuda.mem_alloc(a.nbytes)
            cuda.memcpy_htod(d, a)
            return d

        # Committed fiber states
        self.d_F_prev,   _ = _af32(N3)
        self.d_u_pl,     _ = _af32(N3)
        self.d_u_pl_min, _ = _af32(N3)
        self.d_u_pl_max, _ = _af32(N3)
        self.d_d_c,      _ = _af32(N3)
        self.d_d_t,      _ = _af32(N3)
        _h_x_max = np.broadcast_to(sp[np.newaxis, np.newaxis, :],
                                    (n_cro, gp_concrete, n_fiber)).ravel().astype(np.float32)
        _h_x_min = np.broadcast_to(sn[np.newaxis, np.newaxis, :],
                                    (n_cro, gp_concrete, n_fiber)).ravel().astype(np.float32)
        self.d_x_max = _sf32(_h_x_max)
        self.d_x_min = _sf32(_h_x_min)

        self.d_fthre_max = _sf32(h_fthre_max)
        self.d_fthre_min = _sf32(h_fthre_min)

        self.d_W_dp,  _ = _af32(N3)
        self.d_W_dn,  _ = _af32(N3)
        self.d_W_fp,  _ = _af32(N3)
        self.d_W_fn,  _ = _af32(N3)
        self.d_W_pp,  _ = _af32(N3)
        self.d_W_pn,  _ = _af32(N3)
        self.d_edir,  _ = _ai32(N3, 1)
        self.d_fpkp,  _ = _af32(N3)
        self.d_estat, _ = _ai32(N3, 1)

        # Trial copies
        self.d_F_prev_t,   _ = _af32(N3)
        self.d_u_pl_t,     _ = _af32(N3)
        self.d_u_pl_min_t, _ = _af32(N3)
        self.d_u_pl_max_t, _ = _af32(N3)
        self.d_d_c_t,      _ = _af32(N3)
        self.d_d_t_t,      _ = _af32(N3)
        self.d_x_max_t = _sf32(_h_x_max)
        self.d_x_min_t = _sf32(_h_x_min)

        self.d_fthre_max_t = _sf32(h_fthre_max)
        self.d_fthre_min_t = _sf32(h_fthre_min)

        self.d_W_dp_t,  _ = _af32(N3)
        self.d_W_dn_t,  _ = _af32(N3)
        self.d_W_fp_t,  _ = _af32(N3)
        self.d_W_fn_t,  _ = _af32(N3)
        self.d_W_pp_t,  _ = _af32(N3)
        self.d_W_pn_t,  _ = _af32(N3)
        self.d_edir_t,  _ = _ai32(N3, 1)
        self.d_fpkp_t,  _ = _af32(N3)
        self.d_estat_t, _ = _ai32(N3, 1)

        # GP-major float64 arrays
        self.d_u_trial, _ = _af64(N2)
        self.d_u_prev,  _ = _af64(N2)
        self.d_STRESS,  _ = _af64(N2)
        self.d_TAN,     _ = _af64(N2)

        # Section results
        self.d_Dis,     _ = _af64(3 * n_cro)
        self.d_RFORCES, _ = _af64(3 * n_cro)
        self.d_TANGENT, _ = _af64(9 * n_cro)

        # Fiber param arrays (global memory, float32)
        self.d_sp   = _sf32(sp)
        self.d_sn   = _sf32(sn)
        self.d_ap   = _sf32(ap)
        self.d_an   = _sf32(an)
        self.d_spp  = _sf32(spp)
        self.d_wpc  = _sf32(wp)
        self.d_wnc  = _sf32(wn)
        self.d_fpc  = _sf32(fp)
        self.d_wpv  = _sf32(W_pos_cov)
        self.d_wnv  = _sf32(W_neg_cov)
        self.d_fpv  = _sf32(fp_cov)

        # Section weight arrays (float64)
        self.d_y_con = _sf64(y_gp)
        self.d_z_con = _sf64(z_gp)
        self.d_W0 = _sf64(W0)
        self.d_W1 = _sf64(W1)
        self.d_W2 = _sf64(W2)
        self.d_W3 = _sf64(W3)
        self.d_W4 = _sf64(W4)
        self.d_W5 = _sf64(W5)

        # Deck slab state (initially inactive: gp_deck=0, Dis_ref=zeros)
        self.gp_deck  = np.int32(0)
        self.E_deck   = np.float64(0.0)
        self.d_Dis_ref, _ = _af64(3 * n_cro)   # Phase-1A reference deformations
        # Deck GP arrays — allocated as 1-element placeholders; resized in activate_deck()
        self.d_y_deck = _sf64(np.zeros(1, dtype=np.float64))
        self.d_z_deck = _sf64(np.zeros(1, dtype=np.float64))
        self.d_W0d    = _sf64(np.zeros(1, dtype=np.float64))
        self.d_W1d    = _sf64(np.zeros(1, dtype=np.float64))
        self.d_W2d    = _sf64(np.zeros(1, dtype=np.float64))
        self.d_W3d    = _sf64(np.zeros(1, dtype=np.float64))
        self.d_W4d    = _sf64(np.zeros(1, dtype=np.float64))
        self.d_W5d    = _sf64(np.zeros(1, dtype=np.float64))

        # Steel strand arrays (CPU numpy — used after GPU sync in update())
        self._ys_cpu  = np.asarray(y_steel_c, dtype=np.float64)
        self._zs_cpu  = np.asarray(z_steel_c, dtype=np.float64)
        self._ei_cpu  = np.full(n_steel, eps_init,  dtype=np.float64)
        self._As_cpu  = np.full(n_steel, As_strand, dtype=np.float64)

        # ---- Compile CUDA source: fiber_section_3d.cu (concrete only) ----
        if verbose:
            print("[GPU] Compiling CUDA kernels ...")
        t0 = time.time()

        with open(_CU_3D, "r") as fh:
            src_3d = fh.read()

        self.mod = SourceModule(
            src_3d,
            options=["-O3",
                     f"-DMAX_FIBER={n_fiber}",
                     f"-DMAX_GP={gp_concrete}"]
        )
        self.k_fiber = self.mod.get_function("concrete_gp_update_kernel_3d")
        self.k_integ = self.mod.get_function("section_integrate_kernel_3d")

        # Upload constant memory
        E0c_pf = np.float32(E0_core  / n_fiber)
        E0v_pf = np.float32(E0_cover / n_fiber)
        _consts = [
            ("c_E0",           E0c_pf),
            ("c_E0_cover",     E0v_pf),
            ("c_s_c",          np.float32(0.8)),
            ("c_s_t",          np.float32(0.2)),
            ("c_s_friction_pos", np.float32(0.4)),
            ("c_s_friction_neg", np.float32(0.8)),
            ("c_s_u_pl_pos",   np.float32(0.4)),
            ("c_s_u_pl_neg",   np.float32(0.8)),
            ("c_p_decay",      np.float32(0.6)),
        ]
        for name, val in _consts:
            sym, _ = self.mod.get_global(name)
            cuda.memcpy_htod(sym, np.array([val], dtype=np.float32))

        if verbose:
            print(f"  Compiled in {time.time()-t0:.1f}s")

        # ---- Launch configs ----
        self.BLOCK      = 256
        self.grid_fiber = (n_cro, gp_concrete, 1)
        self.grid_integ = (n_cro, 1, 1)

        if verbose:
            print("[GPU] GpuSectionManagerAashto ready.")
            print(f"  n_cro={n_cro}  gp_concrete={gp_concrete}  "
                  f"num_core={num_core}  n_steel={n_steel}")

    # ---------------------------------------------------------------- #
    def activate_deck(self, hD_ref, y_deck, z_deck,
                      W0d, W1d, W2d, W3d, W4d, W5d, E_deck):
        """
        Activate the elastic deck slab contribution in Kernel 2.

        Call this once after Phase-1A converges and before Phase-1B begins.
        hD_ref : (3*n_cro,) float64 — Phase-1A committed section deformations.
                 The deck is stress-free at this state.
        y_deck, z_deck, W0d..W5d : deck GP geometry/weight arrays.
        E_deck : deck concrete elastic modulus (MPa).
        """
        assert hD_ref.shape == (3 * self.n_cro,), \
            f"hD_ref shape mismatch: {hD_ref.shape}"
        cuda.memcpy_htod(self.d_Dis_ref, hD_ref.astype(np.float64))

        gp = len(y_deck)
        self.gp_deck = np.int32(gp)
        self.E_deck  = np.float64(E_deck)

        def _sf64(arr):
            a = arr.astype(np.float64)
            d = cuda.mem_alloc(a.nbytes)
            cuda.memcpy_htod(d, a)
            return d

        self.d_y_deck = _sf64(y_deck)
        self.d_z_deck = _sf64(z_deck)
        self.d_W0d    = _sf64(W0d)
        self.d_W1d    = _sf64(W1d)
        self.d_W2d    = _sf64(W2d)
        self.d_W3d    = _sf64(W3d)
        self.d_W4d    = _sf64(W4d)
        self.d_W5d    = _sf64(W5d)

        if self.verbose:
            print(f"[GPU] Deck slab activated: gp_deck={gp}  E_deck={E_deck:.0f} MPa")

    # ---------------------------------------------------------------- #
    def print_timing(self, label=""):
        """Stub — timing breakdown not yet implemented."""
        pass

    # ---------------------------------------------------------------- #
    def update(self, h_Dis):
        """
        Compute trial section response for all cross-sections.

        Parameters
        ----------
        h_Dis : (3*n_cro,) float64
            Section deformations: [eps0, kz, ky] per cross-section.

        Returns
        -------
        h_RFORCES : (n_cro, 3) float64   {N, Mz, My} per section
        h_TANGENT : (n_cro, 3, 3) float64  section tangent per section
        """
        n_cro = self.n_cro
        gpc   = self.gp_concrete
        nf    = self.n_fiber
        B     = self.BLOCK

        # Upload section deformations
        cuda.memcpy_htod(self.d_Dis, h_Dis.astype(np.float64))

        # Zero section result arrays (concrete integration overwrites, steel adds)
        _zero3 = np.zeros(3 * n_cro, dtype=np.float64)
        _zero9 = np.zeros(9 * n_cro, dtype=np.float64)
        cuda.memcpy_htod(self.d_RFORCES, _zero3)
        cuda.memcpy_htod(self.d_TANGENT, _zero9)

        # Kernel 1: update concrete fiber states -> STRESS_con, TAN_con
        self.k_fiber(
            self.d_Dis, self.d_y_con, self.d_z_con,
            self.d_F_prev, self.d_u_pl, self.d_u_pl_min, self.d_u_pl_max,
            self.d_d_c, self.d_d_t, self.d_x_max, self.d_x_min,
            self.d_fthre_max, self.d_fthre_min,
            self.d_W_dp, self.d_W_dn, self.d_W_fp, self.d_W_fn,
            self.d_W_pp, self.d_W_pn, self.d_edir, self.d_fpkp, self.d_estat,
            # Trial copies
            self.d_F_prev_t, self.d_u_pl_t, self.d_u_pl_min_t, self.d_u_pl_max_t,
            self.d_d_c_t, self.d_d_t_t, self.d_x_max_t, self.d_x_min_t,
            self.d_fthre_max_t, self.d_fthre_min_t,
            self.d_W_dp_t, self.d_W_dn_t, self.d_W_fp_t, self.d_W_fn_t,
            self.d_W_pp_t, self.d_W_pn_t, self.d_edir_t, self.d_fpkp_t, self.d_estat_t,
            # GP outputs
            self.d_u_trial, self.d_u_prev, self.d_STRESS, self.d_TAN,
            # Fiber params — core strain/alpha/peak (kernel slots 1-5)
            self.d_sp, self.d_sn, self.d_ap, self.d_an, self.d_spp,
            # cover strain/alpha/peak (kernel slots 6-10): unused because
            # num_core == gp_concrete (all GPs are core), but the kernel
            # signature requires valid device pointers -> reuse core arrays.
            self.d_sp, self.d_sn, self.d_ap, self.d_an, self.d_spp,
            # core energy params (W_total_pos/neg, f_peak_pos)
            self.d_wpc, self.d_wnc, self.d_fpc,
            # cover energy params
            self.d_wpv, self.d_wnv, self.d_fpv,
            # Sizes
            np.int32(nf), np.int32(gpc), np.int32(n_cro), np.int32(self.num_core),
            # Tangent mode: 1 = always initial stiffness E0 (robust, OpenSees-style).
            # Previously omitted -> kernel read garbage -> concrete tangent collapsed
            # to ~0, leaving the section held only by prestress steel (and the deck),
            # which made the bare girder ~25x too flexible (Phase-1A sag ~ -347 mm).
            np.int32(1),
            block=(B, 1, 1), grid=self.grid_fiber
        )

        # Kernel 2: integrate GP stresses -> concrete + deck section forces
        self.k_integ(
            self.d_STRESS, self.d_TAN,
            self.d_RFORCES, self.d_TANGENT,
            self.d_W0, self.d_W1, self.d_W2,
            self.d_W3, self.d_W4, self.d_W5,
            np.int32(gpc), np.int32(n_cro),
            # Deck slab params (gp_deck=0 until activate_deck() is called)
            self.d_Dis, self.d_Dis_ref,
            self.d_y_deck, self.d_z_deck,
            self.d_W0d, self.d_W1d, self.d_W2d,
            self.d_W3d, self.d_W4d, self.d_W5d,
            self.gp_deck, self.E_deck,
            block=(B, 1, 1), grid=self.grid_integ
        )

        # Retrieve concrete section results
        h_RF = np.empty(3 * n_cro, dtype=np.float64)
        h_TG = np.empty(9 * n_cro, dtype=np.float64)
        cuda.memcpy_dtoh(h_RF, self.d_RFORCES)
        cuda.memcpy_dtoh(h_TG, self.d_TANGENT)

        # CPU: add prestressed steel strand contributions
        eps_cro = h_Dis[0::3]   # (n_cro,)
        kz_cro  = h_Dis[1::3]   # (n_cro,)
        ky_cro  = h_Dis[2::3]   # (n_cro,)
        # strand strain: (n_cro, n_steel)
        eps_s = (eps_cro[:, np.newaxis]
                 - np.outer(kz_cro, self._ys_cpu)
                 + np.outer(ky_cro, self._zs_cpu)
                 + self._ei_cpu)
        sig_s  = self.E_steel * eps_s
        EAs    = self.E_steel * self._As_cpu   # (n_steel,)

        h_RF[0::3] += (sig_s * self._As_cpu).sum(axis=1)
        h_RF[1::3] += (-self._ys_cpu * sig_s * self._As_cpu).sum(axis=1)
        h_RF[2::3] += ( self._zs_cpu * sig_s * self._As_cpu).sum(axis=1)

        T00 =  EAs.sum()
        T01 = (-self._ys_cpu * EAs).sum()
        T02 = ( self._zs_cpu * EAs).sum()
        T11 = (self._ys_cpu**2 * EAs).sum()
        T12 = (-self._ys_cpu * self._zs_cpu * EAs).sum()
        T22 = (self._zs_cpu**2 * EAs).sum()

        h_TG_2d = h_TG.reshape(n_cro, 9)
        h_TG_2d[:, 0] += T00
        h_TG_2d[:, 1] += T01;  h_TG_2d[:, 3] += T01
        h_TG_2d[:, 2] += T02;  h_TG_2d[:, 6] += T02
        h_TG_2d[:, 4] += T11
        h_TG_2d[:, 5] += T12;  h_TG_2d[:, 7] += T12
        h_TG_2d[:, 8] += T22

        return h_RF.reshape(n_cro, 3), h_TG_2d.reshape(n_cro, 3, 3)

    # ---------------------------------------------------------------- #
    def get_trial_gp_strain(self, cro_idx, gp_idx):
        """
        Return the current GPU trial strain u_trial[cro_idx, gp_idx].

        This is the exact section strain value used by the concrete material
        kernel at that GP: eps0 - y_gp*kz + z_gp*ky.
        """
        cro_idx = int(cro_idx)
        gp_idx = int(gp_idx)
        if not (0 <= cro_idx < self.n_cro):
            raise IndexError(f"cro_idx out of range: {cro_idx}")
        if not (0 <= gp_idx < self.gp_concrete):
            raise IndexError(f"gp_idx out of range: {gp_idx}")

        h_val = np.empty(1, dtype=np.float64)
        offset = (cro_idx * self.gp_concrete + gp_idx) * h_val.itemsize
        cuda.memcpy_dtoh(h_val, int(self.d_u_trial) + offset)
        return float(h_val[0])

    # ---------------------------------------------------------------- #
    def commit(self):
        """Advance trial material state to committed."""
        N3 = self.n_cro * self.gp_concrete * self.n_fiber

        def _copy(src, dst, n_elem, dtype_bytes):
            cuda.memcpy_dtod(dst, src, n_elem * dtype_bytes)

        sz4 = 4   # float32 bytes
        sz4i = 4  # int32 bytes

        _copy(self.d_F_prev_t,   self.d_F_prev,   N3, sz4)
        _copy(self.d_u_pl_t,     self.d_u_pl,     N3, sz4)
        _copy(self.d_u_pl_min_t, self.d_u_pl_min, N3, sz4)
        _copy(self.d_u_pl_max_t, self.d_u_pl_max, N3, sz4)
        _copy(self.d_d_c_t,      self.d_d_c,      N3, sz4)
        _copy(self.d_d_t_t,      self.d_d_t,      N3, sz4)
        _copy(self.d_x_max_t,    self.d_x_max,    N3, sz4)
        _copy(self.d_x_min_t,    self.d_x_min,    N3, sz4)
        _copy(self.d_fthre_max_t, self.d_fthre_max, N3, sz4)
        _copy(self.d_fthre_min_t, self.d_fthre_min, N3, sz4)
        _copy(self.d_W_dp_t,     self.d_W_dp,     N3, sz4)
        _copy(self.d_W_dn_t,     self.d_W_dn,     N3, sz4)
        _copy(self.d_W_fp_t,     self.d_W_fp,     N3, sz4)
        _copy(self.d_W_fn_t,     self.d_W_fn,     N3, sz4)
        _copy(self.d_W_pp_t,     self.d_W_pp,     N3, sz4)
        _copy(self.d_W_pn_t,     self.d_W_pn,     N3, sz4)
        _copy(self.d_edir_t,     self.d_edir,     N3, sz4i)
        _copy(self.d_fpkp_t,     self.d_fpkp,     N3, sz4)
        _copy(self.d_estat_t,    self.d_estat,    N3, sz4i)
        # Also commit u_prev = u_trial for next step's delta
        N2 = self.n_cro * self.gp_concrete
        _copy(self.d_u_trial, self.d_u_prev, N2, 8)  # float64
