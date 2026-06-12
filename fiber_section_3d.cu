// fiber_section_3d.cu  (3D extension: section deformation = {ε, κz, κy})
//
// CUDA kernels for 3D fiber section update and section integration.
// Extends fiber_section.cu to handle biaxial bending:
//   fiber strain = ε - (y - yBar)*κz + (z - zBar)*κy
//   section forces = {N, Mz, My}  (torsion handled on CPU, decoupled)
//   section tangent = 3×3 symmetric
//
// Computation logic mirrors OpenSees FiberSection3d::setTrialSectionDeformation()
// and DispBeamColumn3d::update() exactly (see SRC/material/section/FiberSection3d.cpp).
//
// Layout conventions (identical to fiber_section.cu):
//   - Fiber states: float32, shape [n_cro, gp_concrete, n_fiber] row-major
//   - Dis_cro:      float64, shape [3 * n_cro]  (ε, κz, κy per cross-section)
//   - y_concrete:   float64, shape [gp_concrete]  (y-coord of each GP, centroid-adjusted)
//   - z_concrete:   float64, shape [gp_concrete]  (z-coord of each GP, centroid-adjusted)
//   - STRESS_con:   float64, shape [n_cro, gp_concrete]  (σ·A per GP)
//   - TAN_con:      float64, shape [n_cro, gp_concrete]  (E·A per GP)
//   - RFORCES_cro:  float64, shape [3 * n_cro]  (N, Mz, My per cross-section)
//   - Tangent_modulus_cro: float64, shape [n_cro, 3, 3] (3×3 per cross-section, row-major)
//
// Weight arrays for section integration (Kernel 2):
//   W0[gp] =  A_gp                  → ΣW0·σ = N
//   W1[gp] = -y_gp · A_gp           → ΣW1·σ = Mz
//   W2[gp] =  z_gp · A_gp           → ΣW2·σ = My
//   W3[gp] =  y_gp² · A_gp          → ΣW3·E = K_MzMz
//   W4[gp] = -y_gp·z_gp · A_gp      → ΣW4·E = K_MzMy
//   W5[gp] =  z_gp² · A_gp          → ΣW5·E = K_MyMy
//
// Material model (fiber level): identical to fiber_section.cu
//   - Energy-based concrete damage with friction
//   - float32 for fiber computation, float64 for GP accumulation
//   - p_decay power law for upl_min/upl_max evolution
//
// One block per (cross-section, gauss-point). BlockDim.x must be 256.
//

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

#ifndef MAX_FIBER
#define MAX_FIBER 1024
#endif

#ifndef MAX_GP
#define MAX_GP 1024
#endif

// -------------- Scalar constants: float32 for fiber computation --------------
__constant__ float c_E0;         // core concrete E0 (total, not per-fiber)
__constant__ float c_E0_cover;   // cover concrete E0
__constant__ float c_s_c, c_s_t;
__constant__ float c_s_friction_pos, c_s_friction_neg;
__constant__ float c_s_u_pl_pos, c_s_u_pl_neg;
__constant__ float c_p_decay;    // power decay exponent for upl_min/upl_max

// -------------- Index helpers ------------------------------------------------
// 3D array (n_cro, gp_concrete, n_fiber): arr[cro, gp, f]
__device__ __forceinline__
int idx_fgc(int f, int gp, int cro, int n_fiber, int gp_concrete)
{
    return cro * gp_concrete * n_fiber + gp * n_fiber + f;
}
// 2D array (n_cro, gp_concrete): arr[cro, gp]
__device__ __forceinline__
int idx_gc(int gp, int cro, int gp_concrete)
{
    return cro * gp_concrete + gp;
}

// float64 shared-memory reduction for BLOCK_SIZE=256
__device__ __forceinline__
double reduce_sum_256(double v)
{
    __shared__ double sdata[256];
    int tid = threadIdx.x;
    sdata[tid] = v;
    __syncthreads();

    if (tid < 128) sdata[tid] += sdata[tid + 128]; __syncthreads();
    if (tid <  64) sdata[tid] += sdata[tid +  64]; __syncthreads();
    if (tid <  32) sdata[tid] += sdata[tid +  32]; __syncthreads();
    if (tid <  16) sdata[tid] += sdata[tid +  16]; __syncthreads();
    if (tid <   8) sdata[tid] += sdata[tid +   8]; __syncthreads();
    if (tid <   4) sdata[tid] += sdata[tid +   4]; __syncthreads();
    if (tid <   2) sdata[tid] += sdata[tid +   2]; __syncthreads();
    if (tid <   1) sdata[tid] += sdata[tid +   1]; __syncthreads();
    return sdata[0];
}


// ============================================================================
// Kernel 1: update concrete fibers (3D version)
//
// Changes from 2D (concrete_gp_update_kernel):
//   - Dis_cro layout: [3*n_cro] → {ε, κz, κy} per cross-section
//   - GP strain: u = ε - y·κz + z·κy  (z_concrete added)
//   - Everything else (material model) identical to 2D version
// ============================================================================
extern "C"
__global__ void concrete_gp_update_kernel_3d(
    const double* __restrict__ Dis_cro,      // [3*n_cro]  float64: {ε, κz, κy}
    const double* __restrict__ y_concrete,   // [gp_concrete]  float64: y-coord of GP (centroid-adjusted)
    const double* __restrict__ z_concrete,   // [gp_concrete]  float64: z-coord of GP (centroid-adjusted)
    // Fiber states (float32, flattened 3D [n_cro, gp_concrete, n_fiber])
    float* __restrict__ F_prev,
    float* __restrict__ u_pl,
    float* __restrict__ u_pl_min,
    float* __restrict__ u_pl_max,
    float* __restrict__ d_c,
    float* __restrict__ d_t,
    float* __restrict__ x_max,
    float* __restrict__ x_min,
    float* __restrict__ f_thre_max,
    float* __restrict__ f_thre_min,
    // Energy state variables (float32)
    float* __restrict__ W_dissipated_pos,
    float* __restrict__ W_dissipated_neg,
    float* __restrict__ W_friction_pos,
    float* __restrict__ W_friction_neg,
    float* __restrict__ W_plastic_pos,
    float* __restrict__ W_plastic_neg,
    int*   __restrict__ energy_direction,
    float* __restrict__ f_peak_pos,
    int*   __restrict__ e_state_prev,
    // Trial copies (float32)
    float* __restrict__ F_prev_trial,
    float* __restrict__ u_pl_trial,
    float* __restrict__ u_pl_min_trial,
    float* __restrict__ u_pl_max_trial,
    float* __restrict__ d_c_trial,
    float* __restrict__ d_t_trial,
    float* __restrict__ x_max_trial,
    float* __restrict__ x_min_trial,
    float* __restrict__ f_thre_max_trial,
    float* __restrict__ f_thre_min_trial,
    // Energy trial copies (float32)
    float* __restrict__ W_dissipated_pos_trial,
    float* __restrict__ W_dissipated_neg_trial,
    float* __restrict__ W_friction_pos_trial,
    float* __restrict__ W_friction_neg_trial,
    float* __restrict__ W_plastic_pos_trial,
    float* __restrict__ W_plastic_neg_trial,
    int*   __restrict__ energy_direction_trial,
    float* __restrict__ f_peak_pos_trial,
    int*   __restrict__ e_state_prev_trial,
    // GP-major outputs (float64)
    double* __restrict__ u_trial,
    double* __restrict__ u_prev,
    double* __restrict__ STRESS_con,
    double* __restrict__ TAN_con,
    // Fiber parameter arrays (float32, global memory)
    const float* __restrict__ d_strain0_pos_core,
    const float* __restrict__ d_strain0_neg_core,
    const float* __restrict__ d_alpha_pos_core,
    const float* __restrict__ d_alpha_neg_core,
    const float* __restrict__ d_strain_peak_pos_core,
    const float* __restrict__ d_strain0_pos_cover,
    const float* __restrict__ d_strain0_neg_cover,
    const float* __restrict__ d_alpha_pos_cover,
    const float* __restrict__ d_alpha_neg_cover,
    const float* __restrict__ d_strain_peak_pos_cover,
    const float* __restrict__ d_W_total_pos_core,
    const float* __restrict__ d_W_total_neg_core,
    const float* __restrict__ d_f_peak_pos_core,
    const float* __restrict__ d_W_total_pos_cover,
    const float* __restrict__ d_W_total_neg_cover,
    const float* __restrict__ d_f_peak_pos_cover,
    // Sizes
    int n_fiber, int gp_concrete, int n_cro, int num_core,
    // Tangent mode: 0 = consistent (E0 elastic / 0 damaged, fast);
    //               1 = initial stiffness E0 always (robust fallback, OpenSees).
    int concrete_init_tan
)
{
    const int cro = blockIdx.x;   // cross-section index
    const int gp  = blockIdx.y;   // gauss point index within section
    if (cro >= n_cro || gp >= gp_concrete) return;

    const int tid = threadIdx.x;  // must be 256

    // ---- 3D section deformation: {ε, κz, κy} (float64) ----
    const double eps    = Dis_cro[3 * cro + 0];  // axial strain
    const double kappa_z = Dis_cro[3 * cro + 1]; // curvature about z-axis
    const double kappa_y = Dis_cro[3 * cro + 2]; // curvature about y-axis

    // ---- GP position (centroid-adjusted, float64) ----
    const double y = y_concrete[gp];
    const double z = z_concrete[gp];

    // ---- GP fiber strain: ε - y·κz + z·κy  (OpenSees FiberSection3d.cpp L485) ----
    const double u = eps - y * kappa_z + z * kappa_y;

    const int id_gp = idx_gc(gp, cro, gp_concrete);
    const double u_prev_old = u_prev[id_gp];
    const double delta = u - u_prev_old;

    // Cast strain increment to float32 for fiber computation
    const float delta_f = (float)delta;

    // Select E0 based on core/cover (float32)
    const bool is_core = (gp < num_core);
    const float E0_eff = is_core ? c_E0 : c_E0_cover;
    // Select per-fiber strain/alpha arrays based on core/cover
    const float* d_strain0_pos     = is_core ? d_strain0_pos_core     : d_strain0_pos_cover;
    const float* d_strain0_neg     = is_core ? d_strain0_neg_core     : d_strain0_neg_cover;
    const float* d_alpha_pos       = is_core ? d_alpha_pos_core       : d_alpha_pos_cover;
    const float* d_alpha_neg       = is_core ? d_alpha_neg_core       : d_alpha_neg_cover;
    const float* d_strain_peak_pos = is_core ? d_strain_peak_pos_core : d_strain_peak_pos_cover;

    // float64 accumulators for GP stress/stiffness (area-weighted)
    double sumF = 0.0;
    double sumK = 0.0;

    // ---- Loop over fibers (thread-stride) ----
    for (int f = tid; f < n_fiber; f += blockDim.x)
    {
        const int id = idx_fgc(f, gp, cro, n_fiber, gp_concrete);

        // Load fiber state (float32)
        float Fp        = F_prev[id];
        float upl       = u_pl[id];
        float upl_min   = u_pl_min[id];
        float upl_max   = u_pl_max[id];
        float Dc        = d_c[id];
        float Dt        = d_t[id];
        float xmax      = x_max[id];
        float xmin      = x_min[id];
        float f_thr_max = f_thre_max[id];
        float f_thr_min = f_thre_min[id];

        // Load energy state (float32)
        float W_diss_p  = W_dissipated_pos[id];
        float W_diss_n  = W_dissipated_neg[id];
        float W_fric_p  = W_friction_pos[id];
        float W_fric_n  = W_friction_neg[id];
        float W_plas_p  = W_plastic_pos[id];
        float W_plas_n  = W_plastic_neg[id];
        int   e_dir     = energy_direction[id];
        float f_peak_p  = f_peak_pos[id];
        int   e_st_prev = e_state_prev[id];

        // Select energy parameters based on core/cover (float32)
        float W_total_p, W_total_n;
        if (is_core) {
            W_total_p = d_W_total_pos_core[f];
            W_total_n = d_W_total_neg_core[f];
            if (f_peak_p == 0.0f) f_peak_p = d_f_peak_pos_core[f];
        } else {
            W_total_p = d_W_total_pos_cover[f];
            W_total_n = d_W_total_neg_cover[f];
            if (f_peak_p == 0.0f) f_peak_p = d_f_peak_pos_cover[f];
        }

        float Ftrial = Fp + E0_eff * delta_f;
        int e_state = 1;  // elastic flag

        // Skip negligible increments (use float64 delta for threshold check)
        if (fabs(delta) < 1e-14) {
            sumF += (double)Fp;
            sumK += concrete_init_tan ? (double)E0_eff
                                      : (double)e_st_prev * (double)E0_eff;

            F_prev_trial[id]           = Fp;
            u_pl_trial[id]             = upl;
            u_pl_min_trial[id]         = upl_min;
            u_pl_max_trial[id]         = upl_max;
            d_c_trial[id]              = Dc;
            d_t_trial[id]              = Dt;
            x_max_trial[id]            = xmax;
            x_min_trial[id]            = xmin;
            f_thre_max_trial[id]       = f_thr_max;
            f_thre_min_trial[id]       = f_thr_min;
            W_dissipated_pos_trial[id] = W_diss_p;
            W_dissipated_neg_trial[id] = W_diss_n;
            W_friction_pos_trial[id]   = W_fric_p;
            W_friction_neg_trial[id]   = W_fric_n;
            W_plastic_pos_trial[id]    = W_plas_p;
            W_plastic_neg_trial[id]    = W_plas_n;
            energy_direction_trial[id] = e_dir;
            f_peak_pos_trial[id]       = f_peak_p;
            e_state_prev_trial[id]     = e_st_prev;
            continue;
        }

        // Friction damage
        float d_friction_pos = W_fric_p / W_total_p;
        d_friction_pos = fminf(d_friction_pos, 0.9999f);
        float d_friction_neg = W_fric_n / W_total_n;
        d_friction_neg = fminf(d_friction_neg, 0.9999f);

        // Threshold forces with friction damage
        float f_thre_max_new = (1.0f - c_s_c * Dc) * f_thr_max * (1.0f - d_friction_pos);
        float f_thre_min_new = (1.0f - c_s_t * Dt) * f_thr_min * (1.0f - d_friction_neg);

        // Friction force
        float friction = 0.0f;
        if (e_dir == 1 && Dt < 0.99f)
            friction = c_s_friction_pos * (1.0f - c_s_c * Dc) * f_peak_p;
        else if (e_dir == 0 && Dc < 0.99f)
            friction = c_s_friction_neg * (1.0f - c_s_c * Dc) * f_peak_p;

        // ===== POSITIVE LOADING (delta_f > 0) =====
        if (delta_f > 0.0f)
        {
            if (fabsf(upl - upl_max) < 1e-12f)
            {
                if (Dt >= 0.99f) {
                    e_state = 0;
                    Ftrial  = 0.0f;
                    upl    += delta_f + Fp / E0_eff;
                    upl_max = upl;
                    e_dir   = 1;
                }
                if (Ftrial > f_thre_max_new) {
                    e_state = 0;
                    float delta_x = delta_f - (f_thre_max_new - Fp) / E0_eff;
                    xmax += delta_x;
                    f_thr_max = E0_eff * xmax * expf((1.0f - xmax / d_strain0_pos[f]) * d_alpha_pos[f]);
                    Ftrial = (1.0f - c_s_c * Dc) * f_thr_max * (1.0f - d_friction_pos);

                    float W_ext  = delta_x * (f_thre_max_new + Ftrial) / 2.0f;
                    float W_e0   = 0.5f * f_thre_max_new * f_thre_max_new / E0_eff;
                    float W_e1   = 0.5f * Ftrial * Ftrial / E0_eff;
                    float dW_pl  = W_ext - (W_e1 - W_e0);
                    W_plas_p += fabsf(dW_pl);
                    W_diss_p  = W_plas_p + W_fric_p;

                    float delta_u_pl = delta_f - (Ftrial - Fp) / E0_eff;
                    if (xmax >= d_strain_peak_pos[f]) f_peak_p = f_thr_max;

                    float Dt_prev = Dt;
                    Dt = W_diss_p / W_total_p;
                    Dt = fminf(Dt, 0.9999f);
                    float Dt_strength = 1.0f - f_thr_max / (xmax * E0_eff);
                    if (Dt_strength > 0.9999f) Dt = 0.9999f;

                    upl    += delta_u_pl;
                    upl_max = upl;
                    float Dt_avg = (Dt + Dt_prev) / 2.0f;
                    upl_min += c_s_u_pl_pos * powf(1.0f - Dt_avg, c_p_decay) * delta_u_pl;
                    e_dir = 1;
                }
            }
            else if (Ftrial > friction)
            {
                float upl_try = upl + delta_f - (friction - Fp) / E0_eff;
                if (upl_try <= upl_max) {
                    e_state = 0;
                    Ftrial  = friction;
                    float delta_u       = upl_try - upl;
                    float friction_work = fabsf(friction * delta_u);
                    if (e_dir == 1) {
                        float Dt_prev = Dt;
                        W_fric_p += friction_work; W_diss_p += friction_work;
                        Dt = fminf(W_diss_p / W_total_p, 0.9999f);
                        float Dt_avg = (Dt_prev + Dt) / 2.0f;
                        upl_min += c_s_u_pl_pos * powf(1.0f - Dt_avg, c_p_decay) * delta_u;
                    } else {
                        float Dc_prev = Dc;
                        W_fric_n += friction_work; W_diss_n += friction_work;
                        Dc = fminf(W_diss_n / W_total_n, 0.9999f);
                        float Dc_avg = (Dc_prev + Dc) / 2.0f;
                        upl_min += c_s_u_pl_neg * powf(1.0f - Dc_avg, c_p_decay) * delta_u;
                    }
                    upl = upl_try;
                } else {
                    e_state = 0;
                    float slip_distance  = upl_max - upl;
                    float friction_work  = fabsf(friction * slip_distance);
                    if (e_dir == 1) {
                        float Dt_before = Dt;
                        W_fric_p += friction_work; W_diss_p += friction_work;
                        Dt = fminf(W_diss_p / W_total_p, 0.9999f);
                        float Dt_avg = (Dt_before + Dt) / 2.0f;
                        upl_min += c_s_u_pl_pos * powf(1.0f - Dt_avg, c_p_decay) * slip_distance;
                    } else {
                        float Dc_before = Dc;
                        W_fric_n += friction_work; W_diss_n += friction_work;
                        Dc = fminf(W_diss_n / W_total_n, 0.9999f);
                        float Dc_avg = (Dc_before + Dc) / 2.0f;
                        upl_min += c_s_u_pl_neg * powf(1.0f - Dc_avg, c_p_decay) * slip_distance;
                    }
                    float delta_new = upl_try - upl_max;
                    Ftrial = friction + E0_eff * delta_new;

                    if (Dt >= 0.99f) {
                        e_state = 0; Ftrial = 0.0f;
                        upl += delta_f + Fp / E0_eff; upl_max = upl; e_dir = 1;
                    }
                    if (Ftrial <= f_thre_max_new) {
                        float delta_u_pl = delta_f - (Ftrial - Fp) / E0_eff;
                        upl += delta_u_pl; upl_max = upl;
                    } else {
                        float d_fric_updated = fminf(W_fric_p / W_total_p, 0.9999f);
                        e_state = 0;
                        float delta_x = delta_new - (f_thre_max_new - friction) / E0_eff;
                        xmax += delta_x;
                        f_thr_max = E0_eff * xmax * expf((1.0f - xmax / d_strain0_pos[f]) * d_alpha_pos[f]);
                        Ftrial = (1.0f - c_s_c * Dc) * f_thr_max * (1.0f - d_fric_updated);

                        float W_ext = delta_x * (f_thre_max_new + Ftrial) / 2.0f;
                        float W_e0  = 0.5f * f_thre_max_new * f_thre_max_new / E0_eff;
                        float W_e1  = 0.5f * Ftrial * Ftrial / E0_eff;
                        float dW_pl = W_ext - (W_e1 - W_e0);
                        W_plas_p += fabsf(dW_pl); W_diss_p = W_plas_p + W_fric_p;

                        float delta_u_pl = delta_f - (Ftrial - Fp) / E0_eff;
                        if (xmax >= d_strain_peak_pos[f]) f_peak_p = f_thr_max;

                        float Dt_prev = Dt;
                        Dt = fminf(W_diss_p / W_total_p, 0.9999f);
                        float Dt_strength = 1.0f - f_thr_max / (xmax * E0_eff);
                        if (Dt_strength > 0.9999f) Dt = 0.9999f;

                        upl += delta_u_pl; upl_max = upl;
                        float Dt_avg = (Dt + Dt_prev) / 2.0f;
                        upl_min += c_s_u_pl_pos * powf(1.0f - Dt_avg, c_p_decay) * delta_x;
                        e_dir = 1;
                    }
                }
            }
        }
        // ===== NEGATIVE LOADING (delta_f < 0) =====
        else
        {
            if (fabsf(upl - upl_min) < 1e-12f)
            {
                if (Dc >= 0.99f) {
                    e_state = 0;
                    Ftrial  = 0.0f;
                    upl    += delta_f + Fp / E0_eff;
                    upl_min = upl;
                    e_dir   = 0;
                }
                if (Ftrial < f_thre_min_new) {
                    e_state = 0;
                    float delta_x = delta_f - (f_thre_min_new - Fp) / E0_eff;
                    xmin += delta_x;
                    f_thr_min = E0_eff * xmin * expf((1.0f - xmin / d_strain0_neg[f]) * d_alpha_neg[f]);
                    Ftrial = (1.0f - c_s_t * Dt) * f_thr_min * (1.0f - d_friction_neg);

                    float W_ext = fabsf(delta_x) * (fabsf(f_thre_min_new) + fabsf(Ftrial)) / 2.0f;
                    float W_e0  = 0.5f * f_thre_min_new * f_thre_min_new / E0_eff;
                    float W_e1  = 0.5f * Ftrial * Ftrial / E0_eff;
                    float dW_pl = W_ext - (W_e1 - W_e0);
                    W_plas_n += fabsf(dW_pl); W_diss_n = W_plas_n + W_fric_n;

                    float delta_u_pl = delta_f - (Ftrial - Fp) / E0_eff;

                    float Dc_prev = Dc;
                    Dc = fminf(W_diss_n / W_total_n, 0.9999f);
                    float Dc_strength = 1.0f - f_thr_min / (xmin * E0_eff);
                    if (Dc_strength > 0.9999f) Dc = 0.9999f;

                    upl    += delta_u_pl;
                    upl_min = upl;
                    float Dc_avg = (Dc + Dc_prev) / 2.0f;
                    upl_max += c_s_u_pl_neg * powf(1.0f - Dc_avg, c_p_decay) * delta_u_pl;
                    e_dir = 0;
                }
            }
            else if (Ftrial < -friction)
            {
                float upl_try = upl + delta_f - ((-friction) - Fp) / E0_eff;
                if (upl_try >= upl_min) {
                    e_state = 0;
                    Ftrial  = -friction;
                    float delta_u       = upl_try - upl;
                    float friction_work = fabsf(friction * delta_u);
                    if (e_dir == 0) {
                        float Dc_prev = Dc;
                        W_fric_n += friction_work; W_diss_n += friction_work;
                        Dc = fminf(W_diss_n / W_total_n, 0.9999f);
                        float Dc_avg = (Dc_prev + Dc) / 2.0f;
                        upl_max += c_s_u_pl_neg * powf(1.0f - Dc_avg, c_p_decay) * delta_u;
                    } else {
                        float Dt_prev = Dt;
                        W_fric_p += friction_work; W_diss_p += friction_work;
                        Dt = fminf(W_diss_p / W_total_p, 0.9999f);
                        float Dt_avg = (Dt_prev + Dt) / 2.0f;
                        upl_max += c_s_u_pl_pos * powf(1.0f - Dt_avg, c_p_decay) * delta_u;
                    }
                    upl = upl_try;
                } else {
                    e_state = 0;
                    float slip_distance  = upl_min - upl;
                    float friction_work  = fabsf(friction * slip_distance);
                    if (e_dir == 0) {
                        float Dc_before = Dc;
                        W_fric_n += friction_work; W_diss_n += friction_work;
                        Dc = fminf(W_diss_n / W_total_n, 0.9999f);
                        float Dc_avg = (Dc_before + Dc) / 2.0f;
                        upl_max += c_s_u_pl_neg * powf(1.0f - Dc_avg, c_p_decay) * slip_distance;
                    } else {
                        float Dt_before = Dt;
                        W_fric_p += friction_work; W_diss_p += friction_work;
                        Dt = fminf(W_diss_p / W_total_p, 0.9999f);
                        float Dt_avg = (Dt_before + Dt) / 2.0f;
                        upl_max += c_s_u_pl_pos * powf(1.0f - Dt_avg, c_p_decay) * slip_distance;
                    }
                    float delta_new = upl_try - upl_min;
                    Ftrial = -friction + E0_eff * delta_new;

                    if (Dc >= 0.99f) {
                        Ftrial = 0.0f; e_state = 0;
                        upl += delta_f + Fp / E0_eff; upl_min = upl; e_dir = 0;
                    }
                    if (Ftrial >= f_thre_min_new) {
                        float delta_u_pl = delta_f - (Ftrial - Fp) / E0_eff;
                        upl += delta_u_pl; upl_min = upl;
                    } else {
                        float d_fric_updated = fminf(W_fric_n / W_total_n, 0.9999f);
                        e_state = 0;
                        float delta_x = delta_new - (f_thre_min_new + friction) / E0_eff;
                        xmin += delta_x;
                        f_thr_min = E0_eff * xmin * expf((1.0f - xmin / d_strain0_neg[f]) * d_alpha_neg[f]);
                        Ftrial = (1.0f - c_s_t * Dt) * f_thr_min * (1.0f - d_fric_updated);

                        float W_ext = fabsf(delta_x) * (fabsf(f_thre_min_new) + fabsf(Ftrial)) / 2.0f;
                        float W_e0  = 0.5f * f_thre_min_new * f_thre_min_new / E0_eff;
                        float W_e1  = 0.5f * Ftrial * Ftrial / E0_eff;
                        float dW_pl = W_ext - (W_e1 - W_e0);
                        W_plas_n += fabsf(dW_pl); W_diss_n = W_plas_n + W_fric_n;

                        float delta_u_pl = delta_f - (Ftrial - Fp) / E0_eff;

                        float Dc_prev = Dc;
                        Dc = fminf(W_diss_n / W_total_n, 0.9999f);
                        float Dc_strength = 1.0f - f_thr_min / (xmin * E0_eff);
                        if (Dc_strength > 0.9999f) Dc = 0.9999f;

                        upl += delta_u_pl; upl_min = upl;
                        float Dc_avg = (Dc + Dc_prev) / 2.0f;
                        upl_max += c_s_u_pl_neg * powf(1.0f - Dc_avg, c_p_decay) * delta_x;
                        e_dir = 0;
                    }
                }
            }
        }

        // Accumulate to float64 (area already encoded in fiber weight)
        sumF += (double)Ftrial;
        // Tangent: consistent (e_state*E0, fast) or initial E0 (robust fallback).
        sumK += concrete_init_tan ? (double)E0_eff
                                  : (double)e_state * (double)E0_eff;

        // Enforce damage monotonicity
        Dt = fmaxf(Dt, d_t[id]);
        Dc = fmaxf(Dc, d_c[id]);

        // Write trial state (float32)
        F_prev_trial[id]           = Ftrial;
        u_pl_trial[id]             = upl;
        u_pl_min_trial[id]         = upl_min;
        u_pl_max_trial[id]         = upl_max;
        d_c_trial[id]              = Dc;
        d_t_trial[id]              = Dt;
        x_max_trial[id]            = xmax;
        x_min_trial[id]            = xmin;
        f_thre_max_trial[id]       = f_thr_max;
        f_thre_min_trial[id]       = f_thr_min;
        W_dissipated_pos_trial[id] = W_diss_p;
        W_dissipated_neg_trial[id] = W_diss_n;
        W_friction_pos_trial[id]   = W_fric_p;
        W_friction_neg_trial[id]   = W_fric_n;
        W_plastic_pos_trial[id]    = W_plas_p;
        W_plastic_neg_trial[id]    = W_plas_n;
        energy_direction_trial[id] = e_dir;
        f_peak_pos_trial[id]       = f_peak_p;
        e_state_prev_trial[id]     = e_state;
    }

    // float64 block reduction → write GP stress/stiffness
    double S_F = reduce_sum_256(sumF);
    double S_K = reduce_sum_256(sumK);

    if (threadIdx.x == 0) {
        u_trial[id_gp]    = u;
        STRESS_con[id_gp] = S_F;
        TAN_con[id_gp]    = S_K;
    }
}


// ============================================================================
// Kernel 2: integrate section (3D version)
//
// Integrates GP stresses/tangents into section forces {N, Mz, My} and
// 3×3 symmetric section tangent, matching OpenSees FiberSection3d.cpp:
//
//   N   = Σ_gp  W0[gp] · σ_gp           (W0 = A_gp)
//   Mz  = Σ_gp  W1[gp] · σ_gp           (W1 = -y_gp · A_gp)
//   My  = Σ_gp  W2[gp] · σ_gp           (W2 = +z_gp · A_gp)
//
//   K[0,0] = Σ W0·E     K[0,1]=K[1,0] = Σ W1·E   K[0,2]=K[2,0] = Σ W2·E
//   K[1,1] = Σ W3·E     K[1,2]=K[2,1] = Σ W4·E
//   K[2,2] = Σ W5·E
//   where W3 = y²·A, W4 = -y·z·A, W5 = z²·A
//
// Elastic deck slab (gp_deck > 0):
//   Deck is cast stress-free at Dis_ref (Phase-1A deformation).
//   Deck elastic strain = (Dis_cro - Dis_ref) projected onto each deck GP.
//   W0d..W5d encode deck area/inertia; E_deck is deck concrete modulus.
//   Pass gp_deck=0 to skip deck loop entirely (bridge model, flanges in damage).
//
// Output layout:
//   RFORCES_cro[3*n_cro]:           {N, Mz, My} per cross-section
//   Tangent_modulus_cro[n_cro*9]:   3×3 row-major per cross-section
//     [0]=K00, [1]=K01, [2]=K02,
//     [3]=K10, [4]=K11, [5]=K12,
//     [6]=K20, [7]=K21, [8]=K22
// ============================================================================
extern "C"
__global__ void section_integrate_kernel_3d(
    const double* __restrict__ STRESS_con,          // [n_cro, gp_concrete]
    const double* __restrict__ TAN_con,             // [n_cro, gp_concrete]
    double* __restrict__ RFORCES_cro,               // [3 * n_cro]
    double* __restrict__ Tangent_modulus_cro,       // [n_cro * 9]  (3×3 per section)
    const double* __restrict__ W0,                  // [gp_concrete]  A_gp
    const double* __restrict__ W1,                  // [gp_concrete] -y_gp * A_gp
    const double* __restrict__ W2,                  // [gp_concrete] +z_gp * A_gp
    const double* __restrict__ W3,                  // [gp_concrete]  y_gp² * A_gp
    const double* __restrict__ W4,                  // [gp_concrete] -y_gp * z_gp * A_gp
    const double* __restrict__ W5,                  // [gp_concrete]  z_gp² * A_gp
    int gp_concrete, int n_cro,
    // --- Elastic deck slab (skip when gp_deck == 0) ---
    const double* __restrict__ Dis_cro,             // [3*n_cro]  current section deformation
    const double* __restrict__ Dis_ref,             // [3*n_cro]  Phase-1A ref (NULL if gp_deck==0)
    const double* __restrict__ y_deck,              // [gp_deck]
    const double* __restrict__ z_deck,              // [gp_deck]
    const double* __restrict__ W0d,                 // [gp_deck]  A_d (deck GP area weight)
    const double* __restrict__ W1d,                 // [gp_deck] -y_d * A_d
    const double* __restrict__ W2d,                 // [gp_deck] +z_d * A_d
    const double* __restrict__ W3d,                 // [gp_deck]  y_d² * A_d
    const double* __restrict__ W4d,                 // [gp_deck] -y_d*z_d * A_d
    const double* __restrict__ W5d,                 // [gp_deck]  z_d² * A_d
    int gp_deck,
    double E_deck
)
{
    const int cro = blockIdx.x;
    if (cro >= n_cro) return;

    const int tid = threadIdx.x;

    // Local float64 accumulators
    double lF0 = 0.0, lF1 = 0.0, lF2 = 0.0;
    double lT00 = 0.0, lT01 = 0.0, lT02 = 0.0;
    double lT11 = 0.0, lT12 = 0.0;
    double lT22 = 0.0;

    for (int gp = tid; gp < gp_concrete; gp += blockDim.x)
    {
        const int id_gc = cro * gp_concrete + gp;
        const double sig = STRESS_con[id_gc];
        const double tan = TAN_con[id_gc];

        const double w0 = W0[gp];
        const double w1 = W1[gp];
        const double w2 = W2[gp];
        const double w3 = W3[gp];
        const double w4 = W4[gp];
        const double w5 = W5[gp];

        // Section forces
        lF0 += w0 * sig;   // N  = Σ A·σ
        lF1 += w1 * sig;   // Mz = Σ (-y)·A·σ
        lF2 += w2 * sig;   // My = Σ (+z)·A·σ

        // Section stiffness (upper triangle, symmetric)
        lT00 += w0 * tan;  // K_NN   = Σ A·E
        lT01 += w1 * tan;  // K_NMz  = Σ (-y)·A·E
        lT02 += w2 * tan;  // K_NMy  = Σ (+z)·A·E
        lT11 += w3 * tan;  // K_MzMz = Σ y²·A·E
        lT12 += w4 * tan;  // K_MzMy = Σ (-yz)·A·E
        lT22 += w5 * tan;  // K_MyMy = Σ z²·A·E
    }

    // --- Elastic deck slab: stress-free at Dis_ref, active when gp_deck > 0 ---
    if (gp_deck > 0) {
        double dEps = Dis_cro[3*cro+0] - Dis_ref[3*cro+0];
        double dKz  = Dis_cro[3*cro+1] - Dis_ref[3*cro+1];
        double dKy  = Dis_cro[3*cro+2] - Dis_ref[3*cro+2];
        for (int j = tid; j < gp_deck; j += blockDim.x) {
            double eps_j = dEps - y_deck[j]*dKz + z_deck[j]*dKy;
            double sig_j = E_deck * eps_j;
            lF0  += W0d[j] * sig_j;
            lF1  += W1d[j] * sig_j;
            lF2  += W2d[j] * sig_j;
            lT00 += W0d[j] * E_deck;
            lT01 += W1d[j] * E_deck;
            lT02 += W2d[j] * E_deck;
            lT11 += W3d[j] * E_deck;
            lT12 += W4d[j] * E_deck;
            lT22 += W5d[j] * E_deck;
        }
    }

    // Block reductions
    double F0  = reduce_sum_256(lF0);
    double F1  = reduce_sum_256(lF1);
    double F2  = reduce_sum_256(lF2);
    double T00 = reduce_sum_256(lT00);
    double T01 = reduce_sum_256(lT01);
    double T02 = reduce_sum_256(lT02);
    double T11 = reduce_sum_256(lT11);
    double T12 = reduce_sum_256(lT12);
    double T22 = reduce_sum_256(lT22);

    if (tid == 0)
    {
        // Section forces: {N, Mz, My}
        RFORCES_cro[3 * cro + 0] = F0;
        RFORCES_cro[3 * cro + 1] = F1;
        RFORCES_cro[3 * cro + 2] = F2;

        // 3×3 symmetric section tangent (row-major, 9 entries per section)
        const int base = cro * 9;
        Tangent_modulus_cro[base + 0] = T00;  // K[0,0]
        Tangent_modulus_cro[base + 1] = T01;  // K[0,1]
        Tangent_modulus_cro[base + 2] = T02;  // K[0,2]
        Tangent_modulus_cro[base + 3] = T01;  // K[1,0] (symmetric)
        Tangent_modulus_cro[base + 4] = T11;  // K[1,1]
        Tangent_modulus_cro[base + 5] = T12;  // K[1,2]
        Tangent_modulus_cro[base + 6] = T02;  // K[2,0] (symmetric)
        Tangent_modulus_cro[base + 7] = T12;  // K[2,1] (symmetric)
        Tangent_modulus_cro[base + 8] = T22;  // K[2,2]
    }
}
