// fiber_section.cu  (mixed precision: fiber=float32, GP accumulation+Kernel2=float64)
//
// CUDA kernels for fiber section update and section integration.
// - Kernel 1 fiber computation: float32 for performance
// - Kernel 1 GP accumulation (sumF/sumK -> STRESS_con/TAN_con): float64 for accuracy
// - Kernel 2: all float64
// - Adds c_p_decay power law for upl_min/upl_max plastic strain evolution
// - Synchronized with cuda_concrete_model.cu energy-based damage implementation
// - y_concrete and W0/W1/W2 are passed as device pointers (NOT constant memory).
// - One block per (section, gauss-point). BlockDim.x must be 256.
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

// ---------------- Scalar constants: float32 for fiber computation ----------------
__constant__ float c_E0;         // core concrete E0 / n_fiber
__constant__ float c_E0_cover;   // cover concrete E0 / n_fiber
__constant__ float c_s_c, c_s_t;
__constant__ float c_s_friction_pos, c_s_friction_neg;
__constant__ float c_s_u_pl_pos, c_s_u_pl_neg;
__constant__ float c_p_decay;    // power decay exponent for upl_min/upl_max evolution

// NOTE: Large fiber parameter arrays passed as kernel parameters (global memory)
// to avoid exceeding CUDA's 64KB constant memory limit.

// ---------------- Helpers ----------------
// Row-major indexing for GPU layout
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
// Used for accurate GP stress/stiffness accumulation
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


// ---------------- Kernel 1: update concrete fibers (float32) ----------------
//
// Per-fiber computation: float32 for performance
// GP strain/delta computed in float64, cast to float32 for fiber computation
// Accumulation sumF/sumK: float64 (cast from float32 results before reduction)
// Includes p_decay power law: upl_min/max += s_u_pl * (1-d)^p_decay * delta
//
extern "C"
__global__ void concrete_gp_update_kernel(
    const double* __restrict__ Dis_cro,      // [2*n_cro]  float64
    const double* __restrict__ y_concrete,   // [gp_concrete]  float64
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
    // Fiber parameter arrays (float32, global memory) — core and cover fully independent
    const float* __restrict__ d_strain0_pos_core,
    const float* __restrict__ d_strain0_neg_core,
    const float* __restrict__ d_alpha_pos_core,
    const float* __restrict__ d_alpha_neg_core,
    const float* __restrict__ d_strain_peak_pos_core,
    const float* __restrict__ d_W_total_pos_core,
    const float* __restrict__ d_W_total_neg_core,
    const float* __restrict__ d_f_peak_pos_core,
    const float* __restrict__ d_strain0_pos_cover,
    const float* __restrict__ d_strain0_neg_cover,
    const float* __restrict__ d_alpha_pos_cover,
    const float* __restrict__ d_alpha_neg_cover,
    const float* __restrict__ d_strain_peak_pos_cover,
    const float* __restrict__ d_W_total_pos_cover,
    const float* __restrict__ d_W_total_neg_cover,
    const float* __restrict__ d_f_peak_pos_cover,
    // Sizes
    int n_fiber, int gp_concrete, int n_cro, int num_core
)
{
    const int cro = blockIdx.x;   // section index
    const int gp  = blockIdx.y;   // gauss point index
    if (cro >= n_cro || gp >= gp_concrete) return;

    const int tid = threadIdx.x;  // must be 256

    // Section deformation (float64 from structural solver)
    const double strain_00 = Dis_cro[2 * cro + 0];
    const double zeta      = Dis_cro[2 * cro + 1];

    // GP strain & delta (float64 for accuracy)
    const double y = y_concrete[gp];
    const double u = strain_00 - y * zeta;

    const int id_gp = idx_gc(gp, cro, gp_concrete);
    const double u_prev_old = u_prev[id_gp];
    const double delta = u - u_prev_old;

    // Cast delta to float32 for fiber computation
    const float delta_f = (float)delta;

    // Select E0 and fiber parameter arrays based on core/cover
    const bool is_core = (gp < num_core);
    const float E0_eff = is_core ? c_E0 : c_E0_cover;
    const float* d_strain0_pos   = is_core ? d_strain0_pos_core   : d_strain0_pos_cover;
    const float* d_strain0_neg   = is_core ? d_strain0_neg_core   : d_strain0_neg_cover;
    const float* d_alpha_pos     = is_core ? d_alpha_pos_core     : d_alpha_pos_cover;
    const float* d_alpha_neg     = is_core ? d_alpha_neg_core     : d_alpha_neg_cover;
    const float* d_strain_peak_pos = is_core ? d_strain_peak_pos_core : d_strain_peak_pos_cover;

    // float64 accumulators for GP stress/stiffness
    double sumF = 0.0;
    double sumK = 0.0;

    // Loop over fibers (thread-stride loop)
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
        float W_diss_p = W_dissipated_pos[id];
        float W_diss_n = W_dissipated_neg[id];
        float W_fric_p = W_friction_pos[id];
        float W_fric_n = W_friction_neg[id];
        float W_plas_p = W_plastic_pos[id];
        float W_plas_n = W_plastic_neg[id];
        int   e_dir    = energy_direction[id];
        float f_peak_p = f_peak_pos[id];
        int   e_st_prev = e_state_prev[id];

        // Select energy parameters based on core/cover (float32)
        float W_total_p, W_total_n;
        if (is_core) {
            W_total_p = d_W_total_pos_core[f];
            W_total_n = d_W_total_neg_core[f];
            if (f_peak_p == 0.0f) {
                f_peak_p = d_f_peak_pos_core[f];
            }
        } else {
            W_total_p = d_W_total_pos_cover[f];
            W_total_n = d_W_total_neg_cover[f];
            if (f_peak_p == 0.0f) {
                f_peak_p = d_f_peak_pos_cover[f];
            }
        }

        float Ftrial = Fp + E0_eff * delta_f;
        int e_state = 1;  // elastic state flag

        // Skip if delta negligible (use float64 delta for threshold check)
        if (fabs(delta) < 1e-14) {
            sumF += (double)Fp;
            sumK += (double)e_st_prev * (double)E0_eff;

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

        // Calculate friction damage
        float d_friction_pos = W_fric_p / W_total_p;
        d_friction_pos = fminf(d_friction_pos, 0.9999f);

        float d_friction_neg = W_fric_n / W_total_n;
        d_friction_neg = fminf(d_friction_neg, 0.9999f);

        // Calculate threshold forces with friction damage
        float f_thre_max_new = (1.0f - c_s_c * Dc) * f_thr_max * (1.0f - d_friction_pos);
        float f_thre_min_new = (1.0f - c_s_t * Dt) * f_thr_min * (1.0f - d_friction_neg);

        // Friction force
        float friction = 0.0f;
        if (e_dir == 1 && Dt < 0.99f) {
            friction = c_s_friction_pos * (1.0f - c_s_c * Dc) * f_peak_p;
        } else if (e_dir == 0 && Dc < 0.99f) {
            friction = c_s_friction_neg * (1.0f - c_s_c * Dc) * f_peak_p;
        }

        // ========== POSITIVE LOADING (delta_f > 0) ==========
        if (delta_f > 0.0f)
        {
            // State 0: u_pl == u_pl_max (on backbone)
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

                    float W_external      = delta_x * (f_thre_max_new + Ftrial) / 2.0f;
                    float W_elastic_start = 0.5f * f_thre_max_new * f_thre_max_new / E0_eff;
                    float W_elastic_end   = 0.5f * Ftrial * Ftrial / E0_eff;
                    float delta_W_plastic = W_external - (W_elastic_end - W_elastic_start);
                    W_plas_p += fabsf(delta_W_plastic);
                    W_diss_p  = W_plas_p + W_fric_p;

                    float delta_u_pl = delta_f - (Ftrial - Fp) / E0_eff;

                    if (xmax >= d_strain_peak_pos[f]) {
                        f_peak_p = f_thr_max;
                    }

                    float Dt_prev = Dt;
                    Dt = W_diss_p / W_total_p;
                    Dt = fminf(Dt, 0.9999f);
                    float Dt_strength = 1.0f - f_thr_max / (xmax * E0_eff);
                    if (Dt_strength > 0.9999f) { Dt = 0.9999f; }

                    upl    += delta_u_pl;
                    upl_max = upl;
                    float Dt_avg = (Dt + Dt_prev) / 2.0f;
                    upl_min += c_s_u_pl_pos * powf(1.0f - Dt_avg, c_p_decay) * delta_u_pl;
                    e_dir = 1;
                }
            }
            // Friction-controlled states
            else if (Ftrial > friction)
            {
                float upl_try = upl + delta_f - (friction - Fp) / E0_eff;

                if (upl_try <= upl_max) {
                    e_state = 0;
                    Ftrial  = friction;
                    float delta_u      = upl_try - upl;
                    float friction_work = fabsf(friction * delta_u);

                    if (e_dir == 1) {
                        float Dt_prev = Dt;
                        W_fric_p += friction_work;
                        W_diss_p += friction_work;
                        Dt = W_diss_p / W_total_p;
                        Dt = fminf(Dt, 0.9999f);
                        float Dt_avg = (Dt_prev + Dt) / 2.0f;
                        upl_min += c_s_u_pl_pos * powf(1.0f - Dt_avg, c_p_decay) * delta_u;
                    } else {
                        float Dc_prev = Dc;
                        W_fric_n += friction_work;
                        W_diss_n += friction_work;
                        Dc = W_diss_n / W_total_n;
                        Dc = fminf(Dc, 0.9999f);
                        float Dc_avg = (Dc_prev + Dc) / 2.0f;
                        upl_min += c_s_u_pl_neg * powf(1.0f - Dc_avg, c_p_decay) * delta_u;
                    }
                    upl = upl_try;
                }
                else {
                    e_state = 0;
                    float slip_distance  = upl_max - upl;
                    float friction_work  = fabsf(friction * slip_distance);

                    if (e_dir == 1) {
                        float Dt_before = Dt;
                        W_fric_p += friction_work;
                        W_diss_p += friction_work;
                        Dt = W_diss_p / W_total_p;
                        Dt = fminf(Dt, 0.9999f);
                        float Dt_avg = (Dt_before + Dt) / 2.0f;
                        upl_min += c_s_u_pl_pos * powf(1.0f - Dt_avg, c_p_decay) * slip_distance;
                    } else {
                        float Dc_before = Dc;
                        W_fric_n += friction_work;
                        W_diss_n += friction_work;
                        Dc = W_diss_n / W_total_n;
                        Dc = fminf(Dc, 0.9999f);
                        float Dc_avg = (Dc_before + Dc) / 2.0f;
                        upl_min += c_s_u_pl_neg * powf(1.0f - Dc_avg, c_p_decay) * slip_distance;
                    }

                    float delta_new = upl_try - upl_max;
                    Ftrial = friction + E0_eff * delta_new;

                    if (Dt >= 0.99f) {
                        e_state = 0;
                        Ftrial  = 0.0f;
                        upl    += delta_f + Fp / E0_eff;
                        upl_max = upl;
                        e_dir   = 1;
                    }

                    if (Ftrial <= f_thre_max_new) {
                        float delta_u_pl = delta_f - (Ftrial - Fp) / E0_eff;
                        upl    += delta_u_pl;
                        upl_max = upl;
                    }
                    else {
                        float d_fric_updated = W_fric_p / W_total_p;
                        d_fric_updated = fminf(d_fric_updated, 0.9999f);

                        e_state = 0;
                        float delta_x = delta_new - (f_thre_max_new - friction) / E0_eff;
                        xmax += delta_x;
                        f_thr_max = E0_eff * xmax * expf((1.0f - xmax / d_strain0_pos[f]) * d_alpha_pos[f]);
                        Ftrial = (1.0f - c_s_c * Dc) * f_thr_max * (1.0f - d_fric_updated);

                        float W_external      = delta_x * (f_thre_max_new + Ftrial) / 2.0f;
                        float W_elastic_start = 0.5f * f_thre_max_new * f_thre_max_new / E0_eff;
                        float W_elastic_end   = 0.5f * Ftrial * Ftrial / E0_eff;
                        float delta_W_plastic = W_external - (W_elastic_end - W_elastic_start);
                        W_plas_p += fabsf(delta_W_plastic);
                        W_diss_p  = W_plas_p + W_fric_p;

                        float delta_u_pl = delta_f - (Ftrial - Fp) / E0_eff;

                        if (xmax >= d_strain_peak_pos[f]) {
                            f_peak_p = f_thr_max;
                        }

                        float Dt_prev = Dt;
                        Dt = W_diss_p / W_total_p;
                        Dt = fminf(Dt, 0.9999f);
                        float Dt_strength = 1.0f - f_thr_max / (xmax * E0_eff);
                        if (Dt_strength > 0.9999f) { Dt = 0.9999f; }

                        upl    += delta_u_pl;
                        upl_max = upl;
                        float Dt_avg = (Dt + Dt_prev) / 2.0f;
                        upl_min += c_s_u_pl_pos * powf(1.0f - Dt_avg, c_p_decay) * delta_x;
                        e_dir = 1;
                    }
                }
            }
        }
        // ========== NEGATIVE LOADING (delta_f < 0) ==========
        else
        {
            // State 0: u_pl == u_pl_min (on backbone)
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

                    float W_external      = fabsf(delta_x) * (fabsf(f_thre_min_new) + fabsf(Ftrial)) / 2.0f;
                    float W_elastic_start = 0.5f * f_thre_min_new * f_thre_min_new / E0_eff;
                    float W_elastic_end   = 0.5f * Ftrial * Ftrial / E0_eff;
                    float delta_W_plastic = W_external - (W_elastic_end - W_elastic_start);
                    W_plas_n += fabsf(delta_W_plastic);
                    W_diss_n  = W_plas_n + W_fric_n;

                    float delta_u_pl = delta_f - (Ftrial - Fp) / E0_eff;

                    float Dc_prev = Dc;
                    Dc = W_diss_n / W_total_n;
                    Dc = fminf(Dc, 0.9999f);
                    float Dc_strength = 1.0f - f_thr_min / (xmin * E0_eff);
                    if (Dc_strength > 0.9999f) { Dc = 0.9999f; }

                    upl    += delta_u_pl;
                    upl_min = upl;
                    float Dc_avg = (Dc + Dc_prev) / 2.0f;
                    upl_max += c_s_u_pl_neg * powf(1.0f - Dc_avg, c_p_decay) * delta_u_pl;
                    e_dir = 0;
                }
            }
            // Friction-controlled states
            else if (Ftrial < -friction)
            {
                float upl_try = upl + delta_f - ((-friction) - Fp) / E0_eff;

                if (upl_try >= upl_min) {
                    e_state = 0;
                    Ftrial  = -friction;
                    float delta_u      = upl_try - upl;
                    float friction_work = fabsf(friction * delta_u);

                    if (e_dir == 0) {
                        float Dc_prev = Dc;
                        W_fric_n += friction_work;
                        W_diss_n += friction_work;
                        Dc = W_diss_n / W_total_n;
                        Dc = fminf(Dc, 0.9999f);
                        float Dc_avg = (Dc_prev + Dc) / 2.0f;
                        upl_max += c_s_u_pl_neg * powf(1.0f - Dc_avg, c_p_decay) * delta_u;
                    } else {
                        float Dt_prev = Dt;
                        W_fric_p += friction_work;
                        W_diss_p += friction_work;
                        Dt = W_diss_p / W_total_p;
                        Dt = fminf(Dt, 0.9999f);
                        float Dt_avg = (Dt_prev + Dt) / 2.0f;
                        upl_max += c_s_u_pl_pos * powf(1.0f - Dt_avg, c_p_decay) * delta_u;
                    }
                    upl = upl_try;
                }
                else {
                    e_state = 0;
                    float slip_distance  = upl_min - upl;
                    float friction_work  = fabsf(friction * slip_distance);

                    if (e_dir == 0) {
                        float Dc_before = Dc;
                        W_fric_n += friction_work;
                        W_diss_n += friction_work;
                        Dc = W_diss_n / W_total_n;
                        Dc = fminf(Dc, 0.9999f);
                        float Dc_avg = (Dc_before + Dc) / 2.0f;
                        upl_max += c_s_u_pl_neg * powf(1.0f - Dc_avg, c_p_decay) * slip_distance;
                    } else {
                        float Dt_before = Dt;
                        W_fric_p += friction_work;
                        W_diss_p += friction_work;
                        Dt = W_diss_p / W_total_p;
                        Dt = fminf(Dt, 0.9999f);
                        float Dt_avg = (Dt_before + Dt) / 2.0f;
                        upl_max += c_s_u_pl_pos * powf(1.0f - Dt_avg, c_p_decay) * slip_distance;
                    }

                    float delta_new = upl_try - upl_min;
                    Ftrial = -friction + E0_eff * delta_new;

                    if (Dc >= 0.99f) {
                        Ftrial  = 0.0f;
                        e_state = 0;
                        upl    += delta_f + Fp / E0_eff;
                        upl_min = upl;
                        e_dir   = 0;
                    }

                    if (Ftrial >= f_thre_min_new) {
                        float delta_u_pl = delta_f - (Ftrial - Fp) / E0_eff;
                        upl    += delta_u_pl;
                        upl_min = upl;
                    }
                    else {
                        float d_fric_updated = W_fric_n / W_total_n;
                        d_fric_updated = fminf(d_fric_updated, 0.9999f);

                        e_state = 0;
                        float delta_x = delta_new - (f_thre_min_new + friction) / E0_eff;
                        xmin += delta_x;
                        f_thr_min = E0_eff * xmin * expf((1.0f - xmin / d_strain0_neg[f]) * d_alpha_neg[f]);
                        Ftrial = (1.0f - c_s_t * Dt) * f_thr_min * (1.0f - d_fric_updated);

                        float W_external      = fabsf(delta_x) * (fabsf(f_thre_min_new) + fabsf(Ftrial)) / 2.0f;
                        float W_elastic_start = 0.5f * f_thre_min_new * f_thre_min_new / E0_eff;
                        float W_elastic_end   = 0.5f * Ftrial * Ftrial / E0_eff;
                        float delta_W_plastic = W_external - (W_elastic_end - W_elastic_start);
                        W_plas_n += fabsf(delta_W_plastic);
                        W_diss_n  = W_plas_n + W_fric_n;

                        float delta_u_pl = delta_f - (Ftrial - Fp) / E0_eff;

                        float Dc_prev = Dc;
                        Dc = W_diss_n / W_total_n;
                        Dc = fminf(Dc, 0.9999f);
                        float Dc_strength = 1.0f - f_thr_min / (xmin * E0_eff);
                        if (Dc_strength > 0.9999f) { Dc = 0.9999f; }

                        upl    += delta_u_pl;
                        upl_min = upl;
                        float Dc_avg = (Dc + Dc_prev) / 2.0f;
                        upl_max += c_s_u_pl_neg * powf(1.0f - Dc_avg, c_p_decay) * delta_x;
                        e_dir = 0;
                    }
                }
            }
        }

        // Accumulate to float64 GP stress/stiffness
        sumF += (double)Ftrial;
        sumK += (double)e_state * (double)E0_eff;

        // Enforce damage monotonicity
        float Dt_committed = d_t[id];
        float Dc_committed = d_c[id];
        Dt = fmaxf(Dt, Dt_committed);
        Dc = fmaxf(Dc, Dc_committed);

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

    // float64 block reduction
    double S_F = reduce_sum_256(sumF);
    double S_K = reduce_sum_256(sumK);

    if (threadIdx.x == 0) {
        u_trial[id_gp]    = u;
        STRESS_con[id_gp] = S_F;
        TAN_con[id_gp]    = S_K;
    }
}

// ---------------- Kernel 2: integrate section with W0/W1/W2 (all float64) ----------------
extern "C"
__global__ void section_integrate_kernel(
    const double* __restrict__ STRESS_con,     // [gp_concrete, n_cro]
    const double* __restrict__ TAN_con,        // [gp_concrete, n_cro]
    double* __restrict__ RFORCES_cro,          // [2*n_cro]
    double* __restrict__ Tangent_modulus_cro,  // [(2*n_cro) x 2]
    const double* __restrict__ W0,             // [gp_concrete]
    const double* __restrict__ W1,             // [gp_concrete]
    const double* __restrict__ W2,             // [gp_concrete]
    int gp_concrete, int n_cro,
    double area_small_cir
)
{
    const int cro = blockIdx.x;
    if (cro >= n_cro) return;

    const int tid = threadIdx.x;

    double local_F0  = 0.0;
    double local_F1  = 0.0;
    double local_T00 = 0.0;
    double local_T01 = 0.0;
    double local_T11 = 0.0;
    __syncthreads();

    for (int gp = tid; gp < gp_concrete; gp += blockDim.x)
    {
        const int id_gc = cro * gp_concrete + gp;
        const double sig = STRESS_con[id_gc];
        const double tan = TAN_con[id_gc];

        const double w0 = W0[gp];
        const double w1 = W1[gp];
        const double w2 = W2[gp];

        local_F0  += w0 * sig;
        local_F1  += w1 * sig;
        local_T00 += w0 * tan;
        local_T01 += w1 * tan;
        local_T11 += w2 * tan;
    }

    double F0  = reduce_sum_256(local_F0);
    double F1  = reduce_sum_256(local_F1);
    double T00 = reduce_sum_256(local_T00);
    double T01 = reduce_sum_256(local_T01);
    double T11 = reduce_sum_256(local_T11);

    if (tid == 0)
    {
        const int id_center = cro * gp_concrete + 0;
        F0  += area_small_cir * STRESS_con[id_center];
        T00 += area_small_cir * TAN_con[id_center];

        RFORCES_cro[2 * cro + 0] = F0;
        RFORCES_cro[2 * cro + 1] = F1;

        const int r0 = 2 * cro;
        const int r1 = r0 + 1;
        Tangent_modulus_cro[r0 * 2 + 0] = T00;
        Tangent_modulus_cro[r0 * 2 + 1] = T01;
        Tangent_modulus_cro[r1 * 2 + 0] = T01;
        Tangent_modulus_cro[r1 * 2 + 1] = T11;
    }
}
