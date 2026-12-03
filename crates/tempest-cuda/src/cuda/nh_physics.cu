#include "nh_internal.cuh"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

using namespace tempest_cuda_internal;

namespace {

// WMO / NOAA / USDA-HWSD 15-row soil lookup table matching tempest_v2/soil_model.py:
// Columns: [0:theta_sat, 1:theta_fc, 2:theta_wilt, 3:b, 4:psi_sat(m), 5:ksat(m/s), 6:kappa_dry(W/mK), 7:kappa_sat(W/mK)]
__constant__ double c_soil_table[15][8] = {
    {0.000, 0.000, 0.000,  0.00, 0.000, 0.00e-6, 0.00, 0.60}, // 0: Water
    {0.482, 0.395, 0.286, 11.40, 0.405, 1.28e-6, 0.20, 1.25}, // 1: Clay (heavy)
    {0.470, 0.380, 0.270, 10.40, 0.350, 1.50e-6, 0.21, 1.30}, // 2: Silty clay
    {0.476, 0.367, 0.257,  8.52, 0.356, 2.17e-6, 0.22, 1.35}, // 3: Clay (light)
    {0.477, 0.350, 0.225,  7.75, 0.320, 2.80e-6, 0.23, 1.40}, // 4: Silty clay loam
    {0.465, 0.325, 0.198,  6.77, 0.299, 3.50e-6, 0.24, 1.45}, // 5: Clay loam
    {0.460, 0.315, 0.180,  5.30, 0.280, 4.20e-6, 0.24, 1.50}, // 6: Silt
    {0.485, 0.300, 0.150,  5.30, 0.260, 5.23e-6, 0.25, 1.55}, // 7: Silt loam
    {0.430, 0.310, 0.210,  6.00, 0.200, 4.80e-6, 0.25, 1.60}, // 8: Sandy clay
    {0.451, 0.283, 0.119,  5.39, 0.478, 3.38e-6, 0.25, 1.58}, // 9: Loam
    {0.420, 0.255, 0.135,  4.90, 0.290, 5.20e-6, 0.26, 1.70}, // 10: Sandy clay loam
    {0.435, 0.215, 0.084,  4.74, 0.141, 1.41e-5, 0.27, 1.80}, // 11: Sandy loam
    {0.410, 0.174, 0.068,  4.26, 0.090, 4.79e-5, 0.28, 2.00}, // 12: Loamy sand
    {0.395, 0.135, 0.045,  4.05, 0.121, 1.76e-4, 0.30, 2.20}, // 13: Sand
    {0.766, 0.663, 0.267,  6.10, 0.103, 2.00e-6, 0.05, 0.55}  // 14: Organic / Peat (Balsamo 2009 / Letts 2000)
};

// ECMWF HTESSEL 4-layer soil thicknesses [m]
__constant__ double c_soil_dz[4] = {0.07, 0.21, 0.72, 1.89};

// ---------------------------------------------------------------------------
// Shared Device Thermodynamics & Column Geometry Helpers
// ---------------------------------------------------------------------------

__device__ inline float es_water(float t_k) {
    const float t = fminf(fmaxf(t_k, 173.15f), 373.15f);
    return 611.21f * expf(17.502f * (t - T_FREEZE_F) / (t - 32.19f));
}

__device__ inline float es_ice(float t_k) {
    const float t = fminf(fmaxf(t_k, 150.0f), T_FREEZE_F);
    return 611.21f * expf(22.587f * (t - T_FREEZE_F) / (t + 0.7f));
}

__device__ inline float qsat_from_es(float es, float p_pa) {
    const float p = fmaxf(p_pa, 100.0f);
    const float ec = fminf(es, 0.90f * p);
    return EPS_MW_F * ec / fmaxf(p - (1.0f - EPS_MW_F) * ec, 100.0f);
}

__device__ inline float qsat_water(float t_k, float p_pa) {
    return qsat_from_es(es_water(t_k), p_pa);
}

__device__ inline float qsat_ice(float t_k, float p_pa) {
    return qsat_from_es(es_ice(t_k), p_pa);
}

__device__ inline float dqsat_water_dt(float t_k, float p_pa) {
    const float t = fminf(fmaxf(t_k, 173.15f), 373.15f);
    const float es = fminf(es_water(t), 0.90f * fmaxf(p_pa, 100.0f));
    const float qs = qsat_from_es(es, p_pa);
    const float dlne = 4217.28192f / ((t - 32.19f) * (t - 32.19f));
    return qs * p_pa / fmaxf(p_pa - (1.0f - EPS_MW_F) * es, 100.0f) * dlne;
}

__device__ inline float dqsat_ice_dt(float t_k, float p_pa) {
    const float t = fminf(fmaxf(t_k, 150.0f), T_FREEZE_F);
    const float es = fminf(es_ice(t), 0.90f * fmaxf(p_pa, 100.0f));
    const float qs = qsat_from_es(es, p_pa);
    const float dlne = 6185.45015f / ((t + 0.7f) * (t + 0.7f));
    return qs * p_pa / fmaxf(p_pa - (1.0f - EPS_MW_F) * es, 100.0f) * dlne;
}

__device__ inline void eval_cell_thermo(
    const NhGridConfig& cfg,
    const DeviceStaticGrid& g,
    int32_t k, int32_t col, float hs, float pi_sfc_f,
    const float* thp, const float* pip,
    const float* qv, const float* qc, const float* qr,
    const float* qi, const float* qs, const float* qg,
    float& z_s, float& dz_k,
    float& thb, float& pib,
    float& th_tot, float& pi_tot,
    float& t_k, float& p_pa, float& rho
) {
    const size_t n2 = static_cast<size_t>(cfg.ny) * cfg.nx;
    const size_t idx = static_cast<size_t>(k) * n2 + col;
    z_s = g.zeta_s_f[k] + g.b_s_f[k] * hs;
    dz_k = fmaxf(1.0f, (1.0f + g.db_s_f[k] * hs) * g.dzeta_f[k]);
    eval_theta_pi_bar_f32(
        z_s, static_cast<float>(cfg.theta_sfc_k), pi_sfc_f, static_cast<float>(cfg.n_ref_s), thb, pib
    );
    th_tot = fmaxf(50.0f, thb + thp[idx]);
    pi_tot = fmaxf(1e-4f, pib + pip[idx]);
    t_k = fmaxf(140.0f, th_tot * pi_tot);
    p_pa = P0_PA_F * powf(pi_tot, 1.0f / KAPPA_F);
    float qv_v = 0.0f, qhyd = 0.0f;
    if (cfg.has_moist) {
        if (qv) qv_v = fmaxf(0.0f, qv[idx]);
        if (qc) qhyd += fmaxf(0.0f, qc[idx]);
        if (qr) qhyd += fmaxf(0.0f, qr[idx]);
        if (qi) qhyd += fmaxf(0.0f, qi[idx]);
        if (qs) qhyd += fmaxf(0.0f, qs[idx]);
        if (qg) qhyd += fmaxf(0.0f, qg[idx]);
    }
    const float tv = t_k * fmaxf(0.5f, 1.0f + EPS_V_F * qv_v - qhyd);
    rho = fmaxf(1e-5f, p_pa / (R_D_F * tv));
}

// Exact compressible constant-density Exner update:
// From p = p0 * pi^(cp/Rd) = rho * Rd * theta_v * pi => pi^(cv/Rd) = (Rd/p0) * rho * theta_v.
// Holding cell density rho fixed across a diabatic/phase/mixing change (thv_old -> thv_new),
// optionally multiplied by a gas mass factor (1 + dm_rel) for surface evaporation (LHF):
//   pi_new = pi_old * ((1 + dm_rel) * thv_new / thv_old)^(Rd / cv).
// Uses double + log1p/expm1 to avoid FP32 cancellation on small radiative tendencies.
__device__ inline void update_pip_diabatic_const_rho(
    float pib, float thv_old, float thv_new, float* pip_ptr, double dm_rel = 0.0
) {
    if (!pip_ptr || thv_old <= 1e-3f || thv_new <= 1e-3f) return;
    const double pi_old = fmax(1e-4, static_cast<double>(pib) + static_cast<double>(*pip_ptr));
    const double d_thv = (static_cast<double>(thv_new) - static_cast<double>(thv_old)) / static_cast<double>(thv_old);
    const double d_rel = d_thv + dm_rel * (1.0 + d_thv);
    if (fabs(d_rel) < 1e-13) return;
    const double dpi = pi_old * expm1((R_D / CV_D) * log1p(fmax(-0.5, fmin(1.0, d_rel))));
    *pip_ptr = static_cast<float>(static_cast<double>(*pip_ptr) + dpi);
}

// ===========================================================================
// PILLAR 3 (Radiation): ECMWF ecRad Delta-Eddington + Meador-Weaver + Adding
// ===========================================================================

__device__ inline float planck_frac_above_nu(float nu_cm, float t_k) {
    // Widger & Woodall (1976) normalized Planck integral fraction for wavenumber > nu_cm [cm^-1]
    // c2 = h*c/k_B = 1.438775 cm*K
    const float x = 1.438775f * nu_cm / fmaxf(t_k, 140.0f);
    if (x <= 1e-4f) return 1.0f;
    if (x >= 45.0f) return 0.0f;
    float sum = 0.0f;
    const float x2 = x * x, x3 = x2 * x;
    for (int n = 1; n <= 6; ++n) {
        const float dn = static_cast<float>(n);
        const float inv_n = 1.0f / dn;
        sum += expf(-dn * x) * inv_n * (x3 + 3.0f * x2 * inv_n + 6.0f * x * inv_n * inv_n + 6.0f * inv_n * inv_n * inv_n);
    }
    // 15 / pi^4 = 0.15398973382026508
    return fminf(1.0f, fmaxf(0.0f, 0.15398973f * sum));
}

__device__ inline float lw_band_planck_flux(int band, float t_k) {
    const float tc = fmaxf(t_k, 140.0f);
    const float tc2 = tc * tc;
    const float b_tot = STEFAN_BOLTZMANN_F * tc2 * tc2;
    const float p580  = planck_frac_above_nu(580.0f, t_k);
    const float p800  = planck_frac_above_nu(800.0f, t_k);
    const float p1250 = planck_frac_above_nu(1250.0f, t_k);
    const float f1 = fmaxf(0.0f, p580 - p800);
    const float f2 = fmaxf(0.0f, p800 - p1250);
    const float f0 = fmaxf(0.0f, 1.0f - f1 - f2);
    if (band == 0) return b_tot * f0;
    if (band == 1) return b_tot * f1;
    return b_tot * f2;
}

__device__ inline void eval_layer_cloud_subgrid(
    float p_pa, float t_k, float z_agl, float dz, float rho,
    float qv, float qc, float qi, float qs, int enable_subgrid_rh, float lsm_v,
    float& cf_out, float& qc_rad, float& qi_rad
) {
    // Mixed-phase liquid fraction (IFS foealfa) using shared IFS Tetens es_water/es_ice.
    float f_liq = fminf(1.0f, fmaxf(0.0f, (t_k - 250.16f) / 23.0f));
    f_liq *= f_liq;
    const float es_mix = f_liq * es_water(t_k) + (1.0f - f_liq) * es_ice(t_k);
    const float qs_mix = fminf(0.1f, fmaxf(1e-7f, qsat_from_es(es_mix, p_pa)));
    const float rh = fminf(1.0f, fmaxf(0.0f, qv / qs_mix));

    // Classical Xu & Randall (1996) condensate-coupled cloud fraction (prevents zero-condensate stratus).
    const float q_cond = fmaxf(0.0f, qc + qi + 0.10f * qs);
    float cf_xr = 0.0f;
    if (q_cond > 1.0e-9f) {
        const float rh_c = fminf(rh, 0.9999f);
        const float denom = powf(fmaxf((1.0f - rh_c) * qs_mix, 1.0e-7f), 0.49f);
        cf_xr = powf(fmaxf(rh_c, 1.0e-4f), 0.25f) * (1.0f - expf(-100.0f * q_cond / denom));
    }

    // Lower critical RH over marine BL (lsm < 0.5) captures subgrid shallow marine Cu/Sc at 925-850 hPa;
    // land retains strict uc_low = 0.90 and z_agl >= 250 m guard against fake nocturnal surface stratus.
    const float uc_low = (lsm_v >= 0.5f) ? 0.90f : 0.84f;
    const float uc = (p_pa >= 80000.0f) ? uc_low : 0.86f;
    float cf_rh = 0.0f;
    if (enable_subgrid_rh != 0 && z_agl >= 250.0f && p_pa >= 15000.0f && rh > uc) {
        cf_rh = 1.0f - sqrtf(fmaxf(0.0f, (1.0f - rh) / fmaxf(1.0f - uc, 1e-4f)));
    }

    cf_out = fminf(1.0f, fmaxf(cf_xr, cf_rh));
    if (cf_out < 1e-3f) cf_out = 0.0f;

    // Optically thin subgrid condensate only where subgrid RH cloud activates above 250 m AGL.
    const float q_sub = (cf_rh > 1e-3f) ? (0.15f * cf_rh * cf_rh * (1.0f - uc) * qs_mix) : 0.0f;
    qc_rad = fmaxf(qc, f_liq * q_sub);
    qi_rad = fmaxf(qi, (1.0f - f_liq) * q_sub);
}

__device__ inline void calc_tripleclouds_overlap_uv(
    const float f_up[3], const float f_lo[3], float alpha, float alpha_inhom,
    float u_mat[3][3], float v_mat[3][3]
) {
    // Exact ecRad calc_alpha_overlap_matrix (radiation_overlap.F90) for 3 regions (0=clear, 1=thin, 2=thick).
    const float cf_u = f_up[1] + f_up[2];
    const float cf_l = f_lo[1] + f_lo[2];
    const float pcc = alpha * fmaxf(cf_u, cf_l) + (1.0f - alpha) * (cf_u + cf_l - cf_u * cf_l);

    float om[3][3] = {};
    om[0][0] = fmaxf(0.0f, 1.0f - pcc);
    if (cf_l > 1e-6f) {
        const float inv = 1.0f / cf_l;
        const float cl_new = fmaxf(0.0f, pcc - cf_u) * inv;
        om[0][1] = cl_new * f_lo[1];
        om[0][2] = cl_new * f_lo[2];
    }
    if (cf_u > 1e-6f) {
        const float inv = 1.0f / cf_u;
        const float cu_new = fmaxf(0.0f, pcc - cf_l) * inv;
        om[1][0] = cu_new * f_up[1];
        om[2][0] = cu_new * f_up[2];
    }
    const float fb = fmaxf(0.0f, cf_u + cf_l - pcc);
    if (fb > 1e-9f && cf_u > 1e-6f && cf_l > 1e-6f) {
        const float cu3 = f_up[2] / cf_u;
        const float cl3 = f_lo[2] / cf_l;
        const float pcc2 = alpha_inhom * fmaxf(cu3, cl3) + (1.0f - alpha_inhom) * (cu3 + cl3 - cu3 * cl3);
        om[1][1] = fb * fmaxf(0.0f, 1.0f - pcc2);
        om[1][2] = fb * fmaxf(0.0f, pcc2 - cu3);
        om[2][1] = fb * fmaxf(0.0f, pcc2 - cl3);
        om[2][2] = fb * fmaxf(0.0f, cu3 + cl3 - pcc2);
    }

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            u_mat[i][j] = (f_lo[j] > 1e-7f) ? (om[i][j] / f_lo[j]) : 0.0f;
            v_mat[j][i] = (f_up[i] > 1e-7f) ? (om[i][j] / f_up[i]) : 0.0f;
        }
    }
}

__device__ inline void eval_radiation_moist(
    const NhGridConfig& cfg, size_t idx,
    const float* qv, const float* qc, const float* qr, const float* qi, const float* qs,
    float& qv_v, float& qc_v, float& qr_v, float& qi_v, float& qs_v
) {
    qv_v = (cfg.has_moist && qv) ? fmaxf(0.0f, qv[idx]) : 0.0f;
    qc_v = (cfg.has_moist && qc) ? fmaxf(0.0f, qc[idx]) : 0.0f;
    qr_v = (cfg.has_moist && qr) ? fmaxf(0.0f, qr[idx]) : 0.0f;
    qi_v = (cfg.has_moist && qi) ? fmaxf(0.0f, qi[idx]) : 0.0f;
    qs_v = (cfg.has_moist && qs) ? fmaxf(0.0f, qs[idx]) : 0.0f;
}

__device__ inline void sw_two_stream_solve(
    float tau_tot, float sca_tot, float g_sca_tot, float mu0,
    float& r_diff, float& t_diff, float& r_dir, float& t_dir_diff, float& t_dir_dir
) {
    if (tau_tot < 1e-9f) {
        r_diff = 0.0f; t_diff = 1.0f; r_dir = 0.0f; t_dir_diff = 0.0f; t_dir_dir = 1.0f;
        return;
    }

    const float ssa = fminf(0.99999f, sca_tot / tau_tot);
    const float asym = (sca_tot > 1e-12f) ? fminf(0.95f, fmaxf(0.0f, g_sca_tot / sca_tot)) : 0.0f;

    // Delta-Eddington scaling (ecrad/radiation/radiation_delta_eddington.h)
    const float f = asym * asym;
    const float denom = fmaxf(1.0f - ssa * f, 1e-12f);
    const float od = tau_tot * denom;
    const float ssa_s = fminf(0.99999f, ssa * (1.0f - f) / denom);
    const float g_s = asym / (1.0f + asym);

    // Zdunkowski PIFM two-stream coefficients (ecrad/radiation_two_stream.F90)
    const float g1 = (8.0f - ssa_s * (5.0f + 3.0f * g_s)) * 0.25f;
    const float g2 = 3.0f * ssa_s * (1.0f - g_s) * 0.25f;
    const float g3 = (2.0f - 3.0f * g_s * mu0) * 0.25f;
    const float g4 = 1.0f - g3;
    const float a1 = g1 * g4 + g2 * g3;
    const float a2 = g1 * g3 + g2 * g4;
    const float k_exp = sqrtf(fmaxf((g1 - g2) * (g1 + g2), 1e-12f));

    float mu0_loc = mu0;
    if (fabsf(1.0f - k_exp * mu0_loc) < 1e-4f) {
        mu0_loc *= (1.0f - 1e-3f);
    }
    const float od_over_mu0 = fminf(50.0f, fmaxf(0.0f, od / mu0_loc));
    const float exp0 = expf(-od_over_mu0);
    t_dir_dir = exp0;

    const float k_mu0 = k_exp * mu0_loc;
    const float k_g3 = k_exp * g3;
    const float k_g4 = k_exp * g4;
    const float exp1 = expf(-fminf(50.0f, k_exp * od));
    const float exp2 = exp1 * exp1;
    const float k2e = 2.0f * k_exp * exp1;
    const float rtf = 1.0f / fmaxf(k_exp + g1 + (k_exp - g1) * exp2, 1e-12f);

    r_diff = fminf(1.0f, fmaxf(0.0f, g2 * (1.0f - exp2) * rtf));
    t_diff = fminf(1.0f - r_diff, fmaxf(0.0f, k2e * rtf));

    const float rtf_dir = mu0_loc * ssa_s * rtf / (1.0f - k_mu0 * k_mu0);
    r_dir = rtf_dir * ((1.0f - k_mu0) * (a2 + k_g3) - (1.0f + k_mu0) * (a2 - k_g3) * exp2 - k2e * (g3 - a2 * mu0_loc) * exp0);
    t_dir_diff = rtf_dir * (k2e * (g4 + a1 * mu0_loc) - exp0 * ((1.0f + k_mu0) * (a1 + k_g4) - (1.0f - k_mu0) * (a1 - k_g4) * exp2));
    r_dir = fminf(mu0_loc, fmaxf(0.0f, r_dir));
    t_dir_diff = fminf(mu0_loc - r_dir, fmaxf(0.0f, t_dir_diff));
}

__device__ inline void sw_layer_region_optics(
    int band, float p_pa, float t_k, float z_agl, float dz, float rho, float lsm_v,
    float qv, float qc_rad, float qr, float qi_rad, float qs, float cf,
    float n_drop_m3, float co2_ppm, float mu0,
    float r_diff[3], float t_diff[3], float r_dir[3], float t_dir_diff[3], float t_dir_dir[3]
) {
    const float dp = rho * GRAVITY_F * dz;
    const float dm_air = dp / GRAVITY_F;
    const float dm_wv = fmaxf(0.0f, qv) * dm_air;
    const float p_scale = powf(fminf(fmaxf(p_pa / P0_PA_F, 1e-4f), 1.2f), 0.85f) * sqrtf(273.15f / fmaxf(t_k, 150.0f));
    const float dm_wv_p = dm_wv * p_scale;

    // Climatological boundary-layer aerosol integral over H_aer = 2000 m
    const float z_bot = fmaxf(0.0f, z_agl - 0.5f * dz);
    const float aer_frac = fmaxf(0.0f, expf(-z_bot / 2000.0f) - expf(-(z_bot + dz) / 2000.0f));
    const float aod550 = (lsm_v >= 0.5f) ? 0.10f : 0.06f;
    const float ssa_aer = (lsm_v >= 0.5f) ? 0.92f : 0.97f;
    const float g_aer = (lsm_v >= 0.5f) ? 0.70f : 0.75f;

    float od_gas = 0.0f, od_sca_ray = 0.0f, od_aer = 0.0f;
    if (band == 0) {
        od_sca_ray = 0.145f * (dp / 101325.0f);
        const float ln_p = logf(fmaxf(p_pa, 50.0f) / 3000.0f);
        const float o3_prof = expf(-0.5f * ln_p * ln_p / (1.1f * 1.1f));
        od_gas = 0.015f * (dp / 101325.0f) + 0.032f * o3_prof * (dp / 8000.0f);
        od_aer = aod550 * aer_frac;
    } else if (band == 1) {
        od_sca_ray = 0.015f * (dp / 101325.0f);
        od_gas = 0.0022f * dm_wv_p + 0.012f * (co2_ppm / 425.0f) * (dp / 101325.0f) * p_scale;
        od_aer = 0.50f * aod550 * aer_frac;
    } else {
        od_sca_ray = 0.003f * (dp / 101325.0f);
        od_gas = 0.105f * dm_wv_p + 0.045f * (co2_ppm / 425.0f) * (dp / 101325.0f) * p_scale;
        od_aer = 0.25f * aod550 * aer_frac;
    }

    const float tau_clr = od_gas + od_sca_ray + od_aer;
    const float sca_clr = od_sca_ray + od_aer * ssa_aer;
    const float g_sca_clr = od_aer * ssa_aer * g_aer;
    sw_two_stream_solve(tau_clr, sca_clr, g_sca_clr, mu0,
                        r_diff[0], t_diff[0], r_dir[0], t_dir_diff[0], t_dir_dir[0]);

    if (cf <= 0.0f) {
        r_diff[1] = 0.0f; t_diff[1] = 1.0f; r_dir[1] = 0.0f; t_dir_diff[1] = 0.0f; t_dir_dir[1] = 1.0f;
        r_diff[2] = 0.0f; t_diff[2] = 1.0f; r_dir[2] = 0.0f; t_dir_diff[2] = 0.0f; t_dir_dir[2] = 1.0f;
        return;
    }

    // In-cloud condensate + direct precipitation geometric cross-sections (Gamma Tripleclouds FSD=0.75)
    const float inv_cf = 1.0f / fmaxf(cf, 0.02f);
    const float lwc_ic = rho * fmaxf(0.0f, qc_rad) * inv_cf;
    const float iwc_ic = rho * fmaxf(0.0f, qi_rad) * inv_cf;
    const float tau_rain = 3.7f * rho * fmaxf(0.0f, qr) * dz * inv_cf;
    const float tau_snow = 8.0f * rho * fmaxf(0.0f, qs) * dz * inv_cf;
    const float ssa_rain = (band == 0) ? 0.999f : 0.96f;
    const float ssa_snow = (band == 0) ? 0.999f : 0.95f;
    float tau_cld = tau_rain + tau_snow;
    float sca_cld = tau_rain * ssa_rain + tau_snow * ssa_snow;
    float g_sca_cld = tau_rain * ssa_rain * 0.85f + tau_snow * ssa_snow * 0.82f;

    if (lwc_ic > 1e-8f) {
        const float re_l = fminf(50.0e-6f, fmaxf(4.0e-6f,
            cbrtf(3.0f * lwc_ic / (4.0f * PI_CONST_F * 1000.0f * 0.8f * fmaxf(n_drop_m3, 2e7f))) * 1.07f));
        const float tau_l = 1.5f * (lwc_ic * dz) / (1000.0f * re_l) * (1.0f + 1.1e-6f / re_l);
        const float ssa_l = (band == 0) ? 0.9999f :
                            ((band == 1) ? fminf(0.999f, fmaxf(0.975f, 0.997f - 60.0f * re_l))
                                         : fminf(0.992f, fmaxf(0.920f, 0.985f - 180.0f * re_l)));
        const float g_l = (band == 0) ? 0.855f : 0.820f;
        tau_cld += tau_l;
        sca_cld += tau_l * ssa_l;
        g_sca_cld += tau_l * ssa_l * g_l;
    }
    if (iwc_ic > 1e-8f) {
        const float re_um = fminf(100.0f, fmaxf(12.0f, 28.0f + 18.0f * powf(iwc_ic * 1000.0f, 0.25f)));
        const float tau_i = (iwc_ic * dz) * fmaxf(0.002f, -0.0003f + 2.52f / re_um) * 1000.0f;
        const float ssa_i = (band == 0) ? 0.9995f : ((band == 1) ? 0.992f : 0.940f);
        const float g_i = fminf(0.88f, fmaxf(0.75f, 0.77f + 0.0005f * re_um));
        tau_cld += tau_i;
        sca_cld += tau_i * ssa_i;
        g_sca_cld += tau_i * ssa_i * g_i;
    }

    const float s_thin = 0.025f + 0.975f * expf(-0.75f * (1.0f + 0.375f * 1.375f));
    const float s_thick = 2.0f - s_thin;
    const float sc_od[2] = {s_thin, s_thick};
    for (int r = 0; r < 2; ++r) {
        const float sc = sc_od[r];
        sw_two_stream_solve(
            tau_clr + tau_cld * sc,
            sca_clr + sca_cld * sc,
            g_sca_clr + g_sca_cld * sc,
            mu0,
            r_diff[r + 1], t_diff[r + 1], r_dir[r + 1], t_dir_diff[r + 1], t_dir_dir[r + 1]
        );
    }
}

__device__ inline float cy46_cdnc_m3(float p_pa, int32_t k, float lsm_v = 1.0f) {
    // Gleeson et al. (2024) HARMONIE-AROME Cy46 Sec. 2.5.1 linear profile:
    // retain continental k=0 CDNC (~250 cm^-3) over land; preserve Spoor B 0.70x (~175 cm^-3) over sea.
    float n = 250.0e6f * fminf(1.2f, fmaxf(0.05f, p_pa / 100000.0f));
    if (k == 0 && lsm_v < 0.5f) n *= 0.70f;
    return n;
}

__device__ inline float nielsen_lw_kabs_si(int band, float re_um) {
    // Gleeson et al. (2024) Sec. 2.1 Eq. 2 & Table 1 (verified RRTM bands 1,11,12,13; 6,7; 8,9,10)
    // Converted from Fig. 4 absorptance units (m^2/g) to SI optical-depth units via / 1.66 * 1000
    const float r = fminf(30.0f, fmaxf(4.0f, re_um));
    const float r2 = r * r;
    const float r3 = r2 * r;
    float a, b, c, d, e, f, g;
    if (band == 0) {
        a = -2.405525e-2f; b = 9.130250e-4f; c = -1.828250e-5f; d = 1.461250e-7f;
        e =  1.104675f;    f = -2.114500f;   g =  1.437475f;
    } else if (band == 1) {
        a =  7.896000e-2f; b = -4.226500e-3f; c =  9.795000e-5f; d = -8.370500e-7f;
        e =  2.787000e-1f; f = -8.930000e-1f; g =  1.020100f;
    } else {
        a =  8.214000e-2f; b = -3.184000e-3f; c =  5.579667e-5f; d = -3.755000e-7f;
        e =  1.165667e-2f; f = -1.327667e-1f; g =  1.124767e-1f;
    }
    const float n_m2g = a + b * r + c * r2 + d * r3 + (e + (f + g / r) / r) / r;
    return fminf(200.0f, fmaxf(12.0f, (n_m2g / 1.66f) * 1000.0f));
}

__device__ inline void lw_two_stream_solve(
    float od_abs, float od_sca, float g_sca, float p_top, float p_bot,
    float& ref, float& trans, float& src_up, float& src_dn
) {
    const float od = od_abs + od_sca;
    const float ssa = (od > 1e-12f) ? fminf(0.99f, od_sca / od) : 0.0f;
    const float asym = (od_sca > 1e-12f) ? fminf(0.95f, g_sca / od_sca) : 0.0f;

    // Elsasser diffusivity D = 1.66 (ecrad/radiation_two_stream.F90)
    constexpr float D_LW = 1.66f;
    const float g1 = D_LW * (1.0f - 0.5f * ssa * (1.0f + asym));
    const float g2 = D_LW * 0.5f * ssa * (1.0f - asym);
    const float k_exp = sqrtf(fmaxf((g1 - g2) * (g1 + g2), 1e-12f));

    if (od > 1.0e-3f) {
        const float exp1 = expf(-fminf(50.0f, k_exp * od));
        const float exp2 = exp1 * exp1;
        const float rtf = 1.0f / fmaxf(k_exp + g1 + (k_exp - g1) * exp2, 1e-12f);
        ref = g2 * (1.0f - exp2) * rtf;
        trans = 2.0f * k_exp * exp1 * rtf;
        const float coeff = (p_bot - p_top) / fmaxf(od * (g1 + g2), 1e-12f);
        const float c_ut = coeff + p_top;
        const float c_ub = coeff + p_bot;
        const float c_dt = -coeff + p_top;
        const float c_db = -coeff + p_bot;
        src_up = fmaxf(0.0f, c_ut - ref * c_dt - trans * c_ub);
        src_dn = fmaxf(0.0f, c_db - ref * c_ub - trans * c_dt);
    } else {
        ref = g2 * od;
        trans = (1.0f - k_exp * od) / (1.0f + od * (g1 - k_exp));
        trans = fminf(1.0f - ref, fmaxf(0.0f, trans));
        const float s_iso = fmaxf(0.0f, 1.0f - ref - trans) * 0.5f * (p_top + p_bot);
        src_up = s_iso;
        src_dn = s_iso;
    }
}

__device__ inline void lw_layer_region_optics(
    int band, float p_pa, float t_k, float t_bot, float t_top, float dz, float rho,
    float qv, float qc_rad, float qr, float qi_rad, float qs, float cf,
    float n_drop_m3, float co2_ppm, int use_cy46_lw,
    float ref[3], float trans[3], float src_up[3], float src_dn[3]
) {
    const float dp = rho * GRAVITY_F * dz;
    const float dm_air = dp / GRAVITY_F;
    const float dm_wv = fmaxf(0.0f, qv) * dm_air;
    const float p_scale = powf(fminf(fmaxf(p_pa / P0_PA_F, 1e-4f), 1.2f), 0.80f) * sqrtf(273.15f / fmaxf(t_k, 150.0f));
    const float dm_wv_p = dm_wv * p_scale;
    const float e_vap = fmaxf(0.0f, p_pa * qv / (EPS_MW_F + (1.0f - EPS_MW_F) * qv));

    float od_gas = 0.0f;
    if (band == 0) {
        od_gas = 0.42f * dm_wv_p + 0.015f * dm_wv * (e_vap / 1000.0f + 0.25f);
    } else if (band == 1) {
        od_gas = 0.00085f * (co2_ppm / 425.0f) * dm_air * powf(fmaxf(p_pa / P0_PA_F, 1e-4f), 0.70f)
               + 0.035f * dm_wv_p;
    } else {
        od_gas = 0.0065f * dm_wv * (e_vap / 1000.0f + 0.25f)
               + 0.000015f * (co2_ppm / 425.0f) * dm_air * p_scale;
    }

    const float p_top = lw_band_planck_flux(band, t_top);
    const float p_bot = lw_band_planck_flux(band, t_bot);
    const float reg_frac[3] = {1.0f - cf, 0.5f * cf, 0.5f * cf};

    float su0, sd0;
    lw_two_stream_solve(od_gas, 0.0f, 0.0f, p_top, p_bot, ref[0], trans[0], su0, sd0);
    src_up[0] = reg_frac[0] * su0;
    src_dn[0] = reg_frac[0] * sd0;

    if (cf <= 0.0f) {
        ref[1] = 0.0f; trans[1] = 1.0f; src_up[1] = 0.0f; src_dn[1] = 0.0f;
        ref[2] = 0.0f; trans[2] = 1.0f; src_up[2] = 0.0f; src_dn[2] = 0.0f;
        return;
    }

    const float inv_cf = 1.0f / fmaxf(cf, 0.02f);
    const float lwc_ic = rho * fmaxf(0.0f, qc_rad) * inv_cf;
    const float iwc_ic = rho * fmaxf(0.0f, qi_rad) * inv_cf;
    float oa_cld = (3.5f * rho * fmaxf(0.0f, qr) + 7.5f * rho * fmaxf(0.0f, qs)) * dz * inv_cf;
    float os_cld = 0.0f;
    float gs_cld = 0.0f;

    if (lwc_ic > 1e-8f) {
        const float lwp = lwc_ic * dz;
        const float re_um = fminf(40.0f, fmaxf(4.0f,
            1e6f * cbrtf(3.0f * lwc_ic / (4.0f * PI_CONST_F * 1000.0f * 0.8f * fmaxf(n_drop_m3, 2e7f))) * 1.07f));
        const float ssa_l = (band == 2) ? 0.30f : 0.18f;
        float od_abs_l, od_sca_l;
        if (use_cy46_lw != 0) {
            const float k_abs_si = nielsen_lw_kabs_si(band, re_um);
            od_abs_l = lwp * k_abs_si;
            od_sca_l = od_abs_l * (ssa_l / (1.0f - ssa_l));
        } else {
            const float od_l = lwp * (90.0f + 280.0f / re_um);
            od_abs_l = od_l * (1.0f - ssa_l);
            od_sca_l = od_l * ssa_l;
        }
        oa_cld += od_abs_l;
        os_cld += od_sca_l;
        gs_cld += od_sca_l * 0.72f;
    }
    if (iwc_ic > 1e-8f) {
        const float iwp = iwc_ic * dz;
        const float re_um = fminf(100.0f, fmaxf(12.0f, 28.0f + 18.0f * powf(iwc_ic * 1000.0f, 0.25f)));
        const float od_i = iwp * (10.0f + 1850.0f / re_um);
        const float ssa_i = 0.22f;
        oa_cld += od_i * (1.0f - ssa_i);
        os_cld += od_i * ssa_i;
        gs_cld += od_i * ssa_i * 0.76f;
    }

    const float s_thin = 0.025f + 0.975f * expf(-0.75f * (1.0f + 0.375f * 1.375f));
    const float s_thick = 2.0f - s_thin;
    const float sc_od[2] = {s_thin, s_thick};
    for (int r = 0; r < 2; ++r) {
        const float sc = sc_od[r];
        float sur, sdr;
        lw_two_stream_solve(
            od_gas + oa_cld * sc, os_cld * sc, gs_cld * sc, p_top, p_bot,
            ref[r + 1], trans[r + 1], sur, sdr
        );
        src_up[r + 1] = reg_frac[r + 1] * sur;
        src_dn[r + 1] = reg_frac[r + 1] * sdr;
    }
}

__global__ void nh_radiation_ecrad_kernel(
    NhGridConfig cfg,
    NhPhysicsConfig pcfg,
    DeviceStaticGrid g,
    const float* thp, const float* pip,
    const float* qv, const float* qc, const float* qr, const float* qi, const float* qs, const float* qg,
    const float* lat_deg, const float* lon_deg, const float* lsm,
    const float* albedo_base, const float* snow_swe, const float* lake_mask, const float* lake_hice,
    const float* t_skin,
    const float* sea_ice_frac, const float* sea_ice_tsfc, const float* sea_ice_albedo,
    float* rad_dth_dt, float* sw_down_out, float* lw_down_out,
    float* rad_a0, float* rad_a1, float* rad_a2,
    float* rad_b0, float* rad_b1, float* rad_b2
) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t j = blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= cfg.ny || i >= cfg.nx) return;

    const int32_t nz = cfg.nz;
    const size_t n2 = static_cast<size_t>(cfg.ny) * cfg.nx;
    const size_t col = static_cast<size_t>(j) * cfg.nx + i;
    const size_t str3 = n2;

    const float pi_sfc_f = powf(static_cast<float>(cfg.p_sfc_pa) / P0_PA_F, KAPPA_F);
    const float hs = g.hs_f[col];
    const float lat_v = lat_deg ? lat_deg[col] : 52.1f;
    const float lon_v = lon_deg ? lon_deg[col] : 5.18f;
    const float lsm_v = lsm ? lsm[col] : 1.0f;
    const float snow_v = snow_swe ? snow_swe[col] : 0.0f;
    const float lake_v = lake_mask ? lake_mask[col] : 0.0f;
    const float hice_v = lake_hice ? lake_hice[col] : 0.0f;
    const float sic_v = (lsm_v < 0.5f && lake_v < 0.5f && sea_ice_frac)
                      ? fminf(1.0f, fmaxf(0.0f, sea_ice_frac[col])) : 0.0f;
    const float alb0 = albedo_base ? albedo_base[col] : ((lsm_v >= 0.5f) ? 0.20f : 0.06f);
    const float n_drop = static_cast<float>((lsm_v >= 0.5f) ? pcfg.cloud_num_land : pcfg.cloud_num_sea);
    const float co2_ppm = static_cast<float>(pcfg.co2_ppm);
    const int use_cy46 = (pcfg.cy46_physics != 0) ? 1 : 0;
    const int enable_subgrid_rh = (pcfg.enable_microphysics != 0 && cfg.has_moist) ? 1 : 0;

    float alb_sfc = alb0;
    if (lsm_v >= 0.5f && snow_v > 0.0f) {
        const float sf = fminf(1.0f, snow_v / 15.0f);
        const float f_forest_rad = fminf(1.0f, fmaxf(0.0f, (0.185f - alb0) / 0.045f));
        const float alb_snow_rad = 0.72f * (1.0f - f_forest_rad) + 0.30f * f_forest_rad;
        alb_sfc = (1.0f - sf) * alb0 + sf * alb_snow_rad;
    } else if (lsm_v < 0.5f && lake_v >= 0.5f && hice_v > 1e-4f) {
        alb_sfc = 0.55f;
    } else if (sic_v > 1e-4f) {
        const float alb_i = sea_ice_albedo ? fminf(0.90f, fmaxf(0.15f, sea_ice_albedo[col])) : 0.64f;
        alb_sfc = (1.0f - sic_v) * alb0 + sic_v * alb_i;
    }
    float emis_sfc = (lsm_v >= 0.5f) ? ((snow_v > 1.0f) ? 0.985f : 0.96f) : 0.97f;
    const float t_sk = t_skin ? fminf(fmaxf(t_skin[col], 180.0f), 340.0f) : 285.0f;
    float t_rad_sk = t_sk;
    if (sic_v > 1e-4f) {
        emis_sfc = (1.0f - sic_v) * 0.97f + sic_v * 0.985f;
        const float t_ice = sea_ice_tsfc ? fminf(273.15f, fmaxf(180.0f, sea_ice_tsfc[col])) : 268.0f;
        const float t_o4 = t_sk * t_sk * t_sk * t_sk;
        const float t_i4 = t_ice * t_ice * t_ice * t_ice;
        t_rad_sk = powf((1.0f - sic_v) * t_o4 + sic_v * t_i4, 0.25f);
    }

    for (int32_t k = 0; k < nz; ++k) {
        rad_dth_dt[static_cast<size_t>(k) * str3 + col] = 0.0f;
    }

    // Astronomical geometry (Spencer 1971)
    const float gamma = 2.0f * PI_CONST_F * static_cast<float>(pcfg.julian_day - 1.0) / 365.0f;
    const float decl = 0.006918f - 0.399912f * cosf(gamma) + 0.070257f * sinf(gamma)
                     - 0.006758f * cosf(2.0f * gamma) + 0.000907f * sinf(2.0f * gamma)
                     - 0.002697f * cosf(3.0f * gamma) + 0.001480f * sinf(3.0f * gamma);
    const float eqt = 0.000075f + 0.001868f * cosf(gamma) - 0.032077f * sinf(gamma)
                    - 0.014615f * cosf(2.0f * gamma) - 0.040849f * sinf(2.0f * gamma);
    const float rad_mid_s = (pcfg.rad_interval_s > 0.0) ? (0.5f * static_cast<float>(pcfg.rad_interval_s)) : 0.0f;
    const float hr_ang = ((static_cast<float>(pcfg.utc_seconds) + rad_mid_s) / 86400.0f - 0.5f) * 2.0f * PI_CONST_F
                       + lon_v * (PI_CONST_F / 180.0f) + eqt;
    const float lat_r = lat_v * (PI_CONST_F / 180.0f);
    const float mu0 = sinf(lat_r) * sinf(decl) + cosf(lat_r) * cosf(decl) * cosf(hr_ang);
    const float s0_toa = 1361.0f * (1.000110f + 0.034221f * cosf(gamma) + 0.001280f * sinf(gamma)
                                  + 0.000719f * cosf(2.0f * gamma) + 0.000077f * sinf(2.0f * gamma));

    // -----------------------------------------------------------------------
    // 1. Shortwave 3-Band Tripleclouds Adding Method
    // -----------------------------------------------------------------------
    float sw_dn_sfc = 0.0f;
    if (mu0 > 0.01f) {
        const float sw_frac[3] = {0.46f, 0.37f, 0.17f};
        for (int b = 0; b < 3; ++b) {
            const float s0_b = s0_toa * sw_frac[b];
            rad_a0[col] = alb_sfc;
            rad_a1[col] = alb_sfc;
            rad_a2[col] = alb_sfc;
            rad_b0[col] = alb_sfc * mu0;
            rad_b1[col] = alb_sfc * mu0;
            rad_b2[col] = alb_sfc * mu0;

            float z_c, dz_c, thb_c, pib_c, th_c, pi_c, t_c, p_c, rho_c;
            eval_cell_thermo(cfg, g, 0, col, hs, pi_sfc_f, thp, pip, qv, qc, qr, qi, qs, qg,
                             z_c, dz_c, thb_c, pib_c, th_c, pi_c, t_c, p_c, rho_c);
            float qv_c, qc_c, qr_c, qi_c, qs_c, cf_c, qc_rc, qi_rc;
            eval_radiation_moist(cfg, col, qv, qc, qr, qi, qs, qv_c, qc_c, qr_c, qi_c, qs_c);
            eval_layer_cloud_subgrid(p_c, t_c, fmaxf(0.0f, z_c - hs), dz_c, rho_c, qv_c, qc_c, qi_c, qs_c, enable_subgrid_rh, lsm_v,
                                     cf_c, qc_rc, qi_rc);

            for (int32_t k = 0; k < nz; ++k) {
                const size_t idx_bot = static_cast<size_t>(k) * str3 + col;
                const size_t idx_top = static_cast<size_t>(k + 1) * str3 + col;

                float r_d[3], t_d[3], r_dir[3], t_dd[3], t_dir[3];
                sw_layer_region_optics(
                    b, p_c, t_c, fmaxf(0.0f, z_c - hs), dz_c, rho_c, lsm_v,
                    qv_c, qc_rc, qr_c, qi_rc, qs_c, cf_c,
                    use_cy46 ? cy46_cdnc_m3(p_c, k, lsm_v) : n_drop, co2_ppm, mu0,
                    r_d, t_d, r_dir, t_dd, t_dir
                );

                float a_bel[3] = {0.0f, 0.0f, 0.0f};
                float ad_bel[3] = {0.0f, 0.0f, 0.0f};
                const float a_in[3] = {rad_a0[idx_bot], rad_a1[idx_bot], rad_a2[idx_bot]};
                const float ad_in[3] = {rad_b0[idx_bot], rad_b1[idx_bot], rad_b2[idx_bot]};
                const int nr = (cf_c > 0.0f) ? 3 : 1;
                for (int r = 0; r < nr; ++r) {
                    const float inv = 1.0f / fmaxf(1.0f - a_in[r] * r_d[r], 1e-7f);
                    a_bel[r] = r_d[r] + t_d[r] * t_d[r] * a_in[r] * inv;
                    ad_bel[r] = r_dir[r] + (t_dir[r] * ad_in[r] + t_dd[r] * a_in[r]) * t_d[r] * inv;
                }

                // Prepare next layer k+1 (or outer space clear sky when k+1 == nz)
                float z_n = z_c, dz_n = dz_c, thbn = thb_c, pibn = pib_c, thn = th_c, pin = pi_c, t_n = t_c, pn = p_c, rhon = rho_c;
                float qv_n = 0.0f, qc_n = 0.0f, qr_n = 0.0f, qi_n = 0.0f, qs_n = 0.0f, cf_n = 0.0f, qc_rn = 0.0f, qi_rn = 0.0f;
                if (k + 1 < nz) {
                    eval_cell_thermo(cfg, g, k + 1, col, hs, pi_sfc_f, thp, pip, qv, qc, qr, qi, qs, qg,
                                     z_n, dz_n, thbn, pibn, thn, pin, t_n, pn, rhon);
                    eval_radiation_moist(cfg, idx_top, qv, qc, qr, qi, qs, qv_n, qc_n, qr_n, qi_n, qs_n);
                    eval_layer_cloud_subgrid(pn, t_n, fmaxf(0.0f, z_n - hs), dz_n, rhon, qv_n, qc_n, qi_n, qs_n, enable_subgrid_rh, lsm_v,
                                             cf_n, qc_rn, qi_rn);
                }

                if (cf_c <= 0.0f && cf_n <= 0.0f) {
                    rad_a0[idx_top] = a_bel[0]; rad_a1[idx_top] = 0.0f; rad_a2[idx_top] = 0.0f;
                    rad_b0[idx_top] = ad_bel[0]; rad_b1[idx_top] = 0.0f; rad_b2[idx_top] = 0.0f;
                } else {
                    const float f_lo[3] = {1.0f - cf_c, 0.5f * cf_c, 0.5f * cf_c};
                    const float f_up[3] = {1.0f - cf_n, 0.5f * cf_n, 0.5f * cf_n};
                    const float alpha = (k + 1 < nz) ? expf(-fmaxf(10.0f, z_n - z_c) / 2000.0f) : 1.0f;
                    float u_mat[3][3], v_mat[3][3];
                    calc_tripleclouds_overlap_uv(f_up, f_lo, alpha, alpha * alpha, u_mat, v_mat);
                    (void)u_mat;
                    float a_top[3] = {0.0f, 0.0f, 0.0f};
                    float ad_top[3] = {0.0f, 0.0f, 0.0f};
                    for (int r = 0; r < 3; ++r) {
                        for (int r2 = 0; r2 < 3; ++r2) {
                            a_top[r] += v_mat[r2][r] * a_bel[r2];
                            ad_top[r] += v_mat[r2][r] * ad_bel[r2];
                        }
                    }
                    rad_a0[idx_top] = a_top[0]; rad_a1[idx_top] = a_top[1]; rad_a2[idx_top] = a_top[2];
                    rad_b0[idx_top] = ad_top[0]; rad_b1[idx_top] = ad_top[1]; rad_b2[idx_top] = ad_top[2];
                }

                if (k + 1 < nz) {
                    z_c = z_n; dz_c = dz_n; thb_c = thbn; pib_c = pibn;
                    th_c = thn; pi_c = pin; t_c = t_n; p_c = pn; rho_c = rhon;
                    qv_c = qv_n; qc_c = qc_n; qr_c = qr_n; qi_c = qi_n; qs_c = qs_n;
                    cf_c = cf_n; qc_rc = qc_rn; qi_rc = qi_rn;
                }
            }

            // Pass 2 downward: z_c..cf_c still hold top layer k = nz-1
            float f_dn[3] = {0.0f, 0.0f, 0.0f};
            float f_dir[3] = {s0_b * (1.0f - cf_c), s0_b * 0.5f * cf_c, s0_b * 0.5f * cf_c};
            float f_net_above = s0_b * (mu0 - rad_b0[static_cast<size_t>(nz) * str3 + col]);

            for (int32_t k = nz - 1; k >= 0; --k) {
                const size_t idx_bot = static_cast<size_t>(k) * str3 + col;
                float r_d[3], t_d[3], r_dir[3], t_dd[3], t_dir[3];
                sw_layer_region_optics(
                    b, p_c, t_c, fmaxf(0.0f, z_c - hs), dz_c, rho_c, lsm_v,
                    qv_c, qc_rc, qr_c, qi_rc, qs_c, cf_c,
                    use_cy46 ? cy46_cdnc_m3(p_c, k, lsm_v) : n_drop, co2_ppm, mu0,
                    r_d, t_d, r_dir, t_dd, t_dir
                );

                const float a_bot[3] = {rad_a0[idx_bot], rad_a1[idx_bot], rad_a2[idx_bot]};
                const float ad_bot[3] = {rad_b0[idx_bot], rad_b1[idx_bot], rad_b2[idx_bot]};
                const int nr = (cf_c > 0.0f) ? 3 : 1;
                float f_net_below = 0.0f;
                for (int r = 0; r < nr; ++r) {
                    const float inv = 1.0f / fmaxf(1.0f - r_d[r] * a_bot[r], 1e-7f);
                    f_dn[r] = (t_d[r] * f_dn[r] + f_dir[r] * (t_dir[r] * ad_bot[r] * r_d[r] + t_dd[r])) * inv;
                    f_dir[r] = t_dir[r] * f_dir[r];
                    const float f_up_r = f_dir[r] * ad_bot[r] + f_dn[r] * a_bot[r];
                    f_net_below += (f_dn[r] + f_dir[r] * mu0 - f_up_r);
                }
                if (nr == 1) {
                    f_dn[1] = 0.0f; f_dn[2] = 0.0f;
                    f_dir[1] = 0.0f; f_dir[2] = 0.0f;
                }

                rad_dth_dt[idx_bot] += (f_net_above - f_net_below) / (rho_c * CP_D_F * dz_c * pi_c);
                f_net_above = f_net_below;

                if (k > 0) {
                    const size_t idx_below = static_cast<size_t>(k - 1) * str3 + col;
                    float z_p, dz_p, thbp, pibp, thp_v, pip_v, t_p, pp, rhop;
                    float qv_p, qc_p, qr_p, qi_p, qs_p, cf_p, qc_rp, qi_rp;
                    eval_cell_thermo(cfg, g, k - 1, col, hs, pi_sfc_f, thp, pip, qv, qc, qr, qi, qs, qg,
                                     z_p, dz_p, thbp, pibp, thp_v, pip_v, t_p, pp, rhop);
                    eval_radiation_moist(cfg, idx_below, qv, qc, qr, qi, qs, qv_p, qc_p, qr_p, qi_p, qs_p);
                    eval_layer_cloud_subgrid(pp, t_p, fmaxf(0.0f, z_p - hs), dz_p, rhop, qv_p, qc_p, qi_p, qs_p, enable_subgrid_rh, lsm_v,
                                             cf_p, qc_rp, qi_rp);

                    if (cf_c > 0.0f || cf_p > 0.0f) {
                        const float f_up[3] = {1.0f - cf_c, 0.5f * cf_c, 0.5f * cf_c};
                        const float f_lo[3] = {1.0f - cf_p, 0.5f * cf_p, 0.5f * cf_p};
                        const float alpha = expf(-fmaxf(10.0f, z_c - z_p) / 2000.0f);
                        float u_mat[3][3], v_mat[3][3];
                        calc_tripleclouds_overlap_uv(f_up, f_lo, alpha, alpha * alpha, u_mat, v_mat);
                        (void)u_mat;
                        float fn_n[3] = {0.0f, 0.0f, 0.0f};
                        float fr_n[3] = {0.0f, 0.0f, 0.0f};
                        for (int r = 0; r < 3; ++r) {
                            for (int r2 = 0; r2 < 3; ++r2) {
                                fn_n[r] += v_mat[r][r2] * f_dn[r2];
                                fr_n[r] += v_mat[r][r2] * f_dir[r2];
                            }
                        }
                        for (int r = 0; r < 3; ++r) { f_dn[r] = fn_n[r]; f_dir[r] = fr_n[r]; }
                    }
                    z_c = z_p; dz_c = dz_p; thb_c = thbp; pib_c = pibp;
                    th_c = thp_v; pi_c = pip_v; t_c = t_p; p_c = pp; rho_c = rhop;
                    qv_c = qv_p; qc_c = qc_p; qr_c = qr_p; qi_c = qi_p; qs_c = qs_p;
                    cf_c = cf_p; qc_rc = qc_rp; qi_rc = qi_rp;
                }
            }
            sw_dn_sfc += (f_dn[0] + f_dn[1] + f_dn[2]) + (f_dir[0] + f_dir[1] + f_dir[2]) * mu0;
        }
    }

    // -----------------------------------------------------------------------
    // 2. Longwave 3-Band Linear-Planck Tripleclouds Adding Method
    // -----------------------------------------------------------------------
    float lw_dn_sfc = 0.0f;
    for (int b = 0; b < 3; ++b) {
        const float emis_flux_b = emis_sfc * lw_band_planck_flux(b, t_rad_sk);

        float z_c, dz_c, thb_c, pib_c, th_c, pi_c, t_c, p_c, rho_c;
        eval_cell_thermo(cfg, g, 0, col, hs, pi_sfc_f, thp, pip, qv, qc, qr, qi, qs, qg,
                         z_c, dz_c, thb_c, pib_c, th_c, pi_c, t_c, p_c, rho_c);
        float qv_c, qc_c, qr_c, qi_c, qs_c, cf_c, qc_rc, qi_rc;
        eval_radiation_moist(cfg, col, qv, qc, qr, qi, qs, qv_c, qc_c, qr_c, qi_c, qs_c);
        eval_layer_cloud_subgrid(p_c, t_c, fmaxf(0.0f, z_c - hs), dz_c, rho_c, qv_c, qc_c, qi_c, qs_c, enable_subgrid_rh, lsm_v,
                                 cf_c, qc_rc, qi_rc);

        rad_a0[col] = 1.0f - emis_sfc;
        rad_a1[col] = 1.0f - emis_sfc;
        rad_a2[col] = 1.0f - emis_sfc;
        rad_b0[col] = (1.0f - cf_c) * emis_flux_b;
        rad_b1[col] = (0.5f * cf_c) * emis_flux_b;
        rad_b2[col] = (0.5f * cf_c) * emis_flux_b;

        float t_prev = t_rad_sk;
        for (int32_t k = 0; k < nz; ++k) {
            const size_t idx_bot = static_cast<size_t>(k) * str3 + col;
            const size_t idx_top = static_cast<size_t>(k + 1) * str3 + col;

            float z_n = z_c, dz_n = dz_c, thbn = thb_c, pibn = pib_c, thn = th_c, pin = pi_c, t_n = t_c, pn = p_c, rhon = rho_c;
            float qv_n = 0.0f, qc_n = 0.0f, qr_n = 0.0f, qi_n = 0.0f, qs_n = 0.0f, cf_n = 0.0f, qc_rn = 0.0f, qi_rn = 0.0f;
            if (k + 1 < nz) {
                eval_cell_thermo(cfg, g, k + 1, col, hs, pi_sfc_f, thp, pip, qv, qc, qr, qi, qs, qg,
                                 z_n, dz_n, thbn, pibn, thn, pin, t_n, pn, rhon);
                eval_radiation_moist(cfg, idx_top, qv, qc, qr, qi, qs, qv_n, qc_n, qr_n, qi_n, qs_n);
                eval_layer_cloud_subgrid(pn, t_n, fmaxf(0.0f, z_n - hs), dz_n, rhon, qv_n, qc_n, qi_n, qs_n, enable_subgrid_rh, lsm_v,
                                         cf_n, qc_rn, qi_rn);
            }
            const float t_bot_if = (k == 0) ? t_c : 0.5f * (t_prev + t_c);
            const float t_top_if = (k + 1 == nz) ? t_c : 0.5f * (t_c + t_n);
            t_prev = t_c;

            float r_d[3], t_d[3], su_d[3], sd_d[3];
            lw_layer_region_optics(
                b, p_c, t_c, t_bot_if, t_top_if, dz_c, rho_c,
                qv_c, qc_rc, qr_c, qi_rc, qs_c, cf_c,
                use_cy46 ? cy46_cdnc_m3(p_c, k, lsm_v) : n_drop, co2_ppm, use_cy46,
                r_d, t_d, su_d, sd_d
            );

            float a_bel[3] = {0.0f, 0.0f, 0.0f};
            float s_bel[3] = {0.0f, 0.0f, 0.0f};
            const float a_in[3] = {rad_a0[idx_bot], rad_a1[idx_bot], rad_a2[idx_bot]};
            const float s_in[3] = {rad_b0[idx_bot], rad_b1[idx_bot], rad_b2[idx_bot]};
            const int nr = (cf_c > 0.0f) ? 3 : 1;
            for (int r = 0; r < nr; ++r) {
                const float inv = 1.0f / fmaxf(1.0f - a_in[r] * r_d[r], 1e-7f);
                a_bel[r] = r_d[r] + t_d[r] * t_d[r] * a_in[r] * inv;
                s_bel[r] = su_d[r] + t_d[r] * (s_in[r] + a_in[r] * sd_d[r]) * inv;
            }

            if (cf_c <= 0.0f && cf_n <= 0.0f) {
                rad_a0[idx_top] = a_bel[0]; rad_a1[idx_top] = 0.0f; rad_a2[idx_top] = 0.0f;
                rad_b0[idx_top] = s_bel[0]; rad_b1[idx_top] = 0.0f; rad_b2[idx_top] = 0.0f;
            } else {
                const float f_lo[3] = {1.0f - cf_c, 0.5f * cf_c, 0.5f * cf_c};
                const float f_up[3] = {1.0f - cf_n, 0.5f * cf_n, 0.5f * cf_n};
                const float alpha = (k + 1 < nz) ? expf(-fmaxf(10.0f, z_n - z_c) / 2000.0f) : 1.0f;
                float u_mat[3][3], v_mat[3][3];
                calc_tripleclouds_overlap_uv(f_up, f_lo, alpha, alpha * alpha, u_mat, v_mat);
                float a_top[3] = {0.0f, 0.0f, 0.0f};
                float s_top[3] = {0.0f, 0.0f, 0.0f};
                for (int r = 0; r < 3; ++r) {
                    for (int r2 = 0; r2 < 3; ++r2) {
                        a_top[r] += v_mat[r2][r] * a_bel[r2];
                        s_top[r] += u_mat[r][r2] * s_bel[r2];
                    }
                }
                rad_a0[idx_top] = a_top[0]; rad_a1[idx_top] = a_top[1]; rad_a2[idx_top] = a_top[2];
                rad_b0[idx_top] = s_top[0]; rad_b1[idx_top] = s_top[1]; rad_b2[idx_top] = s_top[2];
            }

            if (k + 1 < nz) {
                z_c = z_n; dz_c = dz_n; thb_c = thbn; pib_c = pibn;
                th_c = thn; pi_c = pin; t_c = t_n; p_c = pn; rho_c = rhon;
                qv_c = qv_n; qc_c = qc_n; qr_c = qr_n; qi_c = qi_n; qs_c = qs_n;
                cf_c = cf_n; qc_rc = qc_rn; qi_rc = qi_rn;
            }
        }

        // Pass 2 downward: t_c..cf_c still hold top layer k = nz-1
        float f_dn[3] = {0.0f, 0.0f, 0.0f};
        float f_net_above = -rad_b0[static_cast<size_t>(nz) * str3 + col];
        float t_above = t_c;

        for (int32_t k = nz - 1; k >= 0; --k) {
            const size_t idx_bot = static_cast<size_t>(k) * str3 + col;
            float z_p = z_c, dz_p = dz_c, thbp = thb_c, pibp = pib_c, thp_v = th_c, pip_v = pi_c, t_p = t_c, pp = p_c, rhop = rho_c;
            float qv_p = 0.0f, qc_p = 0.0f, qr_p = 0.0f, qi_p = 0.0f, qs_p = 0.0f, cf_p = 0.0f, qc_rp = 0.0f, qi_rp = 0.0f;
            if (k > 0) {
                const size_t idx_below = static_cast<size_t>(k - 1) * str3 + col;
                eval_cell_thermo(cfg, g, k - 1, col, hs, pi_sfc_f, thp, pip, qv, qc, qr, qi, qs, qg,
                                 z_p, dz_p, thbp, pibp, thp_v, pip_v, t_p, pp, rhop);
                eval_radiation_moist(cfg, idx_below, qv, qc, qr, qi, qs, qv_p, qc_p, qr_p, qi_p, qs_p);
                eval_layer_cloud_subgrid(pp, t_p, fmaxf(0.0f, z_p - hs), dz_p, rhop, qv_p, qc_p, qi_p, qs_p, enable_subgrid_rh, lsm_v,
                                         cf_p, qc_rp, qi_rp);
            }
            const float t_bot_if = (k > 0) ? 0.5f * (t_p + t_c) : t_c;
            const float t_top_if = (k + 1 < nz) ? 0.5f * (t_c + t_above) : t_c;

            float r_d[3], t_d[3], su_d[3], sd_d[3];
            lw_layer_region_optics(
                b, p_c, t_c, t_bot_if, t_top_if, dz_c, rho_c,
                qv_c, qc_rc, qr_c, qi_rc, qs_c, cf_c,
                use_cy46 ? cy46_cdnc_m3(p_c, k, lsm_v) : n_drop, co2_ppm, use_cy46,
                r_d, t_d, su_d, sd_d
            );

            const float a_bot[3] = {rad_a0[idx_bot], rad_a1[idx_bot], rad_a2[idx_bot]};
            const float s_bot[3] = {rad_b0[idx_bot], rad_b1[idx_bot], rad_b2[idx_bot]};
            const int nr = (cf_c > 0.0f) ? 3 : 1;
            float f_net_below = 0.0f;
            for (int r = 0; r < nr; ++r) {
                const float inv = 1.0f / fmaxf(1.0f - r_d[r] * a_bot[r], 1e-7f);
                f_dn[r] = (t_d[r] * f_dn[r] + r_d[r] * s_bot[r] + sd_d[r]) * inv;
                const float f_up_r = s_bot[r] + f_dn[r] * a_bot[r];
                f_net_below += (f_dn[r] - f_up_r);
            }
            if (nr == 1) {
                f_dn[1] = 0.0f; f_dn[2] = 0.0f;
            }

            rad_dth_dt[idx_bot] += (f_net_above - f_net_below) / (rho_c * CP_D_F * dz_c * pi_c);
            f_net_above = f_net_below;

            t_above = t_c;
            if (k > 0) {
                if (cf_c > 0.0f || cf_p > 0.0f) {
                    const float f_up[3] = {1.0f - cf_c, 0.5f * cf_c, 0.5f * cf_c};
                    const float f_lo[3] = {1.0f - cf_p, 0.5f * cf_p, 0.5f * cf_p};
                    const float alpha = expf(-fmaxf(10.0f, z_c - z_p) / 2000.0f);
                    float u_mat[3][3], v_mat[3][3];
                    calc_tripleclouds_overlap_uv(f_up, f_lo, alpha, alpha * alpha, u_mat, v_mat);
                    (void)u_mat;
                    float fn_n[3] = {0.0f, 0.0f, 0.0f};
                    for (int r = 0; r < 3; ++r) {
                        for (int r2 = 0; r2 < 3; ++r2) {
                            fn_n[r] += v_mat[r][r2] * f_dn[r2];
                        }
                    }
                    for (int r = 0; r < 3; ++r) f_dn[r] = fn_n[r];
                }
                z_c = z_p; dz_c = dz_p; thb_c = thbp; pib_c = pibp;
                th_c = thp_v; pi_c = pip_v; t_c = t_p; p_c = pp; rho_c = rhop;
                qv_c = qv_p; qc_c = qc_p; qr_c = qr_p; qi_c = qi_p; qs_c = qs_p;
                cf_c = cf_p; qc_rc = qc_rp; qi_rc = qi_rp;
            }
        }
        lw_dn_sfc += (f_dn[0] + f_dn[1] + f_dn[2]);
    }

    if (sw_down_out) sw_down_out[col] = sw_dn_sfc;
    if (lw_down_out) lw_down_out[col] = lw_dn_sfc;
}

__global__ void nh_apply_rad_kernel(
    NhGridConfig cfg, DeviceStaticGrid g, double dt_s, const float* rad_dth_dt, float* thp, float* pip
) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t j = blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= cfg.ny || i >= cfg.nx) return;
    const size_t str = static_cast<size_t>(cfg.ny) * cfg.nx;
    const size_t col = static_cast<size_t>(j) * cfg.nx + i;
    const float dt_f = static_cast<float>(dt_s);
    const float pi_sfc_f = powf(static_cast<float>(cfg.p_sfc_pa) / P0_PA_F, KAPPA_F);
    const float th0_f = static_cast<float>(cfg.theta_sfc_k);
    const float nref_f = static_cast<float>(cfg.n_ref_s);
    const float hs = g.hs_f[col];
    for (int32_t k = 0; k < cfg.nz; ++k) {
        const size_t idx = static_cast<size_t>(k) * str + col;
        const float z_k = g.zeta_s_f[k] + g.b_s_f[k] * hs;
        float thb = 0.0f, pib = 0.0f;
        eval_theta_pi_bar_f32(z_k, th0_f, pi_sfc_f, nref_f, thb, pib);
        const float th_old = fmaxf(50.0f, thb + thp[idx]);
        const float th_new = fmaxf(50.0f, th_old + dt_f * rad_dth_dt[idx]);
        thp[idx] = th_new - thb;
        update_pip_diabatic_const_rho(pib, th_old, th_new, pip ? &pip[idx] : nullptr);
    }
}

// ===========================================================================
// PILLAR 4 (Surface Layer, Land LSM, Ocean COARE 3.6 + VOSKIN, FLake)
// ===========================================================================

__device__ inline float psim_jimenez(float zol) {
    // Jimenez et al. (2012) unstable + Beljaars & Holtslag (1991) ECMWF IFS stable profile
    if (zol <= 0.0f) {
        const float z = fmaxf(zol, -15.0f);
        const float x = powf(1.0f - 16.0f * z, 0.25f);
        const float psim_k = 2.0f * logf(0.5f * (1.0f + x)) + logf(0.5f * (1.0f + x * x))
                           - 2.0f * atanf(x) + 0.5f * PI_CONST_F;
        const float y = cbrtf(1.0f - 10.15f * z);
        const float s3 = 1.7320508f;
        const float psim_c = 1.5f * logf((y * y + y + 1.0f) / 3.0f)
                           - s3 * atanf((2.0f * y + 1.0f) / s3) + PI_CONST_F / s3;
        const float f = (z * z) / (1.0f + z * z);
        return (1.0f - f) * psim_k + f * psim_c;
    } else {
        const float z = fminf(zol, 10.0f);
        constexpr float A = 1.0f, B = 2.0f / 3.0f, C = 5.0f, D = 0.35f;
        return -A * z - B * (z - C / D) * expf(-D * z) - (B * C) / D;
    }
}

__device__ inline float psih_jimenez(float zol) {
    if (zol <= 0.0f) {
        const float z = fmaxf(zol, -15.0f);
        const float x = powf(1.0f - 16.0f * z, 0.25f);
        const float psih_k = 2.0f * logf(0.5f * (1.0f + x * x));
        const float y = cbrtf(1.0f - 34.15f * z);
        const float s3 = 1.7320508f;
        const float psih_c = 1.5f * logf((y * y + y + 1.0f) / 3.0f)
                           - s3 * atanf((2.0f * y + 1.0f) / s3) + PI_CONST_F / s3;
        const float f = (z * z) / (1.0f + z * z);
        return (1.0f - f) * psih_k + f * psih_c;
    } else {
        const float z = fminf(zol, 10.0f);
        constexpr float A = 1.0f, B = 2.0f / 3.0f, C = 5.0f, D = 0.35f;
        return -powf(1.0f + (2.0f / 3.0f) * A * z, 1.5f) - B * (z - C / D) * expf(-D * z) - (B * C) / D + 1.0f;
    }
}

__device__ inline float psim_coare36(float zol) {
    // COARE 3.6 stable momentum profile (psiu_26; Beljaars & Holtslag / Grachev SHEBA transition)
    if (zol <= 0.0f) return psim_jimenez(zol);
    const float z = fminf(zol, 50.0f);
    constexpr float A = 0.7f, B = 0.75f, C = 5.0f, D = 0.35f;
    return -(A * z + B * (z - C / D) * expf(-fminf(50.0f, D * z)) + (B * C) / D);
}

__device__ inline float psih_coare36(float zol) {
    // COARE 3.6 stable scalar profile (psit_26; Grachev et al. 2007 SHEBA)
    if (zol <= 0.0f) return psih_jimenez(zol);
    const float z = fminf(zol, 50.0f);
    return -(powf(1.0f + (2.0f / 3.0f) * z, 1.5f) + (2.0f / 3.0f) * (z - 14.28f) * expf(-fminf(50.0f, 0.35f * z)) + 8.525f);
}

__device__ inline void solve_mo_sfclayrev(
    float za, float u_spd, float thv_a, float thv_s,
    float z0m, float z0h, float& ustar, float& zol_out, float& cm_out, float& ch_out,
    float ri_max = 1.0e6f, float zol_max = 8.0f, bool use_coare_sheba = false
) {
    const float dthv = thv_a - thv_s;
    const float wspd = fmaxf(u_spd, 0.3f);
    const float rib_raw = GRAVITY_F * dthv * za / (fmaxf(0.5f * (thv_a + thv_s), 150.0f) * wspd * wspd);
    const float rib = fminf(ri_max, rib_raw);
    const float ln_zm = logf(fmaxf(za / fmaxf(z0m, 1e-5f), 1.5f));
    const float ln_zh = logf(fmaxf(za / fmaxf(z0h, 1e-6f), 1.5f));

    float zol = fminf(fmaxf(rib * ln_zm, -10.0f), fminf(5.0f, zol_max));
    for (int it = 0; it < 10; ++it) {
        const float pm_z = use_coare_sheba ? psim_coare36(zol) : psim_jimenez(zol);
        const float pm_0 = use_coare_sheba ? psim_coare36(zol * z0m / za) : psim_jimenez(zol * z0m / za);
        const float ph_z = use_coare_sheba ? psih_coare36(zol) : psih_jimenez(zol);
        const float ph_0 = use_coare_sheba ? psih_coare36(zol * z0h / za) : psih_jimenez(zol * z0h / za);
        const float denom_m = fmaxf(ln_zm - pm_z + pm_0, 0.5f);
        const float denom_h = fmaxf(ln_zh - ph_z + ph_0, 0.5f);
        const float zol_new = rib * (denom_m * denom_m) / denom_h;
        zol = fminf(fmaxf(0.5f * zol + 0.5f * zol_new, -12.0f), zol_max);
    }
    const float pm_z = use_coare_sheba ? psim_coare36(zol) : psim_jimenez(zol);
    const float pm_0 = use_coare_sheba ? psim_coare36(zol * z0m / za) : psim_jimenez(zol * z0m / za);
    const float ph_z = use_coare_sheba ? psih_coare36(zol) : psih_jimenez(zol);
    const float ph_0 = use_coare_sheba ? psih_coare36(zol * z0h / za) : psih_jimenez(zol * z0h / za);
    const float denom_m = fmaxf(ln_zm - pm_z + pm_0, 0.5f);
    const float denom_h = fmaxf(ln_zh - ph_z + ph_0, 0.5f);
    ustar = fmaxf(0.015f, KARMAN_F * wspd / denom_m);
    cm_out = (KARMAN_F / denom_m) * (KARMAN_F / denom_m);
    ch_out = (KARMAN_F / denom_m) * (KARMAN_F / denom_h);
    zol_out = zol;
}

__device__ inline void solve_coare36(
    float za, float u_spd, float t_a, float th_a, float qv_a, float p_a,
    float t_s, float th_s, float p_s, float bathy_depth_m,
    float& ustar, float& z0m, float& z0h, float& zol_out, float& cm_out, float& ch_out,
    float& q_sea_sat, float& wspd_out,
    float ri_max = 1.0e6f, float zol_max = 8.0f, bool use_coare_sheba = false
) {
    // COARE 3.6 bulk algorithm (Fairall et al. 2003/2019; Edson et al. 2013; 0.98 sea-salt factor)
    q_sea_sat = 0.98f * qsat_water(t_s, p_s);
    const float thv_a = th_a * (1.0f + 0.608f * qv_a);
    const float thv_s = th_s * (1.0f + 0.608f * q_sea_sat);
    const float nu_a = 1.48e-5f; // air kinematic viscosity

    float ug = 0.25f;
    z0m = 1e-4f;
    z0h = 1e-4f;
    ustar = fmaxf(0.05f, 0.035f * fmaxf(u_spd, 0.5f));
    float zol = 0.0f, cm = 1e-3f, ch = 1e-3f;

    for (int it = 0; it < 8; ++it) {
        const float wspd = sqrtf(u_spd * u_spd + ug * ug);
        solve_mo_sfclayrev(za, wspd, thv_a, thv_s, z0m, z0h, ustar, zol, cm, ch, ri_max, zol_max, use_coare_sheba);
        const float ln_10 = logf(10.0f / fmaxf(z0m, 1e-6f));
        const float u10n = ustar / KARMAN_F * ln_10;
        const float charn = fminf(0.028f, fmaxf(0.0f, 0.0017f * u10n - 0.005f));
        float z0_wave = 0.0f;
        if (bathy_depth_m > 0.5f && bathy_depth_m < 100.0f) {
            const float ratio = powf(fmaxf(bathy_depth_m, 2.0f) / 30.0f, -0.8f);
            z0_wave = fminf(0.05f, 0.0008f * ratio * (u10n / 15.0f) * (u10n / 15.0f));
        }
        z0m = fminf(0.10f, fmaxf(1e-5f, charn * ustar * ustar / GRAVITY_F + 0.11f * nu_a / ustar + z0_wave));
        const float re_r = fmaxf(0.1f, ustar * z0m / nu_a);
        z0h = fminf(1.6e-4f, fmaxf(1e-6f, 5.8e-5f * powf(re_r, -0.72f)));

        const float inv_scm = 1.0f / sqrtf(fmaxf(cm, 1e-6f));
        const float qstar_est = (ch * inv_scm) * (qv_a - q_sea_sat);
        const float tstar_est = (ch * inv_scm) * (th_a - th_s);
        const float bf = -(GRAVITY_F / fmaxf(thv_a, 150.0f)) * ustar * (tstar_est + 0.608f * th_a * qstar_est);
        ug = (bf > 0.0f) ? fmaxf(0.25f, 1.2f * cbrtf(bf * 600.0f)) : 0.20f;
    }
    const float wspd = sqrtf(u_spd * u_spd + ug * ug);
    solve_mo_sfclayrev(za, wspd, thv_a, thv_s, z0m, z0h, ustar, zol, cm, ch, ri_max, zol_max, use_coare_sheba);
    zol_out = zol; cm_out = cm; ch_out = ch; wspd_out = wspd;
    (void)t_a; (void)p_a;
}

__device__ inline void solve_tridiag_4(
    const double a[4], const double b[4], const double c[4], const double d[4], double x[4]
) {
    double cp[4], dp[4];
    const double b0 = fmax(b[0], 1e-30);
    cp[0] = c[0] / b0;
    dp[0] = d[0] / b0;
    for (int m = 1; m < 4; ++m) {
        const double denom = fmax(b[m] - a[m] * cp[m - 1], 1e-30);
        cp[m] = (m < 3) ? (c[m] / denom) : 0.0;
        dp[m] = (d[m] - a[m] * dp[m - 1]) / denom;
    }
    x[3] = dp[3];
    for (int m = 2; m >= 0; --m) {
        x[m] = dp[m] - cp[m] * x[m + 1];
    }
}

__global__ void nh_surface_and_lsm_kernel(
    NhGridConfig cfg,
    NhPhysicsConfig pcfg,
    DeviceStaticGrid g,
    double dt_s,
    const float* u, const float* v, const float* thp, const float* pip,
    const float* qv, const float* qc, const float* qr, const float* qi, const float* qs, const float* qg,
    const float* lsm, const float* lake_mask, const float* soil_type, const float* bathy_depth_m,
    const float* z0m_base, const float* albedo_base, const float* veg_frac,
    const float* sw_down, const float* lw_down,
    const float* precip_liq_rate, const float* precip_ice_rate,
    float* t_skin, double* soil_t, double* soil_m, float* snow_swe, float* canopy_water,
    float* sst_bulk, float* dt_cool, float* dt_warm,
    float* lake_tbot, float* lake_hmld, float* lake_ctheta, float* lake_hice,
    const float* sea_ice_frac, const float* sea_ice_thick, const float* sea_ice_tsfc,
    float* shf, float* lhf, float* ustar, float* t2m, float* q2m, float* u10m, float* v10m,
    float* sfc_drag_coeff
) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t j = blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= cfg.ny || i >= cfg.nx) return;

    const size_t n2 = static_cast<size_t>(cfg.ny) * cfg.nx;
    const size_t col = static_cast<size_t>(j) * cfg.nx + i;
    const float dt_f = static_cast<float>(dt_s);
    const float pi_sfc_f = powf(static_cast<float>(cfg.p_sfc_pa) / P0_PA_F, KAPPA_F);
    const float hs = g.hs_f[col];

    float z_0, dz_0, thb0, pib0, th_a, pi_a, t_a, p_a, rho_a;
    eval_cell_thermo(cfg, g, 0, col, hs, pi_sfc_f, thp, pip, qv, qc, qr, qi, qs, qg,
                     z_0, dz_0, thb0, pib0, th_a, pi_a, t_a, p_a, rho_a);
    const float za = fmaxf(2.0f, z_0 - hs);
    const float qv_a = (cfg.has_moist && qv) ? fmaxf(1e-6f, qv[col]) : 1e-6f;
    const float tv_a = t_a * (1.0f + EPS_V_F * qv_a);
    const float p_s = p_a * expf(GRAVITY_F * za / (R_D_F * tv_a));
    const float pi_s = powf(p_s / P0_PA_F, KAPPA_F);
    const float t_a_at_sfc = th_a * pi_s;

    const float u_c = 0.5f * (read_u_f(u, 0, j, i, cfg.nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y)
                            + read_u_f(u, 0, j, i + 1, cfg.nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y));
    const float v_c = 0.5f * (read_v_f(v, 0, j, i, cfg.nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y)
                            + read_v_f(v, 0, j + 1, i, cfg.nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y));
    const float u_spd = sqrtf(u_c * u_c + v_c * v_c);
    const float wspd_eff = fmaxf(0.5f, u_spd);

    const float sw_in = sw_down ? fmaxf(0.0f, sw_down[col]) : 0.0f;
    const float lw_in = lw_down ? fmaxf(50.0f, lw_down[col]) : 300.0f;
    const float p_liq = precip_liq_rate ? fmaxf(0.0f, precip_liq_rate[col]) : 0.0f;
    const float p_ice = precip_ice_rate ? fmaxf(0.0f, precip_ice_rate[col]) : 0.0f;

    const float lsm_v = lsm ? lsm[col] : 1.0f;
    const float lake_v = lake_mask ? lake_mask[col] : 0.0f;
    const float z0_base_v = z0m_base ? fmaxf(1e-4f, z0m_base[col]) : ((lsm_v >= 0.5f) ? 0.05f : 1e-4f);
    const float alb_base_v = albedo_base ? fminf(0.85f, fmaxf(0.04f, albedo_base[col])) : ((lsm_v >= 0.5f) ? 0.20f : 0.06f);
    const float veg_v = veg_frac ? fminf(1.0f, fmaxf(0.0f, veg_frac[col])) : 0.60f;
    const float depth_v = bathy_depth_m ? fmaxf(1.0f, bathy_depth_m[col]) : ((lake_v >= 0.5f) ? 4.5f : 40.0f);

    float t_sk_new = t_a_at_sfc;
    float q_sk_eff = qv_a;
    float ustar_v = 0.15f, zol_v = 0.0f, cm_v = 1e-3f, ch_v = 1e-3f, z0m_v = z0_base_v, z0h_v = z0_base_v * 0.1f;
    float h_flux = 0.0f, le_flux = 0.0f, wspd_drag = wspd_eff;

    if (lsm_v >= 0.5f) {
        int stype = soil_type ? static_cast<int>(lroundf(soil_type[col])) : 9;
        if (stype < 1) stype = 9;
        if (stype > 14) stype = 14;

        const double th_sat_d  = c_soil_table[stype][0];
        const double th_fc_d   = c_soil_table[stype][1];
        const double b_hyd_d   = c_soil_table[stype][3];
        const double psi_sat_d = c_soil_table[stype][4];
        const double ksat_h_d  = c_soil_table[stype][5];
        const double k_dry_d   = c_soil_table[stype][6];
        const double k_sat_d   = c_soil_table[stype][7];

        const float th_fc   = static_cast<float>(th_fc_d);
        const float th_wilt = static_cast<float>(c_soil_table[stype][2]);

        double ts_soil[4], ms_soil[4];
        for (int m = 0; m < 4; ++m) {
            const size_t sidx = static_cast<size_t>(m) * n2 + col;
            ts_soil[m] = soil_t ? fmin(340.0, fmax(210.0, soil_t[sidx])) : 285.0;
            ms_soil[m] = soil_m ? fmin(th_sat_d, fmax(0.02, soil_m[sidx])) : th_fc_d;
        }
        const float ts0_f = static_cast<float>(ts_soil[0]);
        const float ms0_f = static_cast<float>(ms_soil[0]);
        float swe = snow_swe ? fmaxf(0.0f, snow_swe[col] + p_ice * dt_f) : 0.0f;
        const float snow_cov = fminf(1.0f, swe / 15.0f);
        const float f_high_veg = fminf(1.0f, fmaxf(0.0f, (z0_base_v - 0.15f) / 0.65f));
        const float d_snow_m = swe / 250.0f; // compacted mid-winter snow density rho_s = 250 kg/m^3
        const float alb_snow_eff = 0.72f * (1.0f - f_high_veg) + 0.30f * f_high_veg;
        const float alb = (1.0f - snow_cov) * alb_base_v + snow_cov * alb_snow_eff;
        const float emis = (1.0f - snow_cov) * 0.96f + snow_cov * 0.985f;
        const float f_tall_snow = fminf(1.0f, fmaxf(0.0f, (z0_base_v - 0.20f) / 0.35f));
        const float sn_depth_w = fminf(1.0f, d_snow_m / 0.25f);
        const float z0m_snow_open = (1.0f - sn_depth_w) * z0_base_v + sn_depth_w * 0.002f;
        const float z0m_snow = (1.0f - f_tall_snow) * z0m_snow_open + f_tall_snow * z0_base_v * expf(-0.5f * d_snow_m);
        z0m_v = fmaxf(1e-3f, (1.0f - snow_cov) * z0_base_v + snow_cov * z0m_snow);
        const float z0h_land = fmaxf(1e-5f, z0_base_v * (0.01f + 0.09f * fmaxf(veg_v, f_high_veg)));
        const float z0h_snow_open = (1.0f - sn_depth_w) * z0h_land + sn_depth_w * 2.0e-4f;
        const float z0h_snow = fmaxf(1e-5f, (1.0f - f_tall_snow) * z0h_snow_open + f_tall_snow * z0h_land);
        z0h_v = fmaxf(1e-5f, (1.0f - snow_cov) * z0h_land + snow_cov * z0h_snow);

        const float r_abs = (1.0f - alb) * sw_in + emis * lw_in;
        // ECMWF IFS HTESSEL / ecLand Part IV Table 8.2 skin conductivity [W m^-2 K^-1]:
        // Bare ground: 15/15, low veg (crops/grass): 10/10, high veg (forest): 20 unstable / 15 stable.
        const float lam_veg_u = 10.0f * (1.0f - f_high_veg) + 20.0f * f_high_veg;
        const float lam_veg_s = 10.0f * (1.0f - f_high_veg) + 15.0f * f_high_veg;
        const float lam_unstab = 15.0f * (1.0f - veg_v) + lam_veg_u * veg_v;
        const float lam_stab = 15.0f * (1.0f - veg_v) + lam_veg_s * veg_v;
        // Snowpack thermal insulation (compacted rho_s=250 kg/m^3, k_s=0.20 W/(m K); exposed canopy keeps 10 W/(m^2 K))
        const float lam_snow_open = fmaxf(1.5f, 1.0f / (1.0f / 7.0f + d_snow_m / 0.20f));
        const float lam_snow = (1.0f - f_high_veg) * lam_snow_open + f_high_veg * 10.0f;
        float lambda_sk = (1.0f - snow_cov) * lam_unstab + snow_cov * lam_snow;

        // 4-layer HTESSEL root-zone moisture stress [0.07, 0.21, 0.72, 1.89 m]
        const float wr[4] = {
            0.24f - 0.05f * f_high_veg,
            0.38f - 0.03f * f_high_veg,
            0.31f + 0.04f * f_high_veg,
            0.07f + 0.04f * f_high_veg
        };
        const float sm_denom = fmaxf(th_fc - th_wilt, 0.05f);
        float w_root_eff[4];
        float w_root_sum = 0.0f;
        float f_sm_top = 0.05f;
        float f_frz_top = 1.0f;
        for (int m = 0; m < 4; ++m) {
            const float ts_m = static_cast<float>(ts_soil[m]);
            const float ms_m = static_cast<float>(ms_soil[m]);
            const float f_sm_m = fminf(1.0f, fmaxf(0.05f, (ms_m - th_wilt) / sm_denom));
            const float f_frz_m = (ts_m >= 273.15f) ? 1.0f
                                : ((ts_m <= 270.15f) ? 0.15f : (0.15f + 0.85f * (ts_m - 270.15f) / 3.0f));
            if (m == 0) {
                f_sm_top = f_sm_m;
                f_frz_top = f_frz_m;
            }
            w_root_eff[m] = wr[m] * f_sm_m * f_frz_m;
            w_root_sum += w_root_eff[m];
        }
        const float f_sm_root = fminf(1.0f, fmaxf(0.05f, w_root_sum));
        const float f_rad = (0.55f * sw_in * 2.0f / 100.0f + 0.02f) / (0.55f * sw_in * 2.0f / 100.0f + 1.0f);
        // Jarvis (1976) cold-season stomatal dormancy for T < 288.15 K (leaves warm/heatwave regimes >= 288 K untouched)
        const float dt_cold = fmaxf(0.0f, 288.15f - fmaxf(t_a_at_sfc, 270.15f));
        const float f_temp = fmaxf(0.30f, 1.0f - 0.0025f * dt_cold * dt_cold);
        const float r_c_min = 60.0f * (1.0f - f_high_veg) + 80.0f * f_high_veg;
        const float r_canopy = r_c_min / fmaxf(f_sm_root * f_rad * f_temp, 0.02f);
        const float r_soil = 55.0f / fmaxf(f_sm_top * f_frz_top, 0.04f);
        // HTESSEL/Deardorff skin & canopy dew/interception reservoir [kg m^-2]
        const float w_can_max = fmaxf(0.15f, 0.20f * (0.5f + veg_v));
        float w_can = canopy_water ? fminf(w_can_max, fmaxf(0.0f, canopy_water[col])) : 0.0f;
        const float f_wet = fminf(1.0f, fmaxf(0.0f, w_can / w_can_max));
        float beta_dry = veg_v * f_sm_root + (1.0f - veg_v) * f_sm_top;
        float beta_veg_fin = 0.0f;
        float beta_nosnow = f_wet + (1.0f - f_wet) * beta_dry;
        float beta_ev = snow_cov * (0.65f * (1.0f - f_high_veg) + 0.30f * f_high_veg) + (1.0f - snow_cov) * beta_nosnow;

        t_sk_new = t_skin ? fminf(340.0f, fmaxf(210.0f, t_skin[col])) : ts0_f;
        if (t_sk_new <= 0.0f) t_sk_new = ts0_f;

        const float land_ri_max = (pcfg.cy46_physics != 0) ? 1.5f : 1.0e6f;
        // 2-outer coupled (M-O <-> Newton skin balance) closure with HTESSEL bare-soil resistance & dew deposition
        for (int outer = 0; outer < 2; ++outer) {
            const float w_stab_sk = fminf(1.0f, fmaxf(0.0f, (ts0_f - t_sk_new) / 1.5f));
            const float lam_bare = lam_unstab * (1.0f - w_stab_sk) + lam_stab * w_stab_sk;
            lambda_sk = (1.0f - snow_cov) * lam_bare + snow_cov * lam_snow;
            const float th_sk = t_sk_new / pi_s;
            const bool use_snow_ice_outer = (snow_cov > 1e-4f) && (t_sk_new < T_FREEZE_F);
            const float q_sat_sk = use_snow_ice_outer
                ? ((1.0f - snow_cov) * qsat_water(t_sk_new, p_s) + snow_cov * qsat_ice(t_sk_new, p_s))
                : qsat_water(t_sk_new, p_s);
            const float beta_outer = (q_sat_sk < qv_a) ? 1.0f : beta_ev;
            const float q_sk_est = qv_a + beta_outer * (q_sat_sk - qv_a);
            const float thv_a = th_a * (1.0f + EPS_V_F * qv_a);
            const float thv_s = th_sk * (1.0f + EPS_V_F * q_sk_est);
            solve_mo_sfclayrev(za, wspd_eff, thv_a, thv_s, z0m_v, z0h_v, ustar_v, zol_v, cm_v, ch_v, land_ri_max);

            const float g_exch = ch_v * wspd_eff;
            const float beta_veg = 1.0f / (1.0f + g_exch * r_canopy);
            const float beta_bare = 1.0f / (1.0f + g_exch * r_soil);
            beta_veg_fin = beta_veg;
            beta_dry = veg_v * beta_veg + (1.0f - veg_v) * beta_bare;
            beta_nosnow = f_wet + (1.0f - f_wet) * beta_dry;
            const float r_sn_open = 50.0f; // WRF Noah-MP RSURF_SNOW [s m^-1]
            const float r_sn_high = (zol_v > 0.0f) ? 220.0f : 67.0f; // ECMWF IFS Cy50r1 Part IV Eq. 8.22 Tile 7 sub-canopy resistance
            const float beta_sn_open = 1.0f / (1.0f + g_exch * r_sn_open);
            const float beta_sn_high = 1.0f / (1.0f + g_exch * r_sn_high);
            const float beta_snow = (1.0f - f_high_veg) * beta_sn_open + f_high_veg * beta_sn_high;
            beta_ev = snow_cov * beta_snow + (1.0f - snow_cov) * beta_nosnow;
            const float lat_sfc = (swe > 0.1f) ? LS0_F : LV0_F;
            const float flhc = rho_a * CP_D_F * g_exch / pi_s;

            for (int it = 0; it < 6; ++it) {
                const bool use_snow_ice = (snow_cov > 1e-4f) && (t_sk_new < T_FREEZE_F);
                const float qs_t = use_snow_ice
                    ? ((1.0f - snow_cov) * qsat_water(t_sk_new, p_s) + snow_cov * qsat_ice(t_sk_new, p_s))
                    : qsat_water(t_sk_new, p_s);
                const float dqs_t = use_snow_ice
                    ? ((1.0f - snow_cov) * dqsat_water_dt(t_sk_new, p_s) + snow_cov * dqsat_ice_dt(t_sk_new, p_s))
                    : dqsat_water_dt(t_sk_new, p_s);
                const float beta_iter = (qs_t < qv_a) ? 1.0f : beta_ev;
                const float flqc_iter = rho_a * lat_sfc * g_exch * beta_iter;
                const float t2 = t_sk_new * t_sk_new;
                const float t3 = t2 * t_sk_new;
                const float rad_out = emis * STEFAN_BOLTZMANN_F * t3 * t_sk_new;
                const float f_val = r_abs - rad_out - flhc * (t_sk_new - t_a_at_sfc) - flqc_iter * (qs_t - qv_a) - lambda_sk * (t_sk_new - ts0_f);
                const float df = -4.0f * emis * STEFAN_BOLTZMANN_F * t3 - flhc - flqc_iter * dqs_t - lambda_sk;
                const float dt_step = fminf(15.0f, fmaxf(-15.0f, -f_val / fminf(df, -1.0f)));
                t_sk_new = fminf(340.0f, fmaxf(200.0f, t_sk_new + dt_step));
                if (fabsf(dt_step) < 1e-4f) break;
            }
            if (swe > 0.05f && t_sk_new > T_FREEZE_F) {
                t_sk_new = T_FREEZE_F;
            }
            h_flux = flhc * (t_sk_new - t_a_at_sfc);
            const bool use_snow_ice_fin = (snow_cov > 1e-4f) && (t_sk_new < T_FREEZE_F);
            const float qs_fin = use_snow_ice_fin
                ? ((1.0f - snow_cov) * qsat_water(t_sk_new, p_s) + snow_cov * qsat_ice(t_sk_new, p_s))
                : qsat_water(t_sk_new, p_s);
            const float beta_fin = (qs_fin < qv_a) ? 1.0f : beta_ev;
            const float flqc_fin = rho_a * lat_sfc * g_exch * beta_fin;
            le_flux = flqc_fin * (qs_fin - qv_a);
            q_sk_eff = qv_a + beta_fin * (qs_fin - qv_a);
        }

        const double g0_flux_d = static_cast<double>(lambda_sk) * (static_cast<double>(t_sk_new) - ts_soil[0]);
        const float g0_flux = static_cast<float>(g0_flux_d);
        float melt_mass = 0.0f;
        if (swe > 0.05f && t_sk_new >= T_FREEZE_F) {
            const float tf2 = T_FREEZE_F * T_FREEZE_F;
            const float e_avail = r_abs - emis * STEFAN_BOLTZMANN_F * tf2 * tf2 - h_flux - le_flux - g0_flux;
            if (e_avail > 0.0f) {
                const float f_melt = (pcfg.cy46_physics != 0) ? fmaxf(snow_cov, 0.25f) : 1.0f;
                const float dm = fminf(swe, f_melt * e_avail * dt_f / LF0_F);
                swe -= dm;
                melt_mass = dm;
            }
        }

        // Solve 4-layer soil thermal & hydrological budgets in FP64 to prevent T+dT stagnation in deep layers
        double kappa_s[4], cs_s[4];
        for (int m = 0; m < 4; ++m) {
            const double sr = fmin(1.0, fmax(0.05, ms_soil[m] / th_sat_d));
            const double ke = (ts_soil[m] < T_FREEZE) ? sr : fmax(0.0, log10(sr) + 1.0);
            kappa_s[m] = (k_sat_d - k_dry_d) * ke + k_dry_d;
            const double frozen_c = (fabs(ts_soil[m] - T_FREEZE) < 1.5) ? 8.0e6 : 0.0;
            cs_s[m] = (1.0 - th_sat_d) * 2.1e6 + ms_soil[m] * 4.18e6 + frozen_c;
        }
        double a_t[4] = {}, b_t[4] = {}, c_t[4] = {}, d_t[4] = {};
        for (int m = 0; m < 4; ++m) {
            const double dz_m = c_soil_dz[m];
            const double cap = cs_s[m] * dz_m / dt_s;
            double c_up = 0.0, c_dn = 0.0;
            if (m > 0) {
                const double k_if = 2.0 * kappa_s[m - 1] * kappa_s[m] / fmax(kappa_s[m - 1] + kappa_s[m], 0.05);
                c_up = k_if / (0.5 * (c_soil_dz[m - 1] + dz_m));
            }
            if (m < 3) {
                const double k_if = 2.0 * kappa_s[m] * kappa_s[m + 1] / fmax(kappa_s[m] + kappa_s[m + 1], 0.05);
                c_dn = k_if / (0.5 * (dz_m + c_soil_dz[m + 1]));
            }
            a_t[m] = -c_up;
            c_t[m] = -c_dn;
            b_t[m] = cap + c_up + c_dn;
            d_t[m] = cap * ts_soil[m];
        }
        d_t[0] += g0_flux_d;
        solve_tridiag_4(a_t, b_t, c_t, d_t, ts_soil);

        const float lat_sfc_fin = (swe > 0.1f) ? LS0_F : LV0_F;
        const float p_liq_kgm2 = p_liq * dt_f;
        const float p_int_kgm2 = (1.0f - snow_cov) * fminf(fmaxf(0.0f, w_can_max - w_can), (0.25f + 0.50f * veg_v) * p_liq_kgm2);
        const float dew_kgm2 = (1.0f - snow_cov) * fmaxf(0.0f, -le_flux * dt_f / lat_sfc_fin);
        const float frac_can_evap = (beta_nosnow > 1e-6f) ? fminf(1.0f, f_wet / beta_nosnow) : 0.0f;
        const float evap_tot_kgm2 = (1.0f - snow_cov) * fmaxf(0.0f, le_flux * dt_f / lat_sfc_fin);
        const float w_can_avail = w_can + p_int_kgm2 + dew_kgm2;
        const float evap_can_kgm2 = fminf(w_can_avail, frac_can_evap * evap_tot_kgm2);
        w_can = w_can_avail - evap_can_kgm2;
        const float can_overflow_kgm2 = fmaxf(0.0f, w_can - w_can_max);
        w_can -= can_overflow_kgm2;
        if (canopy_water) canopy_water[col] = fminf(w_can_max, fmaxf(0.0f, w_can));

        const float frac_veg_ev = (beta_dry > 1e-6f) ? fminf(1.0f, fmaxf(0.0f, (veg_v * beta_veg_fin) / beta_dry)) : 0.0f;
        const double evap_soil_ms = fmax(0.0, static_cast<double>(evap_tot_kgm2 - evap_can_kgm2)) / (1000.0 * dt_s);
        const double evap_bare_ms = (1.0 - static_cast<double>(frac_veg_ev)) * evap_soil_ms;
        const double evap_trans_ms = static_cast<double>(frac_veg_ev) * evap_soil_ms;
        const double p_through_ms = fmax(0.0, static_cast<double>(p_liq_kgm2 - p_int_kgm2 + can_overflow_kgm2)) / (1000.0 * dt_s);
        const double infil_ms = p_through_ms + static_cast<double>(melt_mass) / (1000.0 * dt_s) - evap_bare_ms;
        double hyd_d[4], hyd_k[4];
        for (int m = 0; m < 4; ++m) {
            const double sr = fmin(1.0, fmax(0.05, ms_soil[m] / th_sat_d));
            hyd_k[m] = ksat_h_d * pow(sr, 2.0 * b_hyd_d + 3.0);
            hyd_d[m] = (b_hyd_d * ksat_h_d * psi_sat_d / th_sat_d) * pow(sr, b_hyd_d + 2.0);
        }
        double a_m[4] = {}, b_m[4] = {}, c_m[4] = {}, d_m[4] = {};
        for (int m = 0; m < 4; ++m) {
            const double dz_m = c_soil_dz[m];
            const double cap_m = dz_m / dt_s;
            const double g_up = (m > 0) ? 0.5 * (hyd_d[m - 1] + hyd_d[m]) / (0.5 * (c_soil_dz[m - 1] + dz_m)) : 0.0;
            const double g_dn = (m < 3) ? 0.5 * (hyd_d[m] + hyd_d[m + 1]) / (0.5 * (dz_m + c_soil_dz[m + 1])) : 0.0;
            const double k_up = (m > 0) ? 0.5 * (hyd_k[m - 1] + hyd_k[m]) : 0.0;
            const double k_dn = (m < 3) ? 0.5 * (hyd_k[m] + hyd_k[m + 1]) : hyd_k[3];
            a_m[m] = -g_up;
            c_m[m] = -g_dn;
            b_m[m] = cap_m + g_up + g_dn;
            d_m[m] = cap_m * ms_soil[m] + (k_up - k_dn);
        }
        d_m[0] += infil_ms;
        const double w_norm = fmax(static_cast<double>(w_root_sum), 1e-9);
        for (int m = 0; m < 4; ++m) {
            d_m[m] -= evap_trans_ms * (static_cast<double>(w_root_eff[m]) / w_norm);
        }
        solve_tridiag_4(a_m, b_m, c_m, d_m, ms_soil);

        for (int m = 0; m < 4; ++m) {
            const size_t sidx = static_cast<size_t>(m) * n2 + col;
            if (soil_t) soil_t[sidx] = fmin(340.0, fmax(210.0, ts_soil[m]));
            if (soil_m) soil_m[sidx] = fmin(th_sat_d, fmax(0.02, ms_soil[m]));
        }
        if (snow_swe) snow_swe[col] = swe;
    } else if (lake_v >= 0.5f) {
        constexpr float RHO_W = 1000.0f, CP_W = 4192.0f, RHO_CP_W = RHO_W * CP_W;
        constexpr float K_ICE = 2.29f, RHO_ICE = 917.0f, C_ALB_MR = 95.6f, T_MAX_DENS = 277.13f;
        const float lake_depth = fminf(depth_v, 40.0f);

        float t_w = t_skin ? fminf(315.0f, fmaxf(250.0f, t_skin[col])) : 283.0f;
        float t_b = lake_tbot ? fminf(315.0f, fmaxf(273.15f, lake_tbot[col])) : 280.0f;
        float h_ml = lake_hmld ? fminf(lake_depth, fmaxf(0.01f, lake_hmld[col])) : fminf(lake_depth, 2.5f);
        float c_th = lake_ctheta ? fminf(0.80f, fmaxf(0.50f, lake_ctheta[col])) : 0.65f;
        float h_ice = lake_hice ? fminf(3.0f, fmaxf(0.0f, lake_hice[col])) : 0.0f;

        const bool ice_cov = (h_ice > 1e-4f);
        const float alb = ice_cov ? fminf(0.65f, fmaxf(0.15f, 0.60f - 0.45f * expf(-C_ALB_MR * fmaxf(0.0f, T_FREEZE_F - t_w) / T_FREEZE_F))) : 0.07f;
        const float emis = ice_cov ? 0.985f : 0.97f;
        z0m_v = ice_cov ? 1e-3f : fmaxf(1e-4f, 0.014f * 0.04f / GRAVITY_F + 1.5e-5f);
        z0h_v = z0m_v * 0.1f;

        for (int it = 0; it < 2; ++it) {
            const float th_sk = t_w / pi_s;
            const float qs_sk = ice_cov ? qsat_ice(t_w, p_s) : qsat_water(t_w, p_s);
            const float thv_a = th_a * (1.0f + EPS_V_F * qv_a);
            const float thv_s = th_sk * (1.0f + EPS_V_F * qs_sk);
            solve_mo_sfclayrev(za, wspd_eff, thv_a, thv_s, z0m_v, z0h_v, ustar_v, zol_v, cm_v, ch_v);
            if (!ice_cov) z0m_v = fminf(0.02f, fmaxf(1e-4f, 0.014f * ustar_v * ustar_v / GRAVITY_F + 1.5e-5f / ustar_v));
            const float g_exch = ch_v * wspd_eff;
            h_flux = rho_a * CP_D_F * g_exch * (th_sk - th_a);
            le_flux = rho_a * (ice_cov ? LS0_F : LV0_F) * g_exch * (qs_sk - qv_a);
            q_sk_eff = qs_sk;
        }
        const float tw2 = t_w * t_w;
        const float q_net = (1.0f - alb) * sw_in + emis * lw_in - emis * STEFAN_BOLTZMANN_F * tw2 * tw2 - h_flux - le_flux;

        if (h_ice > 1e-4f || (t_w <= T_FREEZE_F && q_net < 0.0f)) {
            if (h_ice < 1e-4f) h_ice = 0.005f;
            const float t_new_ice = t_w + (q_net - K_ICE * (t_w - T_FREEZE_F) / fmaxf(h_ice, 0.01f)) * dt_f / (RHO_ICE * 2100.0f * fminf(h_ice, 0.1f));
            if (t_new_ice > T_FREEZE_F) {
                t_w = T_FREEZE_F;
                const float e_melt = fmaxf(0.0f, q_net) * dt_f;
                h_ice = fmaxf(0.0f, h_ice - e_melt / (RHO_ICE * LF0_F));
            } else {
                t_w = fmaxf(230.0f, t_new_ice);
                const float q_cond = K_ICE * (T_FREEZE_F - t_w) / fmaxf(h_ice, 0.01f);
                h_ice = fminf(3.0f, fmaxf(0.0f, h_ice + q_cond * dt_f / (RHO_ICE * LF0_F)));
            }
            if (h_ice <= 1e-4f) { h_ice = 0.0f; t_w = T_FREEZE_F; }
            t_sk_new = t_w;
        } else {
            const float c_eff = RHO_CP_W * fminf(lake_depth, fmaxf(0.5f, h_ml + (1.0f - c_th) * (lake_depth - h_ml)));
            const float alpha_t = 1.6509e-5f * (t_w - T_MAX_DENS);
            const float buoy_s = GRAVITY_F * alpha_t * q_net / RHO_CP_W;
            const float u_star_w = sqrtf(rho_a / RHO_W) * ustar_v;
            if (buoy_s < 0.0f || u_star_w > 0.015f) {
                const float w_conv = (buoy_s < 0.0f) ? cbrtf(-buoy_s * h_ml) : 0.0f;
                const float dh = 0.25f * sqrtf(u_star_w * u_star_w + w_conv * w_conv);
                h_ml = fminf(lake_depth, h_ml + dh * dt_f * 0.2f);
            } else {
                const float us3 = u_star_w * u_star_w * u_star_w;
                const float l_ob = fmaxf(0.2f, us3 / fmaxf(KARMAN_F * buoy_s, 1e-12f));
                h_ml = fminf(lake_depth, fmaxf(0.2f, h_ml + (fminf(lake_depth, l_ob) - h_ml) * (dt_f / 3600.0f)));
            }
            t_w = fminf(315.0f, fmaxf(T_FREEZE_F, t_w + q_net * dt_f / c_eff));
            if (h_ml >= 0.98f * lake_depth) {
                t_b = t_w;
            } else {
                t_b += (t_w - t_b) * (dt_f / (14.0f * 86400.0f));
            }
            c_th = fminf(0.80f, fmaxf(0.50f, c_th + (0.65f - c_th) * (dt_f / 7200.0f)));
            t_sk_new = t_w;
        }

        if (lake_tbot) lake_tbot[col] = t_b;
        if (lake_hmld) lake_hmld[col] = h_ml;
        if (lake_ctheta) lake_ctheta[col] = c_th;
        if (lake_hice) lake_hice[col] = h_ice;
    } else {
        const float sst_b = sst_bulk ? fminf(312.0f, fmaxf(271.15f, sst_bulk[col]))
                                     : (t_skin ? fminf(312.0f, fmaxf(271.15f, t_skin[col])) : 284.0f);
        float d_cool = dt_cool ? fminf(0.3f, fmaxf(-2.0f, dt_cool[col])) : 0.0f;
        float d_warm = dt_warm ? fminf(5.0f, fmaxf(0.0f, dt_warm[col])) : 0.0f;
        const float t_sk = fminf(315.0f, fmaxf(271.15f, sst_b + d_cool + d_warm));
        const float th_sk = t_sk / pi_s;

        float q_sea_sat = 0.0f, wspd_coare = wspd_eff;
        const float sea_ri_max = (pcfg.cy46_physics != 0) ? 1.5f : 1.0e6f;
        const float sea_zol_max = (pcfg.cy46_physics != 0) ? 5.0f : 8.0f;
        const bool use_sheba = (pcfg.cy46_physics != 0);
        solve_coare36(za, u_spd, t_a, th_a, qv_a, p_a, t_sk, th_sk, p_s, depth_v,
                      ustar_v, z0m_v, z0h_v, zol_v, cm_v, ch_v, q_sea_sat, wspd_coare, sea_ri_max, sea_zol_max, use_sheba);

        wspd_drag = fmaxf(wspd_coare, 0.3f);
        const float g_exch = ch_v * wspd_drag;
        h_flux = rho_a * CP_D_F * g_exch * (th_sk - th_a);
        le_flux = rho_a * LV0_F * g_exch * (q_sea_sat - qv_a);
        q_sk_eff = q_sea_sat;

        constexpr float RHO_W = 1025.0f, CP_W = 3985.0f, K_W = 0.60f, NU_W = 1.1e-6f;
        constexpr float EMIS_O = 0.97f, ALB_O = 0.06f;
        const float sw_net = (1.0f - ALB_O) * sw_in;
        const float ts2 = t_sk * t_sk;
        const float lw_net = EMIS_O * lw_in - EMIS_O * STEFAN_BOLTZMANN_F * ts2 * ts2;
        const float q_ns_cool = -(lw_net - h_flux - le_flux);
        const float q_cool_eff = q_ns_cool - 0.12f * sw_net;
        const float us_w = fmaxf(1e-4f, sqrtf(rho_a / RHO_W) * ustar_v);
        const float nu3 = NU_W * NU_W * NU_W;
        const float us2 = us_w * us_w;
        const float a_cs = 16.0f * GRAVITY_F * 2.1e-4f * RHO_W * CP_W * nu3 * fmaxf(0.0f, q_cool_eff)
                         / (us2 * us2 * K_W * K_W + 1e-18f);
        const float lambda_s = 6.0f / cbrtf(1.0f + powf(a_cs, 0.75f));
        const float delta_cool = fminf(0.01f, fmaxf(2e-4f, lambda_s * NU_W / us_w));
        d_cool = fminf(0.25f, fmaxf(-1.5f, -q_cool_eff * delta_cool / K_W));

        const float d_warm_depth = fminf(3.0f, fmaxf(1.0f, 0.5f * depth_v));
        const float sw_abs_w = 0.65f * sw_net;
        const float q_warm_net = sw_abs_w - q_ns_cool;
        const float mix_diss = 2.0f * KARMAN_F * us_w / d_warm_depth;
        d_warm = fmaxf(0.0f, (d_warm + (q_warm_net / (RHO_W * CP_W * d_warm_depth)) * dt_f) / (1.0f + mix_diss * dt_f));
        d_warm = fminf(4.5f, d_warm);

        t_sk_new = fminf(315.0f, fmaxf(271.15f, sst_b + d_cool + d_warm));
        if (dt_cool) dt_cool[col] = d_cool;
        if (dt_warm) dt_warm[col] = d_warm;

        // Fractional SI3 sea-ice mosaic over ocean: blend COARE open-ocean fluxes with snow/ice M-O
        const float sic_v = sea_ice_frac ? fminf(1.0f, fmaxf(0.0f, sea_ice_frac[col])) : 0.0f;
        (void)sea_ice_thick;
        if (sic_v > 1e-4f) {
            const float t_ice = sea_ice_tsfc ? fminf(273.15f, fmaxf(190.0f, sea_ice_tsfc[col])) : 268.0f;
            const float th_ice = t_ice / pi_s;
            const float q_ice_sat = qsat_from_es(es_ice(t_ice), p_s);
            const float z0m_ice = 0.001f;
            const float z0h_ice = 0.0002f;
            float ustar_ice = 0.05f, zol_ice = 0.0f, cm_ice = 1e-3f, ch_ice = 1e-3f;
            solve_mo_sfclayrev(
                za, wspd_eff,
                th_a * (1.0f + 0.608f * qv_a),
                th_ice * (1.0f + 0.608f * q_ice_sat),
                z0m_ice, z0h_ice, ustar_ice, zol_ice, cm_ice, ch_ice
            );
            const float h_ice = rho_a * CP_D_F * ch_ice * wspd_eff * (th_ice - th_a);
            const float le_ice = rho_a * 2.834e6f * ch_ice * wspd_eff * (q_ice_sat - qv_a);
            const float open_f = 1.0f - sic_v;
            h_flux = open_f * h_flux + sic_v * h_ice;
            le_flux = open_f * le_flux + sic_v * le_ice;
            q_sk_eff = open_f * q_sk_eff + sic_v * q_ice_sat;
            t_sk_new = open_f * t_sk_new + sic_v * t_ice;
            ustar_v = open_f * ustar_v + sic_v * ustar_ice;
            cm_v = open_f * cm_v + sic_v * cm_ice;
            ch_v = open_f * ch_v + sic_v * ch_ice;
            z0m_v = open_f * z0m_v + sic_v * z0m_ice;
            z0h_v = open_f * z0h_v + sic_v * z0h_ice;
            zol_v = open_f * zol_v + sic_v * zol_ice;
            wspd_drag = open_f * wspd_drag + sic_v * wspd_eff;
        }
    }

    if (canopy_water && lsm_v < 0.5f) canopy_water[col] = 0.0f;
    if (t_skin) t_skin[col] = t_sk_new;
    if (shf) shf[col] = h_flux;
    if (lhf) lhf[col] = le_flux;
    if (ustar) ustar[col] = ustar_v;
    if (sfc_drag_coeff) sfc_drag_coeff[col] = rho_a * cm_v * wspd_drag;

    // M-O profile interpolation at 2m (T, q) and 10m (u, v) with ECMWF IFS Cy49r1 / KNMI TR-302 stable limiter (sppcfl_mod.F90)
    const float z_2 = fminf(za, 2.0f);
    const float z_10 = fminf(za, 10.0f);
    const float za_s = za + z0m_v;
    const float z2_s = z_2 + z0m_v;
    const float z10_s = z_10 + z0m_v;
    const bool use_sea_sheba = (lsm_v < 0.5f) && (lake_v < 0.5f) && (pcfg.cy46_physics != 0);
    const float ph_2 = use_sea_sheba ? psih_coare36(zol_v * (z2_s / za_s)) : psih_jimenez(zol_v * (z2_s / za_s));
    const float ph_a = use_sea_sheba ? psih_coare36(zol_v) : psih_jimenez(zol_v);
    const float ph_0 = use_sea_sheba ? psih_coare36(zol_v * z0h_v / za_s) : psih_jimenez(zol_v * z0h_v / za_s);
    const float fh_num = fmaxf(0.1f, logf(z2_s / fmaxf(z0h_v, 1e-6f)) - ph_2 + ph_0);
    const float fh_den = fmaxf(0.5f, logf(za_s / fmaxf(z0h_v, 1e-6f)) - ph_a + ph_0);
    const float w_2m_raw = fminf(1.0f, fmaxf(0.0f, fh_num / fh_den));
    const float z_lim_tr302 = (zol_v > 0.0f) ? ((2.0f / PI_CONST_F) * atanf(0.3f * zol_v)) : 0.0f;
    const float w_2m = fminf(1.0f, fmaxf(0.0f, w_2m_raw * (1.0f - z_lim_tr302) + 0.75f * z_lim_tr302));

    float w_10m;
    if (lsm_v >= 0.5f && z0m_v > 0.03f) {
        // DWD ICON-D2 / ecLand LBLEND: expose WMO 0.03 m terrain on flat land; blend back toward z0m_v over steep relief
        float dh_loc = 0.0f;
        const int32_t im = (i > 0) ? (i - 1) : i;
        const int32_t ip = (i + 1 < cfg.nx) ? (i + 1) : i;
        const int32_t jm = (j > 0) ? (j - 1) : j;
        const int32_t jp = (j + 1 < cfg.ny) ? (j + 1) : j;
        dh_loc = fmaxf(dh_loc, fabsf(hs - g.hs_f[static_cast<size_t>(j) * cfg.nx + im]));
        dh_loc = fmaxf(dh_loc, fabsf(hs - g.hs_f[static_cast<size_t>(j) * cfg.nx + ip]));
        dh_loc = fmaxf(dh_loc, fabsf(hs - g.hs_f[static_cast<size_t>(jm) * cfg.nx + i]));
        dh_loc = fmaxf(dh_loc, fabsf(hs - g.hs_f[static_cast<size_t>(jp) * cfg.nx + i]));
        const float f_oro_shelter = fminf(1.0f, fmaxf(0.0f, (dh_loc - 6.0f) / 24.0f));
        const float z0_wmo_eff = 0.03f + f_oro_shelter * (z0m_v - 0.03f);

        const float z_b = fmaxf(za, 40.0f);
        const float zb_s = z_b + z0m_v;
        const float fm_b_num = fmaxf(0.1f, logf(zb_s / fmaxf(z0m_v, 1e-5f)) - psim_jimenez(zol_v * (zb_s / za_s)) + psim_jimenez(zol_v * z0m_v / za_s));
        const float fm_b_den = fmaxf(0.5f, logf(za_s / fmaxf(z0m_v, 1e-5f)) - psim_jimenez(zol_v) + psim_jimenez(zol_v * z0m_v / za_s));
        const float u_b_over_ua = fminf(1.5f, fmaxf(0.5f, fm_b_num / fm_b_den));
        const float z10_w = z_10 + z0_wmo_eff;
        const float zb_w = z_b + z0_wmo_eff;
        const float fm_w_num = fmaxf(0.1f, logf(z10_w / z0_wmo_eff) - psim_jimenez(zol_v * (z10_w / za_s)) + psim_jimenez(zol_v * z0_wmo_eff / za_s));
        const float fm_w_den = fmaxf(0.5f, logf(zb_w / z0_wmo_eff) - psim_jimenez(zol_v * (zb_w / za_s)) + psim_jimenez(zol_v * z0_wmo_eff / za_s));
        w_10m = fminf(1.0f, fmaxf(0.0f, u_b_over_ua * (fm_w_num / fm_w_den)));
    } else {
        const float pm_10 = use_sea_sheba ? psim_coare36(zol_v * (z10_s / za_s)) : psim_jimenez(zol_v * (z10_s / za_s));
        const float pm_a = use_sea_sheba ? psim_coare36(zol_v) : psim_jimenez(zol_v);
        const float pm_0 = use_sea_sheba ? psim_coare36(zol_v * z0m_v / za_s) : psim_jimenez(zol_v * z0m_v / za_s);
        const float fm_num = fmaxf(0.1f, logf(z10_s / fmaxf(z0m_v, 1e-5f)) - pm_10 + pm_0);
        const float fm_den = fmaxf(0.5f, logf(za_s / fmaxf(z0m_v, 1e-5f)) - pm_a + pm_0);
        w_10m = fminf(1.0f, fmaxf(0.0f, fm_num / fm_den));
    }

    const float th_sk = t_sk_new / pi_s;
    const float th_2m = th_sk + w_2m * (th_a - th_sk);
    const float p_2m = p_s * expf(-GRAVITY_F * z_2 / (R_D_F * tv_a));
    if (t2m) t2m[col] = th_2m * powf(p_2m / P0_PA_F, KAPPA_F);
    if (q2m) q2m[col] = fmaxf(1e-7f, q_sk_eff + w_2m * (qv_a - q_sk_eff));
    if (u10m) u10m[col] = w_10m * u_c;
    if (v10m) v10m[col] = w_10m * v_c;
}

// ===========================================================================
// PILLAR 2 (YSU Nonlocal PBL + HARATU 1.5-Order Prognostic TKE + Shallow EDMF)
// ===========================================================================

__device__ inline void eval_haratu_lengths_k(
    float z_if, float hpbl, float p_if, float e_if, float n2, float wtv0,
    float ustar_v, float wstar,
    float& l_m_out, float& l_h_out, float& km_out, float& kh_out
) {
    // HARATU (de Rooy et al. 2022 GMD 15, Eqs. 4, 14-16, 27-28; Lenderink & Holtslag 2004):
    //   c_0 = 3.75, c_n = 1/sqrt(c_0) = 0.5163978, c_h = 0.11, c_m = 0.20, p = 2, l_inf = 40 m.
    //   ECMWF IFS Cy50r1 (May 2026): reduced stable stratospheric diffusion (l_inf = 10 m for p < 200 hPa).
    constexpr float C_N = 0.51639778f;
    constexpr float C_H = 0.11f;
    constexpr float C_M = 0.20f;
    const float sqe = sqrtf(fmaxf(e_if, 1.0e-4f));
    const float l_inf = (p_if < 20000.0f && n2 > 0.0f) ? 10.0f : 40.0f;
    const float l_min = 1.0f / (1.0f / l_inf + 1.0f / fmaxf(0.5f * C_N * KARMAN_F * fmaxf(z_if, 1.0f), 0.2f));

    float l_int = 0.0f;
    if (z_if < hpbl) {
        const float s = fminf(0.99f, fmaxf(0.0f, z_if / fmaxf(hpbl, 20.0f)));
        const float phi_c = (wtv0 > 0.0f)
            ? fminf(2.5f, 1.0f + 0.5f * sqrtf(wstar / fmaxf(ustar_v, 0.05f)))
            : 1.0f;
        l_int = C_N * KARMAN_F * z_if * (1.0f - s) * phi_c;
    }
    const float inv_l0_sq = 1.0f / fmaxf(l_int * l_int + l_min * l_min, 0.04f);

    float l_m, l_h;
    if (n2 > 1.0e-8f) {
        const float n_bv = sqrtf(n2);
        const float ls_m = fmaxf(0.2f, C_M * sqe / n_bv);
        const float ls_h = fmaxf(0.2f, C_H * sqe / n_bv);
        l_m = rsqrtf(inv_l0_sq + 1.0f / (ls_m * ls_m));
        l_h = rsqrtf(inv_l0_sq + 1.0f / (ls_h * ls_h));
    } else {
        l_m = rsqrtf(inv_l0_sq);
        l_h = (wtv0 > 0.0f) ? (1.18f * l_m) : l_m;
    }
    l_m_out = l_m;
    l_h_out = l_h;
    km_out = fminf(1000.0f, fmaxf(0.01f, l_m * sqe));
    kh_out = fminf(1000.0f, fmaxf(0.01f, l_h * sqe));
}

__device__ inline float eval_moist_n2_if(
    float thk, float thkp, float tk, float tkp, float pk, float pkp,
    float qvk, float qvkp, float qck, float qckp, float dz_mid
) {
    const float thvk = thk * (1.0f + EPS_V_F * qvk);
    const float thvkp = thkp * (1.0f + EPS_V_F * qvkp);
    const float n2_dry = (GRAVITY_F / fmaxf(0.5f * (thvk + thvkp), 150.0f)) * ((thvkp - thvk) / dz_mid);
    const float qc_if = 0.5f * (qck + qckp);
    if (qc_if <= 1.0e-5f) {
        return n2_dry;
    }

    // Durran & Klemp (1982) Eq. (36) saturated Brunt-Vaisala N^2_m inside liquid cloud
    const float t_m = fmaxf(150.0f, 0.5f * (tk + tkp));
    const float p_m = fmaxf(1000.0f, 0.5f * (pk + pkp));
    const float qs_m = qsat_water(t_m, p_m);
    const float lv_q_rt = (LV0_F * qs_m) / (R_D_F * t_m);
    const float gamma_m = (GRAVITY_F / CP_D_F) * (1.0f + lv_q_rt)
                        / (1.0f + EPS_MW_F * LV0_F * lv_q_rt / (CP_D_F * t_m));
    const float qt_k = qvk + qck;
    const float qt_kp = qvkp + qckp;
    const float dtdz = (tkp - tk) / dz_mid;
    const float dqtdz = (qt_kp - qt_k) / dz_mid;
    const float n2_moist = (GRAVITY_F / t_m) * (dtdz + gamma_m) * (1.0f + lv_q_rt)
                         - (GRAVITY_F / (1.0f + 0.5f * (qt_k + qt_kp))) * dqtdz;
    const float f_cld = fminf(1.0f, (qc_if - 1.0e-5f) / 4.0e-5f);
    return (1.0f - f_cld) * n2_dry + f_cld * n2_moist;
}

__global__ void nh_pbl_scalar_kernel(
    NhGridConfig cfg,
    NhPhysicsConfig pcfg,
    DeviceStaticGrid g,
    double dt_s,
    const float* u, const float* v, float* pip,
    const float* lsm, const float* shf, const float* lhf, const float* ustar,
    const float* rad_dth_dt,
    float* thp, float* qv, float* qc, const float* qr, float* qi, const float* qs, const float* qg,
    float* tke, float* pblh,
    float* mu_scratch, float* kh_scratch, double* tri_c, double* tri_d
) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t j = blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= cfg.ny || i >= cfg.nx) return;

    const int32_t nz = cfg.nz;
    const size_t n2 = static_cast<size_t>(cfg.ny) * cfg.nx;
    const size_t col = static_cast<size_t>(j) * cfg.nx + i;
    const float pi_sfc_f = powf(static_cast<float>(cfg.p_sfc_pa) / P0_PA_F, KAPPA_F);
    const float th0_f = static_cast<float>(cfg.theta_sfc_k);
    const float nref_f = static_cast<float>(cfg.n_ref_s);
    const float hs = g.hs_f[col];
    const float lsm_v = lsm ? lsm[col] : 1.0f;
    const float f_cor = fabsf(g.fcor_f[col]);
    const float ustar_v = ustar ? fmaxf(0.015f, ustar[col]) : 0.15f;
    const float shf_v = shf ? shf[col] : 0.0f;
    const float lhf_v = lhf ? lhf[col] : 0.0f;

    // Surface thermodynamic level k=0
    float z_0, dz_0, thb0, pib0, th0, pi0, t0, p0, rho0;
    eval_cell_thermo(cfg, g, 0, col, hs, pi_sfc_f, thp, pip, qv, nullptr, nullptr, nullptr, nullptr, nullptr,
                     z_0, dz_0, thb0, pib0, th0, pi0, t0, p0, rho0);
    const float qv0 = (cfg.has_moist && qv) ? fmaxf(0.0f, qv[col]) : 0.0f;
    const float thv0_raw = th0 * (1.0f + EPS_V_F * qv0);
    const float wth0 = shf_v / (rho0 * CP_D_F);
    const float wq0 = lhf_v / (rho0 * LV0_F);
    const float wtv0 = wth0 + 0.608f * t0 * wq0;

    // 1. Diagnose YSU PBL top hpbl using Bulk Richardson number (MMM bl_ysu.F90)
    const float brcr = (wtv0 > 0.0f) ? 0.0f
        : ((lsm_v < 0.5f) ? fminf(0.30f, fmaxf(0.10f, 0.16f * powf(1e-7f * ustar_v / fmaxf(f_cor * 1.5e-5f, 1e-12f), -0.18f)))
                          : 0.25f);

    float hpbl = fmaxf(dz_0, 40.0f);
    const float wstar_init = (wtv0 > 0.0f) ? cbrtf((GRAVITY_F / fmaxf(thv0_raw, 150.0f)) * wtv0 * 600.0f) : 0.0f;
    const float us3_i = ustar_v * ustar_v * ustar_v;
    const float ws3_i = wstar_init * wstar_init * wstar_init;
    const float wscale_init = fmaxf(ustar_v, cbrtf(us3_i + 4.0f * KARMAN_F * ws3_i));
    const float dth_excess = (wtv0 > 0.0f) ? fminf(3.0f, 6.8f * wtv0 / wscale_init) : 0.0f;
    const float thv_ref = thv0_raw + dth_excess;

    float rib_prev = -1.0f, z_prev = z_0 - hs;
    for (int32_t k = 1; k < nz; ++k) {
        const size_t idx = static_cast<size_t>(k) * n2 + col;
        float zk, dzk, thbk, pibk, thk, pik, tk, pk, rhok;
        eval_cell_thermo(cfg, g, k, col, hs, pi_sfc_f, thp, pip, qv, nullptr, nullptr, nullptr, nullptr, nullptr,
                         zk, dzk, thbk, pibk, thk, pik, tk, pk, rhok);
        const float qvk = (cfg.has_moist && qv) ? fmaxf(0.0f, qv[idx]) : 0.0f;
        const float thvk = thk * (1.0f + EPS_V_F * qvk);
        const float z_agl = fmaxf(1.0f, zk - hs);
        const float uc = 0.5f * (read_u_f(u, k, j, i, nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y)
                               + read_u_f(u, k, j, i + 1, nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y));
        const float vc = 0.5f * (read_v_f(v, k, j, i, nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y)
                               + read_v_f(v, k, j + 1, i, nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y));
        const float rib = GRAVITY_F * z_agl * (thvk - thv_ref) / (thv_ref * fmaxf(uc * uc + vc * vc, 0.5f));
        if (rib >= brcr) {
            const float frac = (rib > rib_prev) ? fminf(1.0f, fmaxf(0.0f, (brcr - rib_prev) / (rib - rib_prev))) : 0.5f;
            hpbl = z_prev + frac * (z_agl - z_prev);
            break;
        }
        rib_prev = rib;
        z_prev = z_agl;
        if (z_agl > 4500.0f) { hpbl = 4500.0f; break; }
    }
    hpbl = (wtv0 > 0.0f) ? fminf(4500.0f, fmaxf(dz_0, hpbl)) : fminf(1500.0f, fmaxf(dz_0, hpbl));
    if (pblh) pblh[col] = hpbl;

    const float wstar = (wtv0 > 0.0f) ? cbrtf((GRAVITY_F / fmaxf(thv0_raw, 150.0f)) * wtv0 * hpbl) : 0.0f;
    const float wstar3 = wstar * wstar * wstar;
    const float obukhov_l = (fabsf(wtv0) > 1e-8f) ? (-thv0_raw * us3_i / (KARMAN_F * GRAVITY_F * wtv0)) : 1e6f;
    const float phi_m_sbl = (wtv0 <= 0.0f && obukhov_l > 0.0f)
        ? fminf(6.0f, 1.0f + 5.0f * (0.1f * hpbl / fmaxf(obukhov_l, 2.0f)))
        : 1.0f;
    const float wscale = (wtv0 > 0.0f)
        ? fminf(16.0f * ustar_v, fmaxf(0.2f * ustar_v, cbrtf(us3_i + 4.0f * KARMAN_F * wstar3)))
        : fmaxf(0.05f * ustar_v, ustar_v / phi_m_sbl);

    // 2. Compute PBL diffusivities K_h (HARATU 1.5-order prognostic TKE when cy46_physics != 0, else YSU)
    //    and Shallow EDMF Updraft Mass Flux M_u[k] -> mu_scratch[k]
    const bool use_haratu = (pcfg.cy46_physics != 0) && (tke != nullptr);
    constexpr float AU_EDMF = 0.10f;
    constexpr float C0_HARATU = 3.75f;
    constexpr float C0_SQ_HARATU = C0_HARATU * C0_HARATU; // 14.0625 (de Rooy et al. 2022 Eq. 27)
    float w_u2 = (wtv0 > 0.0f) ? fmaxf(0.25f, 1.5f * wstar * wstar + ustar_v * ustar_v) : 0.0f;
    const float qc0 = (cfg.has_moist && qc) ? fmaxf(0.0f, qc[col]) : 0.0f;
    float thl_u = th0 - (LV0_F / (CP_D_F * pi0)) * qc0 + ((wtv0 > 0.0f) ? 1.5f * wth0 / wscale : 0.0f);
    float qt_u = (qv0 + qc0) + ((wtv0 > 0.0f) ? 1.5f * fmaxf(0.0f, wq0) / wscale : 0.0f);
    bool updraft_alive = (wtv0 > 0.05f * ustar_v * 0.01f || wtv0 > 1e-4f);

    float zk = z_0, dzk = dz_0, thbk = thb0, pibk = pib0, thk = th0, pik = pi0, tk = t0, pk = p0, rhok = rho0;
    float uk_cur = 0.5f * (read_u_f(u, 0, j, i, nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y)
                         + read_u_f(u, 0, j, i + 1, nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y));
    float vk_cur = 0.5f * (read_v_f(v, 0, j, i, nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y)
                         + read_v_f(v, 0, j + 1, i, nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y));
    // Sliding downward-interface quantities for implicit prognostic TKE Thomas assembly
    float km_dn_e = 0.01f, kh_dn_e = 0.01f, lm_dn_e = 2.0f, s2_dn_e = 0.0f, n2_dn_e = 0.0f;
    float rho_dn_e = rho0, dz_dn_e = dz_0, wcasc_dn_e = 0.0f;
    double c_prev_e = 0.0;

    for (int32_t k = 0; k < nz; ++k) {
        const size_t idx_k = static_cast<size_t>(k) * n2 + col;
        float km_up_e = 0.01f, kh_up_e = 0.01f, lm_up_e = 2.0f, s2_up_e = 0.0f, n2_up_e = 0.0f;
        float rho_up_e = rhok, dz_up_e = dzk, wcasc_up_e = 0.0f;

        float zkp = zk, dzkp = dzk, thbkp = thbk, pibkp = pibk, thkp = thk, pikp = pik, tkp = tk, pkp = pk, rhokp = rhok;
        float uk_nxt = uk_cur, vk_nxt = vk_cur;

        if (k + 1 < nz) {
            const size_t idx_kp = static_cast<size_t>(k + 1) * n2 + col;
            eval_cell_thermo(cfg, g, k + 1, col, hs, pi_sfc_f, thp, pip, qv, qc, nullptr, qi, nullptr, nullptr,
                             zkp, dzkp, thbkp, pibkp, thkp, pikp, tkp, pkp, rhokp);

            const float z_if = (g.zeta_w_f[k + 1] + g.b_w_f[k + 1] * hs) - hs;
            const float dz_mid = fmaxf(1.0f, zkp - zk);
            const float rho_if = 0.5f * (rhok + rhokp);
            const float p_if = 0.5f * (pk + pkp);

            const float qvk = (cfg.has_moist && qv) ? fmaxf(0.0f, qv[idx_k]) : 0.0f;
            const float qvkp = (cfg.has_moist && qv) ? fmaxf(0.0f, qv[idx_kp]) : 0.0f;
            const float thvk = thk * (1.0f + EPS_V_F * qvk);
            const float thvkp = thkp * (1.0f + EPS_V_F * qvkp);

            uk_nxt = 0.5f * (read_u_f(u, k + 1, j, i, nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y)
                           + read_u_f(u, k + 1, j, i + 1, nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y));
            vk_nxt = 0.5f * (read_v_f(v, k + 1, j, i, nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y)
                           + read_v_f(v, k + 1, j + 1, i, nz, cfg.ny, cfg.nx, cfg.bc_x, cfg.bc_y));

            float mu_val = 0.0f;
            float w_u2_if = 0.0f;
            if (updraft_alive && z_if < 4000.0f) {
                const float qck = (cfg.has_moist && qc) ? fmaxf(0.0f, qc[idx_k]) : 0.0f;
                const float thl_env = thk - (LV0_F / (CP_D_F * pik)) * qck;
                const float qt_env = qvk + qck;
                const float eps_u = 1.8f / fmaxf(z_if + 100.0f, 100.0f);
                thl_u = (thl_u + eps_u * dz_mid * thl_env) / (1.0f + eps_u * dz_mid);
                qt_u = (qt_u + eps_u * dz_mid * qt_env) / (1.0f + eps_u * dz_mid);

                const float pi_if = 0.5f * (pik + pikp);
                float t_u = thl_u * pi_if;
                const float qc_u = fmaxf(0.0f, qt_u - qsat_water(t_u, p_if));
                t_u = fminf(350.0f, fmaxf(160.0f, (thl_u + (LV0_F / (CP_D_F * pi_if)) * qc_u) * pi_if));
                const float qv_u = fmaxf(0.0f, qt_u - qc_u);
                const float thv_u = (t_u / pi_if) * (1.0f + EPS_V_F * qv_u - qc_u);
                const float thv_env = 0.5f * (thvk + thvkp);
                const float buoy = GRAVITY_F * (thv_u - thv_env) / fmaxf(thv_env, 150.0f);
                w_u2 = (w_u2 + 2.0f * dz_mid * buoy) / (1.0f + 2.0f * eps_u * dz_mid);
                if (w_u2 > 0.01f) {
                    mu_val = AU_EDMF * rho_if * sqrtf(w_u2);
                    w_u2_if = w_u2;
                } else {
                    updraft_alive = false;
                }
            }
            mu_scratch[idx_k] = mu_val;

            if (use_haratu) {
                const float dudz = (uk_nxt - uk_cur) / dz_mid;
                const float dvdz = (vk_nxt - vk_cur) / dz_mid;
                const float qck_h = (cfg.has_moist && qc) ? fmaxf(0.0f, qc[idx_k]) : 0.0f;
                const float qckp_h = (cfg.has_moist && qc) ? fmaxf(0.0f, qc[idx_kp]) : 0.0f;
                s2_up_e = dudz * dudz + dvdz * dvdz;
                n2_up_e = eval_moist_n2_if(thk, thkp, tk, tkp, pk, pkp, qvk, qvkp, qck_h, qckp_h, dz_mid);
                const float e_if = 0.5f * (fmaxf(1.0e-4f, tke[idx_k]) + fmaxf(1.0e-4f, tke[idx_kp]));
                float lh_tmp = 1.0f;
                eval_haratu_lengths_k(z_if, hpbl, p_if, e_if, n2_up_e, wtv0, ustar_v, wstar,
                                      lm_up_e, lh_tmp, km_up_e, kh_up_e);
                rho_up_e = rho_if;
                dz_up_e = dz_mid;
                // Subcloud-cloud TKE energy cascade (de Rooy et al. 2022 Eqs. 18-19: c=0.5, E_l=0.002, Z_wl=200 m)
                if (mu_val > 0.0f && w_u2_if > 0.0f) {
                    const float m_vel = mu_val / fmaxf(rho_if, 0.05f);
                    const float dz_zi = (hpbl - z_if) / 200.0f;
                    const float f_casc = 0.002f * fminf(1.2f, z_if / fmaxf(hpbl, 50.0f)) / (1.0f + dz_zi * dz_zi);
                    wcasc_up_e = fminf(0.05f, 0.5f * f_casc * w_u2_if * m_vel);
                }
                kh_scratch[idx_k] = kh_up_e;
            } else {
                float kh_val = 0.01f;
                if (z_if < hpbl) {
                    const float s = z_if / hpbl;
                    const float km = KARMAN_F * wscale * z_if * (1.0f - s) * (1.0f - s);
                    const float pr = (wtv0 > 0.0f)
                        ? 0.85f
                        : fminf(3.0f, fmaxf(1.0f, 1.0f + 2.1f * (0.1f * hpbl / fmaxf(obukhov_l, 5.0f))));
                    kh_val = fminf(1000.0f, fmaxf(0.01f, km / pr));
                } else {
                    const float dudz = (uk_nxt - uk_cur) / dz_mid;
                    const float dvdz = (vk_nxt - vk_cur) / dz_mid;
                    const float s2 = dudz * dudz + dvdz * dvdz + 1e-8f;
                    const float n2 = (GRAVITY_F / (0.5f * (thvk + thvkp))) * ((thvkp - thvk) / dz_mid);
                    const float ri_loc = n2 / s2;
                    const float ell = (KARMAN_F * z_if) / (1.0f + KARMAN_F * z_if / 30.0f);
                    float fh = 1.0f;
                    if (ri_loc >= 0.0f) {
                        fh = 1.0f / ((1.0f + 5.0f * ri_loc) * (1.0f + 5.0f * ri_loc));
                    } else {
                        fh = 1.0f - (15.0f * ri_loc) / (1.0f + 75.0f * ell * ell * sqrtf(-ri_loc) / (dz_mid * dz_mid));
                    }
                    kh_val = fminf(50.0f, fmaxf(0.01f, ell * ell * sqrtf(s2) * fh));
                }
                if (wtv0 > 0.0f && fabsf(z_if - hpbl) < 0.15f * hpbl) {
                    const float wm3 = wstar3 + 5.0f * us3_i;
                    const float k_ent = 0.15f * dz_mid * cbrtf(wm3) * 0.25f;
                    kh_val = fminf(100.0f, kh_val + k_ent);
                }
                kh_scratch[idx_k] = kh_val;
            }
        }

        if (use_haratu) {
            const float e_cur = fmaxf(1.0e-4f, tke[idx_k]);
            const double mass_k = static_cast<double>(rhok * dzk);
            double a_e = 0.0, c_e = 0.0;
            if (k > 0) {
                a_e = -static_cast<double>(rho_dn_e * (2.0f * km_dn_e) / dz_dn_e);
            }
            if (k + 1 < nz) {
                c_e = -static_cast<double>(rho_up_e * (2.0f * km_up_e) / dz_up_e);
            }
            float p_shear = 0.0f, p_buoy = 0.0f, lm_cell = 2.0f, w_casc_cell = 0.0f;
            if (k == 0) {
                const float z0_agl = fmaxf(2.0f, z_0 - hs);
                p_shear = 0.5f * ((us3_i / (KARMAN_F * z0_agl)) + km_up_e * s2_up_e);
                const float pb_sfc = (wtv0 > 0.0f) ? ((GRAVITY_F / fmaxf(thv0_raw, 150.0f)) * wtv0) : 0.0f;
                p_buoy = 0.5f * (pb_sfc - kh_up_e * n2_up_e);
                lm_cell = fmaxf(1.0f, lm_up_e);
                w_casc_cell = 0.5f * wcasc_up_e;
            } else if (k + 1 == nz) {
                p_shear = km_dn_e * s2_dn_e;
                p_buoy = -kh_dn_e * n2_dn_e;
                lm_cell = fmaxf(1.0f, lm_dn_e);
                w_casc_cell = wcasc_dn_e;
            } else {
                p_shear = 0.5f * (km_dn_e * s2_dn_e + km_up_e * s2_up_e);
                p_buoy = -0.5f * (kh_dn_e * n2_dn_e + kh_up_e * n2_up_e);
                lm_cell = fmaxf(1.0f, 0.5f * (lm_dn_e + lm_up_e));
                w_casc_cell = 0.5f * (wcasc_dn_e + wcasc_up_e);
            }
            float p_rad_cell = 0.0f;
            if (cfg.has_moist && qc != nullptr && rad_dth_dt != nullptr && k > 0 && k + 1 < nz) {
                const float qc_cell = fmaxf(0.0f, qc[idx_k]);
                const float rad_cool = fmaxf(0.0f, -rad_dth_dt[idx_k]);
                if (qc_cell > 1.0e-5f && rad_cool > 0.0f) {
                    // Lock et al. (2000) / Kohler et al. (2011): cloud-top LW radiative cooling drives top-down TKE
                    const float f_rad_cld = fminf(1.0f, (qc_cell - 1.0e-5f) / 4.0e-5f);
                    p_rad_cell = fminf(
                        0.02f,
                        0.25f * f_rad_cld * (GRAVITY_F / fmaxf(thk, 150.0f)) * rad_cool * fminf(dzk, 250.0f)
                    );
                }
            }
            const float prod_pos = fminf(2.0f, fmaxf(0.0f, p_shear) + fmaxf(0.0f, p_buoy) + w_casc_cell + p_rad_cell);
            const float sink_buoy = fmaxf(0.0f, -p_buoy);
            // Dissipation l_eps = c_0^2 * l_m (de Rooy et al. 2022 Eq. 27, c_0 = 3.75)
            const float l_eps = C0_SQ_HARATU * lm_cell;
            const double impl_sink_rate = static_cast<double>(sqrtf(e_cur) / l_eps + sink_buoy / e_cur);

            double sfc_anchor_g = 0.0, sfc_anchor_rhs = 0.0;
            if (k == 0) {
                const float e_sfc = fminf(25.0f, fmaxf(1.0e-3f, C0_HARATU * ustar_v * ustar_v + 0.2f * wstar * wstar));
                const float z0_agl = fmaxf(2.0f, z_0 - hs);
                sfc_anchor_g = static_cast<double>(rhok * fmaxf(km_up_e, 0.05f) / z0_agl);
                sfc_anchor_rhs = sfc_anchor_g * static_cast<double>(e_sfc);
            }

            const double b_e = mass_k / dt_s + mass_k * impl_sink_rate + sfc_anchor_g - a_e - c_e;
            const double rhs_e = (mass_k / dt_s) * static_cast<double>(e_cur) + mass_k * static_cast<double>(prod_pos) + sfc_anchor_rhs;
            const double denom_e = b_e - a_e * c_prev_e;
            c_prev_e = (k + 1 < nz) ? (c_e / denom_e) : 0.0;
            const double d_prev_e = (k > 0) ? tri_d[static_cast<size_t>(k - 1) * n2 + col] : 0.0;
            tri_c[idx_k] = c_prev_e;
            tri_d[idx_k] = (rhs_e - a_e * d_prev_e) / denom_e;

            km_dn_e = km_up_e; kh_dn_e = kh_up_e; lm_dn_e = lm_up_e;
            s2_dn_e = s2_up_e; n2_dn_e = n2_up_e;
            rho_dn_e = rho_up_e; dz_dn_e = dz_up_e; wcasc_dn_e = wcasc_up_e;
        }

        zk = zkp; dzk = dzkp; thbk = thbkp; pibk = pibkp;
        thk = thkp; pik = pikp; tk = tkp; pk = pkp; rhok = rhokp;
        uk_cur = uk_nxt; vk_cur = vk_nxt;
    }

    if (use_haratu) {
        double e_nxt = tri_d[static_cast<size_t>(nz - 1) * n2 + col];
        tke[static_cast<size_t>(nz - 1) * n2 + col] = static_cast<float>(fmin(50.0, fmax(1.0e-4, e_nxt)));
        for (int32_t k = nz - 2; k >= 0; --k) {
            const size_t idx = static_cast<size_t>(k) * n2 + col;
            e_nxt = tri_d[idx] - tri_c[idx] * e_nxt;
            tke[idx] = static_cast<float>(fmin(50.0, fmax(1.0e-4, e_nxt)));
        }
        // Refresh K_h[0..nz-2] using the newly advanced prognostic TKE^{n+1}
        float z_a = z_0, dz_a = dz_0, thb_a = thb0, pib_a = pib0, th_a_l = th0, pi_a_l = pi0, t_a_l = t0, p_a_l = p0, rho_a_l = rho0;
        for (int32_t k = 0; k < nz - 1; ++k) {
            const size_t idx_k = static_cast<size_t>(k) * n2 + col;
            const size_t idx_kp = static_cast<size_t>(k + 1) * n2 + col;
            float z_b, dz_b, thb_b, pib_b, th_b, pi_b, t_b, p_b, rho_b;
            eval_cell_thermo(cfg, g, k + 1, col, hs, pi_sfc_f, thp, pip, qv, nullptr, nullptr, nullptr, nullptr, nullptr,
                             z_b, dz_b, thb_b, pib_b, th_b, pi_b, t_b, p_b, rho_b);
            const float z_if = (g.zeta_w_f[k + 1] + g.b_w_f[k + 1] * hs) - hs;
            const float dz_mid = fmaxf(1.0f, z_b - z_a);
            const float qvk = (cfg.has_moist && qv) ? fmaxf(0.0f, qv[idx_k]) : 0.0f;
            const float qvkp = (cfg.has_moist && qv) ? fmaxf(0.0f, qv[idx_kp]) : 0.0f;
            const float qck = (cfg.has_moist && qc) ? fmaxf(0.0f, qc[idx_k]) : 0.0f;
            const float qckp = (cfg.has_moist && qc) ? fmaxf(0.0f, qc[idx_kp]) : 0.0f;
            const float n2_if = eval_moist_n2_if(th_a_l, th_b, t_a_l, t_b, p_a_l, p_b, qvk, qvkp, qck, qckp, dz_mid);
            const float e_if = 0.5f * (tke[idx_k] + tke[idx_kp]);
            float lm_t, lh_t, km_t, kh_t;
            eval_haratu_lengths_k(z_if, hpbl, 0.5f * (p_a_l + p_b), e_if, n2_if, wtv0, ustar_v, wstar,
                                  lm_t, lh_t, km_t, kh_t);
            kh_scratch[idx_k] = kh_t;
            z_a = z_b; dz_a = dz_b; thb_a = thb_b; pib_a = pib_b;
            th_a_l = th_b; pi_a_l = pi_b; t_a_l = t_b; p_a_l = p_b; rho_a_l = rho_b;
        }
    }

    // 3. Implicit double Thomas vertical solver for [thp, qv, qc, qi] with sliding column thermo
    const float gamma_th = (wtv0 > 0.0f) ? fminf(5.0e-3f, 6.8f * wth0 / fmaxf(wscale * hpbl, 1.0f)) : 0.0f;
    const float gamma_qv = (wtv0 > 0.0f && lhf_v > 0.0f) ? fminf(2.0e-6f, 6.8f * wq0 / fmaxf(wscale * hpbl, 1.0f)) : 0.0f;

    for (int sp = 0; sp < 4; ++sp) {
        if (sp > 0 && (!cfg.has_moist || !qv)) break;
        float* fptr = (sp == 0) ? thp : ((sp == 1) ? qv : ((sp == 2) ? qc : qi));
        if (!fptr) continue;

        double c_prev = 0.0;
        float z_km = 0.0f, thb_km = 0.0f, rho_km = 0.0f;
        float z_c = z_0, dz_c = dz_0, thb_c = thb0, pib_c, th_c, pi_c, t_c, p_c, rho_c = rho0;
        eval_cell_thermo(cfg, g, 0, col, hs, pi_sfc_f, thp, pip, qv, nullptr, nullptr, nullptr, nullptr, nullptr,
                         z_c, dz_c, thb_c, pib_c, th_c, pi_c, t_c, p_c, rho_c);

        for (int32_t k = 0; k < nz; ++k) {
            const size_t idx = static_cast<size_t>(k) * n2 + col;
            float z_kp = z_c, dz_kp = dz_c, thb_kp = thb_c, pib_kp, th_kp, pi_kp, t_kp, p_kp, rho_kp = rho_c;
            if (k + 1 < nz) {
                eval_cell_thermo(cfg, g, k + 1, col, hs, pi_sfc_f, thp, pip, qv, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 z_kp, dz_kp, thb_kp, pib_kp, th_kp, pi_kp, t_kp, p_kp, rho_kp);
            }

            const double mass_k = static_cast<double>(rho_c * dz_c);
            double a_diag = 0.0, c_diag = 0.0;
            double explicit_src = 0.0;

            if (k > 0) {
                const size_t idx_km = static_cast<size_t>(k - 1) * n2 + col;
                const float dz_dn = fmaxf(1.0f, z_c - z_km);
                const float rho_dn = 0.5f * (rho_km + rho_c);
                const float kh_dn = kh_scratch[idx_km];
                const float mu_dn = mu_scratch[idx_km];
                const double g_dn = static_cast<double>(rho_dn * kh_dn / dz_dn);
                a_diag = -g_dn;

                const float z_if_dn = (g.zeta_w_f[k] + g.b_w_f[k] * hs) - hs;
                if (z_if_dn < hpbl) {
                    const float gg = (sp == 0) ? gamma_th : ((sp == 1) ? gamma_qv : 0.0f);
                    explicit_src += static_cast<double>(rho_dn * kh_dn * gg);
                }
                if (sp == 0) {
                    explicit_src -= static_cast<double>(rho_dn * kh_dn * (thb_c - thb_km) / dz_dn);
                }
                if (mu_dn > 0.0f && (sp == 0 || sp == 1)) {
                    const double env0 = static_cast<double>(fptr[col]) + ((sp == 0) ? static_cast<double>(thb0) : 0.0);
                    const double envk = static_cast<double>(fptr[idx]) + ((sp == 0) ? static_cast<double>(thb_c) : 0.0);
                    explicit_src += static_cast<double>(mu_dn) * 0.5 * (env0 - envk);
                }
            } else {
                if (sp == 0) {
                    explicit_src += static_cast<double>(shf_v / (CP_D_F * pi0));
                } else if (sp == 1) {
                    explicit_src += static_cast<double>(lhf_v / LV0_F);
                }
            }

            if (k + 1 < nz) {
                const float dz_up = fmaxf(1.0f, z_kp - z_c);
                const float rho_up = 0.5f * (rho_c + rho_kp);
                const float kh_up = kh_scratch[idx];
                const float mu_up = mu_scratch[idx];
                const double g_up = static_cast<double>(rho_up * kh_up / dz_up);
                c_diag = -g_up;

                const float z_if_up = (g.zeta_w_f[k + 1] + g.b_w_f[k + 1] * hs) - hs;
                if (z_if_up < hpbl) {
                    const float gg = (sp == 0) ? gamma_th : ((sp == 1) ? gamma_qv : 0.0f);
                    explicit_src -= static_cast<double>(rho_up * kh_up * gg);
                }
                if (sp == 0) {
                    explicit_src += static_cast<double>(rho_up * kh_up * (thb_kp - thb_c) / dz_up);
                }
                if (mu_up > 0.0f && (sp == 0 || sp == 1)) {
                    const double env0 = static_cast<double>(fptr[col]) + ((sp == 0) ? static_cast<double>(thb0) : 0.0);
                    const double envkp = static_cast<double>(fptr[static_cast<size_t>(k + 1) * n2 + col])
                                       + ((sp == 0) ? static_cast<double>(thb_kp) : 0.0);
                    explicit_src -= static_cast<double>(mu_up) * 0.5 * (env0 - envkp);
                }
            }

            const double b_diag = mass_k / dt_s - a_diag - c_diag;
            const double rhs = (mass_k / dt_s) * static_cast<double>(fptr[idx]) + explicit_src;
            const double denom = b_diag - a_diag * c_prev;
            c_prev = (k + 1 < nz) ? (c_diag / denom) : 0.0;
            const double d_prev = (k > 0) ? tri_d[static_cast<size_t>(k - 1) * n2 + col] : 0.0;
            tri_c[idx] = c_prev;
            tri_d[idx] = (rhs - a_diag * d_prev) / denom;

            z_km = z_c; thb_km = thb_c; rho_km = rho_c;
            z_c = z_kp; dz_c = dz_kp; thb_c = thb_kp; rho_c = rho_kp;
        }

        double x_nxt = 0.0;
        for (int32_t k = nz - 1; k >= 0; --k) {
            const size_t idx = static_cast<size_t>(k) * n2 + col;
            const float old_val = fptr[idx];
            x_nxt = (k == nz - 1) ? tri_d[idx] : (tri_d[idx] - tri_c[idx] * x_nxt);
            const float new_val = static_cast<float>((sp > 0) ? fmax(0.0, x_nxt) : x_nxt);
            fptr[idx] = new_val;

            const float z_k = g.zeta_s_f[k] + g.b_s_f[k] * hs;
            float thb_k = 0.0f, pib_k = 0.0f;
            eval_theta_pi_bar_f32(z_k, th0_f, pi_sfc_f, nref_f, thb_k, pib_k);
            if (sp == 0) {
                const float th_old = fmaxf(50.0f, thb_k + old_val);
                const float th_new = fmaxf(50.0f, thb_k + new_val);
                update_pip_diabatic_const_rho(pib_k, th_old, th_new, pip ? &pip[idx] : nullptr);
            } else if (cfg.has_moist) {
                const float qv_cur = qv ? fmaxf(0.0f, qv[idx]) : 0.0f;
                const float qh_cur = (qc ? fmaxf(0.0f, qc[idx]) : 0.0f)
                                   + (qr ? fmaxf(0.0f, qr[idx]) : 0.0f)
                                   + (qi ? fmaxf(0.0f, qi[idx]) : 0.0f)
                                   + (qs ? fmaxf(0.0f, qs[idx]) : 0.0f)
                                   + (qg ? fmaxf(0.0f, qg[idx]) : 0.0f);
                const float vf_new = fmaxf(0.5f, 1.0f + EPS_V_F * qv_cur - qh_cur);
                const float d_q = new_val - old_val;
                const float vf_old = fmaxf(0.5f, (sp == 1) ? (vf_new - EPS_V_F * d_q) : (vf_new + d_q));
                const double dm_rel = (sp == 1 && k == 0)
                    ? fmax(-0.02, fmin(0.02, (static_cast<double>(lhf_v) / LV0) * dt_s / fmax(1.0, static_cast<double>(rho0 * dz_0))))
                    : 0.0;
                update_pip_diabatic_const_rho(pib_k, vf_old, vf_new, pip ? &pip[idx] : nullptr, dm_rel);
            }
        }
    }

    // 4. For HARATU mode, overwrite kh_scratch with exact K_m = l_m * sqrt(TKE) for momentum kernels
    if (use_haratu) {
        float z_a = z_0, dz_a = dz_0, thb_a = thb0, pib_a = pib0, th_a_l = th0, pi_a_l = pi0, t_a_l = t0, p_a_l = p0, rho_a_l = rho0;
        eval_cell_thermo(cfg, g, 0, col, hs, pi_sfc_f, thp, pip, qv, nullptr, nullptr, nullptr, nullptr, nullptr,
                         z_a, dz_a, thb_a, pib_a, th_a_l, pi_a_l, t_a_l, p_a_l, rho_a_l);
        for (int32_t k = 0; k < nz - 1; ++k) {
            const size_t idx_k = static_cast<size_t>(k) * n2 + col;
            const size_t idx_kp = static_cast<size_t>(k + 1) * n2 + col;
            float z_b, dz_b, thb_b, pib_b, th_b, pi_b, t_b, p_b, rho_b;
            eval_cell_thermo(cfg, g, k + 1, col, hs, pi_sfc_f, thp, pip, qv, nullptr, nullptr, nullptr, nullptr, nullptr,
                             z_b, dz_b, thb_b, pib_b, th_b, pi_b, t_b, p_b, rho_b);
            const float z_if = (g.zeta_w_f[k + 1] + g.b_w_f[k + 1] * hs) - hs;
            const float dz_mid = fmaxf(1.0f, z_b - z_a);
            const float qvk = (cfg.has_moist && qv) ? fmaxf(0.0f, qv[idx_k]) : 0.0f;
            const float qvkp = (cfg.has_moist && qv) ? fmaxf(0.0f, qv[idx_kp]) : 0.0f;
            const float qck = (cfg.has_moist && qc) ? fmaxf(0.0f, qc[idx_k]) : 0.0f;
            const float qckp = (cfg.has_moist && qc) ? fmaxf(0.0f, qc[idx_kp]) : 0.0f;
            const float n2_if = eval_moist_n2_if(th_a_l, th_b, t_a_l, t_b, p_a_l, p_b, qvk, qvkp, qck, qckp, dz_mid);
            const float e_if = 0.5f * (tke[idx_k] + tke[idx_kp]);
            float lm_t, lh_t, km_t, kh_t;
            eval_haratu_lengths_k(z_if, hpbl, 0.5f * (p_a_l + p_b), e_if, n2_if, wtv0, ustar_v, wstar,
                                  lm_t, lh_t, km_t, kh_t);
            kh_scratch[idx_k] = km_t;
            z_a = z_b; dz_a = dz_b; thb_a = thb_b; pib_a = pib_b;
            th_a_l = th_b; pi_a_l = pi_b; t_a_l = t_b; p_a_l = p_b; rho_a_l = rho_b;
        }
    }
}

__device__ inline float eval_km_face(
    const float* kh_scratch, int32_t k_iface, size_t n2, size_t col_a, size_t col_b, float pr_m
) {
    const float kh_if = kh_scratch
        ? 0.5f * (kh_scratch[static_cast<size_t>(k_iface) * n2 + col_a]
                + kh_scratch[static_cast<size_t>(k_iface) * n2 + col_b])
        : 0.02f;
    return fminf(1000.0f, fmaxf(0.02f, kh_if * pr_m));
}

__global__ void nh_pbl_momentum_u_kernel(
    NhGridConfig cfg,
    DeviceStaticGrid g,
    double dt_s,
    int32_t pass_edge,
    int32_t km_is_direct,
    const float* pblh, const float* ustar, const float* sfc_drag_coeff,
    const float* shf, const float* kh_scratch,
    float* u, double* tri_c, double* tri_d
) {
    const int32_t i = pass_edge ? cfg.nx : (blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t j = blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= cfg.ny || i > cfg.nx) return;
    if (!pass_edge && i >= cfg.nx) return;
    if (cfg.bc_x == 0 && (i == 0 || i == cfg.nx)) return;

    (void)pblh;
    (void)ustar;
    const int32_t nz = cfg.nz;
    const int32_t nx_u = cfg.nx + 1;
    const size_t n2 = static_cast<size_t>(cfg.ny) * cfg.nx;
    const size_t tri_col = static_cast<size_t>(j) * cfg.nx + (pass_edge ? 0 : i);

    const int32_t i_l = (cfg.bc_x == 1) ? wrap_idx(i - 1, cfg.nx) : ((i - 1 < 0) ? 0 : i - 1);
    const int32_t i_r = (cfg.bc_x == 1) ? wrap_idx(i, cfg.nx) : ((i >= cfg.nx) ? cfg.nx - 1 : i);
    const size_t col_l = static_cast<size_t>(j) * cfg.nx + i_l;
    const size_t col_r = static_cast<size_t>(j) * cfg.nx + i_r;

    const float pi_sfc_f = powf(static_cast<float>(cfg.p_sfc_pa) / P0_PA_F, KAPPA_F);
    const float th0_f = static_cast<float>(cfg.theta_sfc_k);
    const float nref_f = static_cast<float>(cfg.n_ref_s);
    const float hs = 0.5f * (g.hs_f[col_l] + g.hs_f[col_r]);
    const float shf_face = shf ? 0.5f * (shf[col_l] + shf[col_r]) : 0.0f;
    const float pr_m = (km_is_direct != 0) ? 1.0f : ((shf_face < 0.0f) ? 1.5f : 1.0f);
    const float c_drag = sfc_drag_coeff ? 0.5f * (sfc_drag_coeff[col_l] + sfc_drag_coeff[col_r]) : 0.0f;

    float z_km = 0.0f, rhob_km = 0.0f;
    float z_c = g.zeta_s_f[0] + g.b_s_f[0] * hs;
    float rhob_c = eval_rho_bar_f32(z_c, th0_f, pi_sfc_f, nref_f);

    double c_prev = 0.0;
    for (int32_t k = 0; k < nz; ++k) {
        const size_t u_idx = static_cast<size_t>(k) * cfg.ny * nx_u + static_cast<size_t>(j) * nx_u + i;
        const size_t t_idx = static_cast<size_t>(k) * n2 + tri_col;
        const float dz_k = fmaxf(1.0f, (1.0f + g.db_s_f[k] * hs) * g.dzeta_f[k]);
        const double mass_k = static_cast<double>(rhob_c * dz_k);

        double a_d = 0.0, c_d = 0.0, sfc_impl = 0.0;
        if (k == 0) {
            sfc_impl = static_cast<double>(c_drag);
        } else {
            const float km = eval_km_face(kh_scratch, k - 1, n2, col_l, col_r, pr_m);
            a_d = -static_cast<double>((0.5f * (rhob_km + rhob_c)) * km / fmaxf(1.0f, z_c - z_km));
        }

        float z_kp = z_c, rhob_kp = rhob_c;
        if (k + 1 < nz) {
            z_kp = g.zeta_s_f[k + 1] + g.b_s_f[k + 1] * hs;
            rhob_kp = eval_rho_bar_f32(z_kp, th0_f, pi_sfc_f, nref_f);
            const float km = eval_km_face(kh_scratch, k, n2, col_l, col_r, pr_m);
            c_d = -static_cast<double>((0.5f * (rhob_c + rhob_kp)) * km / fmaxf(1.0f, z_kp - z_c));
        }
        const double b_d = mass_k / dt_s + sfc_impl - a_d - c_d;
        const double rhs = (mass_k / dt_s) * static_cast<double>(u[u_idx]);
        const double denom = b_d - a_d * c_prev;
        c_prev = (k + 1 < nz) ? (c_d / denom) : 0.0;
        const double d_prev = (k > 0) ? tri_d[static_cast<size_t>(k - 1) * n2 + tri_col] : 0.0;
        tri_c[t_idx] = c_prev;
        tri_d[t_idx] = (rhs - a_d * d_prev) / denom;

        z_km = z_c; rhob_km = rhob_c;
        z_c = z_kp; rhob_c = rhob_kp;
    }

    double x_nxt = tri_d[static_cast<size_t>(nz - 1) * n2 + tri_col];
    u[static_cast<size_t>(nz - 1) * cfg.ny * nx_u + static_cast<size_t>(j) * nx_u + i] = static_cast<float>(x_nxt);
    for (int32_t k = nz - 2; k >= 0; --k) {
        const size_t t_idx = static_cast<size_t>(k) * n2 + tri_col;
        x_nxt = tri_d[t_idx] - tri_c[t_idx] * x_nxt;
        u[static_cast<size_t>(k) * cfg.ny * nx_u + static_cast<size_t>(j) * nx_u + i] = static_cast<float>(x_nxt);
    }
}

__global__ void nh_pbl_momentum_v_kernel(
    NhGridConfig cfg,
    DeviceStaticGrid g,
    double dt_s,
    int32_t pass_edge,
    int32_t km_is_direct,
    const float* pblh, const float* ustar, const float* sfc_drag_coeff,
    const float* shf, const float* kh_scratch,
    float* v, double* tri_c, double* tri_d
) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t j = pass_edge ? cfg.ny : (blockIdx.y * blockDim.y + threadIdx.y);
    if (i >= cfg.nx || j > cfg.ny) return;
    if (!pass_edge && j >= cfg.ny) return;
    if (cfg.bc_y == 0 && (j == 0 || j == cfg.ny)) return;

    (void)pblh;
    (void)ustar;
    const int32_t nz = cfg.nz;
    const int32_t ny_v = cfg.ny + 1;
    const size_t n2 = static_cast<size_t>(cfg.ny) * cfg.nx;
    const size_t tri_col = static_cast<size_t>(pass_edge ? 0 : j) * cfg.nx + i;

    const int32_t j_s = (cfg.bc_y == 1) ? wrap_idx(j - 1, cfg.ny) : ((j - 1 < 0) ? 0 : j - 1);
    const int32_t j_n = (cfg.bc_y == 1) ? wrap_idx(j, cfg.ny) : ((j >= cfg.ny) ? cfg.ny - 1 : j);
    const size_t col_s = static_cast<size_t>(j_s) * cfg.nx + i;
    const size_t col_n = static_cast<size_t>(j_n) * cfg.nx + i;

    const float pi_sfc_f = powf(static_cast<float>(cfg.p_sfc_pa) / P0_PA_F, KAPPA_F);
    const float th0_f = static_cast<float>(cfg.theta_sfc_k);
    const float nref_f = static_cast<float>(cfg.n_ref_s);
    const float hs = 0.5f * (g.hs_f[col_s] + g.hs_f[col_n]);
    const float shf_face = shf ? 0.5f * (shf[col_s] + shf[col_n]) : 0.0f;
    const float pr_m = (km_is_direct != 0) ? 1.0f : ((shf_face < 0.0f) ? 1.5f : 1.0f);
    const float c_drag = sfc_drag_coeff ? 0.5f * (sfc_drag_coeff[col_s] + sfc_drag_coeff[col_n]) : 0.0f;

    float z_km = 0.0f, rhob_km = 0.0f;
    float z_c = g.zeta_s_f[0] + g.b_s_f[0] * hs;
    float rhob_c = eval_rho_bar_f32(z_c, th0_f, pi_sfc_f, nref_f);

    double c_prev = 0.0;
    for (int32_t k = 0; k < nz; ++k) {
        const size_t v_idx = static_cast<size_t>(k) * ny_v * cfg.nx + static_cast<size_t>(j) * cfg.nx + i;
        const size_t t_idx = static_cast<size_t>(k) * n2 + tri_col;
        const float dz_k = fmaxf(1.0f, (1.0f + g.db_s_f[k] * hs) * g.dzeta_f[k]);
        const double mass_k = static_cast<double>(rhob_c * dz_k);

        double a_d = 0.0, c_d = 0.0, sfc_impl = 0.0;
        if (k == 0) {
            sfc_impl = static_cast<double>(c_drag);
        } else {
            const float km = eval_km_face(kh_scratch, k - 1, n2, col_s, col_n, pr_m);
            a_d = -static_cast<double>((0.5f * (rhob_km + rhob_c)) * km / fmaxf(1.0f, z_c - z_km));
        }

        float z_kp = z_c, rhob_kp = rhob_c;
        if (k + 1 < nz) {
            z_kp = g.zeta_s_f[k + 1] + g.b_s_f[k + 1] * hs;
            rhob_kp = eval_rho_bar_f32(z_kp, th0_f, pi_sfc_f, nref_f);
            const float km = eval_km_face(kh_scratch, k, n2, col_s, col_n, pr_m);
            c_d = -static_cast<double>((0.5f * (rhob_c + rhob_kp)) * km / fmaxf(1.0f, z_kp - z_c));
        }
        const double b_d = mass_k / dt_s + sfc_impl - a_d - c_d;
        const double rhs = (mass_k / dt_s) * static_cast<double>(v[v_idx]);
        const double denom = b_d - a_d * c_prev;
        c_prev = (k + 1 < nz) ? (c_d / denom) : 0.0;
        const double d_prev = (k > 0) ? tri_d[static_cast<size_t>(k - 1) * n2 + tri_col] : 0.0;
        tri_c[t_idx] = c_prev;
        tri_d[t_idx] = (rhs - a_d * d_prev) / denom;

        z_km = z_c; rhob_km = rhob_c;
        z_c = z_kp; rhob_c = rhob_kp;
    }

    double x_nxt = tri_d[static_cast<size_t>(nz - 1) * n2 + tri_col];
    v[static_cast<size_t>(nz - 1) * ny_v * cfg.nx + static_cast<size_t>(j) * cfg.nx + i] = static_cast<float>(x_nxt);
    for (int32_t k = nz - 2; k >= 0; --k) {
        const size_t t_idx = static_cast<size_t>(k) * n2 + tri_col;
        x_nxt = tri_d[t_idx] - tri_c[t_idx] * x_nxt;
        v[static_cast<size_t>(k) * ny_v * cfg.nx + static_cast<size_t>(j) * cfg.nx + i] = static_cast<float>(x_nxt);
    }
}

// ===========================================================================
// PILLAR 1 (6-Class Mixed-Phase Microphysics + SLW + ICON compute_sink + Fallout)
// ===========================================================================

__device__ inline float mp_fall_speed(int sp_idx, float rho, float t_k, float q, float n_drop_m3 = 1.0e8f, float n0_rain = 8.0e6f) {
    // sp_idx: 1=cloud (HARMONIE Stokes), 2=rain (variable N0r in ICE-T), 3=ice, 4=snow, 5=graupel
    if (q <= 1e-12f) return 0.0f;
    const float rho_corr = sqrtf(1.225f / fmaxf(rho, 0.05f));
    const float rq = rho * q;
    if (rq <= 1e-18f) return 0.0f;
    if (sp_idx == 1) {
        const float nc = fmaxf(n_drop_m3, 2.0e7f);
        const float rv = cbrtf((3.0f * rq) / (4.0f * PI_CONST_F * 1000.0f * nc));
        return fminf(0.15f, 1.35f * 1.19e8f * rv * rv * rho_corr);
    }
    if (sp_idx == 2) {
        const float lam_r = powf(PI_CONST_F * 1000.0f * fmaxf(n0_rain, 1.0e5f) / rq, 0.25f);
        return fminf(12.0f, 2502.8f * rho_corr * powf(lam_r, -0.8f));
    }
    if (sp_idx == 3) {
        return fminf(1.2f, 0.32f * rho_corr * powf(fmaxf(q, 1e-9f), 0.16f));
    }
    if (sp_idx == 4) {
        const float n0s = fminf(2.0e8f, 2.0e6f * expf(0.12f * fmaxf(0.0f, T_FREEZE_F - t_k)));
        const float lam_s = powf(PI_CONST_F * 100.0f * n0s / rq, 0.25f);
        return fminf(3.0f, 23.59f * rho_corr * powf(lam_s, -0.41f));
    }
    const float lam_g = powf(PI_CONST_F * 500.0f * 4.0e6f / rq, 0.25f);
    return fminf(16.0f, 981.1f * rho_corr * powf(lam_g, -0.8f));
}

__global__ void nh_microphysics_kernel(
    NhGridConfig cfg,
    NhPhysicsConfig pcfg,
    DeviceStaticGrid g,
    double dt_s,
    const float* lsm,
    const float* ustar,
    const float* z0m_base,
    const float* w,
    float* thp, float* pip,
    float* qv, float* qc, float* qr, float* qi, float* qs, float* qg,
    double* rain_acc, double* snow_acc, double* graupel_acc,
    double* lightning_acc,
    float* precip_liq_rate, float* precip_ice_rate,
    float* dz_scratch, double* tri_mass, double* tri_mair, float* tk_scratch
) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t j = blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= cfg.ny || i >= cfg.nx) return;

    const int32_t nz = cfg.nz;
    const size_t n2 = static_cast<size_t>(cfg.ny) * cfg.nx;
    const size_t n_s = static_cast<size_t>(nz) * n2;
    const size_t col = static_cast<size_t>(j) * cfg.nx + i;
    const float dt_f = static_cast<float>(dt_s);
    const float pi_sfc_f = powf(static_cast<float>(cfg.p_sfc_pa) / P0_PA_F, KAPPA_F);
    const float th0_f = static_cast<float>(cfg.theta_sfc_k);
    const float nref_f = static_cast<float>(cfg.n_ref_s);
    const float hs = g.hs_f[col];
    float* mair_f = reinterpret_cast<float*>(tri_mair);
    float* rho_f = mair_f + n_s;
    const float lsm_v = lsm ? lsm[col] : 1.0f;
    const float n_drop = static_cast<float>((lsm_v >= 0.5f) ? pcfg.cloud_num_land : pcfg.cloud_num_sea);
    float v_dep_fog_k0 = 0.0f;
    if (lsm_v >= 0.5f) {
        const float us_loc = ustar ? fmaxf(0.0f, ustar[col]) : 0.15f;
        const float z0_loc = z0m_base ? fminf(1.0f, fmaxf(0.01f, z0m_base[col])) : 0.20f;
        // Pure turbulent canopy impaction (Katata 2014) gated on turbulent shear u* > 0.10 m/s
        // so calm radiation fog is not double-drained alongside Stokes settling in mp_fall_speed(1).
        const float f_imp_turb = fminf(1.0f, fmaxf(0.0f, (us_loc - 0.10f) / 0.10f));
        v_dep_fog_k0 = fminf(0.030f, 0.035f * us_loc * f_imp_turb * (0.25f + z0_loc));
    }
    constexpr float T_HOM = 236.15f; // -37C homogeneous freezing threshold (SLW preserved for T > 236.15 K!)

    // Phase-pair latent heat table [src][dst] in J/kg: 0=v, 1=c, 2=r, 3=i, 4=s, 5=g
    const float lat_heat[6][6] = {
        { 0.0f,  LV0_F,  LV0_F,  LS0_F,  LS0_F,  LS0_F},
        {-LV0_F,  0.0f,   0.0f,  LF0_F,  LF0_F,  LF0_F},
        {-LV0_F,  0.0f,   0.0f,  LF0_F,  LF0_F,  LF0_F},
        {-LS0_F, -LF0_F, -LF0_F,  0.0f,   0.0f,   0.0f},
        {-LS0_F, -LF0_F, -LF0_F,  0.0f,   0.0f,   0.0f},
        {-LS0_F, -LF0_F, -LF0_F,  0.0f,   0.0f,   0.0f}
    };

    double phi_chg_col = 0.0;

    // Pass 1: In-situ Thermodynamics + Saturation Adjustment + Transitions
    for (int32_t k = 0; k < nz; ++k) {
        const size_t idx = static_cast<size_t>(k) * n2 + col;
        float z_k, dz_k, thb, pib, th_k, pi_k, t_k, p_k, rho;
        eval_cell_thermo(cfg, g, k, col, hs, pi_sfc_f, thp, pip, qv, qc, qr, qi, qs, qg,
                         z_k, dz_k, thb, pib, th_k, pi_k, t_k, p_k, rho);
        const float rhob_r = eval_rho_bar_f32(z_k, th0_f, pi_sfc_f, nref_f);
        dz_scratch[idx] = dz_k;
        mair_f[idx] = rhob_r * dz_k;

        float q[6] = {
            fmaxf(0.0f, qv[idx]),
            fmaxf(0.0f, qc[idx]),
            fmaxf(0.0f, qr[idx]),
            fmaxf(0.0f, qi[idx]),
            fmaxf(0.0f, qs[idx]),
            fmaxf(0.0f, qg[idx])
        };
        const float thv_old = th_k * fmaxf(0.5f, 1.0f + EPS_V_F * q[0] - (q[1] + q[2] + q[3] + q[4] + q[5]));

        // 1a. Fast melting (>0C) & homogeneous freezing (<-37C); SLW preserved for -37C..0C!
        if (t_k > T_FREEZE_F && q[3] > 0.0f) {
            const float dm = fminf(q[3], CP_D_F * (t_k - T_FREEZE_F) / LF0_F);
            q[3] -= dm; q[1] += dm; t_k -= dm * LF0_F / CP_D_F;
        }
        if (t_k <= T_HOM && q[1] > 0.0f) {
            q[3] += q[1]; t_k += q[1] * LF0_F / CP_D_F; q[1] = 0.0f;
        }

        // 1b. Fast condensation/evaporation saturation adjustment (2-iter Newton)
        const bool liq_phase = (t_k > T_HOM);
        const float l_sat = liq_phase ? LV0_F : LS0_F;
        for (int it = 0; it < 2; ++it) {
            const float qs_val = liq_phase ? qsat_water(t_k, p_k) : qsat_ice(t_k, p_k);
            const float dqs_dt = liq_phase ? dqsat_water_dt(t_k, p_k) : dqsat_ice_dt(t_k, p_k);
            const float dq = (q[0] - qs_val) / (1.0f + (l_sat / CP_D_F) * dqs_dt);
            if (dq > 0.0f) {
                const float c = fminf(dq, q[0]);
                q[0] -= c;
                if (liq_phase) q[1] += c; else q[3] += c;
                t_k += (l_sat / CP_D_F) * c;
            } else if (dq < 0.0f) {
                const float avail = liq_phase ? q[1] : q[3];
                const float e = fminf(-dq, avail);
                q[0] += e;
                if (liq_phase) q[1] -= e; else q[3] -= e;
                t_k -= (l_sat / CP_D_F) * e;
            }
        }

        // 1c. Slow microphysical transfer matrix sx2x[6][6]
        float sx2x[6][6] = {};
        const float rho_corr = sqrtf(1.225f / fmaxf(rho, 0.05f));
        const float k_diff = 1.41e-5f * (273.15f / t_k);

        if (q[1] > 1e-7f) {
            const float l_c = rho * q[1];
            const float l_r = rho * q[2];
            const float n_drop_k = (pcfg.cy46_physics != 0) ? cy46_cdnc_m3(p_k, k, lsm_v) : n_drop;
            const float nc = fmaxf(n_drop_k, 2e7f);
            const float x_c = l_c / nc;
            const float tau = fminf(0.99f, l_r / fmaxf(l_c + l_r, 1e-12f));
            const float tau68 = powf(tau, 0.68f);
            const float omt = 1.0f - tau68;
            const float phi_au = 600.0f * tau68 * omt * omt * omt;
            const float om_tau = 1.0f - tau + 1e-3f;
            const float lx_scale = (6.80769e9f * l_c) * (x_c * 1e9f);
            const float au_sb = (lx_scale * (l_c * x_c))
                              * (1.0f + phi_au / (om_tau * om_tau)) * (1.225f / rho);
            sx2x[1][2] += au_sb / rho;

            // Avoid double-counting autoconversion in Cy46/ICE-T mode (Seifert-Beheng alone uses cy46_cdnc_m3)
            if (pcfg.cy46_physics == 0) {
                constexpr float RC0_CUBE = 9.0e-6f * 9.0e-6f * 9.0e-6f;
                const float qc0 = (4.0f / 3.0f) * PI_CONST_F * RC0_CUBE * 1000.0f * nc / rho;
                if (q[1] > qc0) {
                    const float qck1 = (0.104f * GRAVITY_F * 0.55f * powf(rho, 4.0f / 3.0f)) / (1.71e-5f * cbrtf(nc * 1000.0f));
                    sx2x[1][2] += qck1 * powf(q[1], 7.0f / 3.0f);
                }
            } else {
                // Classical land/sea collision-coalescence autoconversion (Tripoli & Cotton 1980 / ICE-T, r_c0 = 8.0 um):
                // Sea (80 cm^-3): qc0 ~ 0.16 g/kg; Land (200 cm^-3): qc0 ~ 0.36-0.43 g/kg (protects thin radiation fog qc < 0.3 g/kg)
                const float nc_auto = fmaxf(n_drop, 2.0e7f);
                constexpr float RC0_ICET_CUBE = 8.0e-6f * 8.0e-6f * 8.0e-6f;
                const float qc0_icet = (4.0f / 3.0f) * PI_CONST_F * RC0_ICET_CUBE * 1000.0f * nc_auto / rho;
                if (q[1] > qc0_icet) {
                    const float qck1 = (0.104f * GRAVITY_F * 0.55f * powf(rho, 4.0f / 3.0f))
                                     / (1.71e-5f * cbrtf(nc_auto * 1000.0f));
                    const float ramp = fminf(1.0f, (q[1] - qc0_icet) / fmaxf(0.25f * qc0_icet, 1.0e-5f));
                    sx2x[1][2] += qck1 * powf(q[1], 7.0f / 3.0f) * ramp;
                }
            }

            if (q[2] > 1e-8f) {
                const float r_ac = tau / (tau + 5.0e-4f);
                const float r_ac2 = r_ac * r_ac;
                const float phi_ac = r_ac2 * r_ac2;
                sx2x[1][2] += (5.25f * l_c * l_r * phi_ac * rho_corr) / rho;
            }
        }

        if (q[2] > 1e-9f) {
            const float qsw = qsat_water(t_k, p_k);
            if (q[0] < qsw) {
                const float esw = es_water(t_k);
                const float ab = (LV0_F * LV0_F) / (0.024f * R_V_F * t_k * t_k) + (R_V_F * t_k) / (k_diff * (P0_PA_F / p_k) * esw);
                const float l_r = rho * q[2];
                const float vent = 0.78f * sqrtf(l_r) + 0.31f * sqrtf(rho_corr) * powf(l_r, 0.65f);
                sx2x[2][0] += fmaxf(0.0f, 2.0e3f * (1.0f - q[0] / qsw) * vent / (rho * fmaxf(ab, 1e4f)));
            }
        }

        if (t_k < T_FREEZE_F) {
            const float qsi = qsat_ice(t_k, p_k);
            const float dtemp = T_FREEZE_F - t_k;
            const bool use_ice_t = (pcfg.cy46_physics != 0);
            const float t_nuc_thresh = use_ice_t ? (T_FREEZE_F - 10.0f) : (T_FREEZE_F - 6.0f);

            // HARMONIE OCND2 / ICE-T (Engdahl et al. 2020; Gleeson et al. 2024): stricter ice nucleation
            // & reduced INP between -10C and -25C preserves realistic supercooled liquid water (SLW)
            if ((t_k < t_nuc_thresh && q[1] > 1e-6f) || (t_k < T_FREEZE_F - 25.0f && q[0] > qsi)) {
                const float inp_fac = use_ice_t ? fminf(1.0f, fmaxf(0.35f, (dtemp - 10.0f) / 20.0f)) : 1.0f;
                const float ni = fminf(2.5e5f, inp_fac * 5.0f * expf(0.304f * dtemp)) / rho;
                const float qi_tgt = ni * 1.0e-12f;
                if (qi_tgt > q[3]) {
                    sx2x[0][3] += (qi_tgt - q[3]) / dt_f;
                }
            }
            if (q[3] > 1e-11f) {
                const float f_dep = 1.0e-2f * (q[0] - qsi) / fmaxf(qsi, 1e-6f) * powf(q[3], 0.33f);
                if (q[0] > qsi) sx2x[0][3] += fmaxf(0.0f, fminf(f_dep, (q[0] - qsi) / dt_f));
                else sx2x[3][0] += fmaxf(0.0f, fminf(-f_dep, (qsi - q[0]) / dt_f));
            }
            if (q[3] > 1e-6f) {
                const float eff_stick = expf(0.025f * (t_k - T_FREEZE_F));
                if (use_ice_t) {
                    sx2x[3][4] += 1.0e-3f * eff_stick * (q[3] - 1.0e-6f);
                } else {
                    sx2x[3][4] += 1.0e-3f * eff_stick * rho * q[3];
                }
            }
            if (q[4] > 1e-8f) {
                if (q[1] > 1e-6f) {
                    const float e_sc = use_ice_t ? (0.45f * expf(-0.04f * dtemp)) : 1.0f;
                    sx2x[1][4] += 2.2f * e_sc * rho * q[4] * q[1] * rho_corr;
                }
                if (q[3] > 1e-7f) {
                    const float eff_stick_si = expf(0.025f * (t_k - T_FREEZE_F));
                    sx2x[3][4] += 4.0f * eff_stick_si * rho * q[4] * q[3] * rho_corr;
                }
                const float f_sdep = 4.0e-3f * (q[0] - qsi) / fmaxf(qsi, 1e-6f) * powf(rho * q[4], 0.6f);
                if (q[0] > qsi) sx2x[0][4] += fmaxf(0.0f, fminf(f_sdep, (q[0] - qsi) / dt_f));
                else sx2x[4][0] += fmaxf(0.0f, fminf(-f_sdep, (qsi - q[0]) / dt_f));
            }
            const float dep_tot = (sx2x[0][3] + sx2x[0][4]) * dt_f;
            const float dep_max = fmaxf(0.0f, q[0] - qsi);
            if (dep_tot > dep_max && dep_tot > 0.0f) {
                const float dep_scale = dep_max / dep_tot;
                sx2x[0][3] *= dep_scale;
                sx2x[0][4] *= dep_scale;
            }
            if (q[2] > 1e-7f && dtemp > 4.0f) {
                sx2x[2][5] += 0.1f * (expf(0.66f * dtemp) - 1.0f) * (rho * q[2] * q[2]);
                if (q[4] > 1e-6f || q[3] > 1e-6f) {
                    sx2x[2][5] += (use_ice_t ? 2.0f : 4.0f) * rho * q[2] * (q[4] + q[3]);
                }
            }
            // July-Wormit et al. (2025 QJRMS) / ICE-T: avoid overconsumption of SLW by tiny graupel seeds
            const float qg_rime_min = use_ice_t ? 5.0e-6f : 1.0e-8f;
            if (q[5] > qg_rime_min && q[1] > 1e-6f) {
                const float e_gc = use_ice_t ? 0.55f : 1.0f;
                sx2x[1][5] += 5.0f * e_gc * rho * q[5] * q[1] * rho_corr;
            }
            const float qc_sg_thresh = use_ice_t ? 5.0e-4f : 2.0e-4f;
            if (q[4] > 1e-5f && q[1] > qc_sg_thresh) {
                sx2x[4][5] += (use_ice_t ? 5.0e-3f : 1.5e-2f) * q[4] * (rho * q[1]);
            }
        } else {
            const bool use_wb = (pcfg.cy46_physics != 0);
            float dtemp_melt = t_k - T_FREEZE_F;
            if (use_wb) {
                const float qsw_m = qsat_water(t_k, p_k);
                const float dqsw_m = dqsat_water_dt(t_k, p_k);
                const float t_wb = t_k - (LV0_F / CP_D_F) * fmaxf(0.0f, qsw_m - q[0]) / (1.0f + (LV0_F / CP_D_F) * dqsw_m);
                dtemp_melt = fmaxf(0.0f, t_wb - T_FREEZE_F);
            }
            if (dtemp_melt > 0.0f) {
                if (q[4] > 1e-9f) {
                    sx2x[4][2] += 1.2e-3f * dtemp_melt * powf(rho * q[4], 0.65f) / rho;
                }
                if (q[5] > 1e-9f) {
                    sx2x[5][2] += 8.0e-4f * dtemp_melt * powf(rho * q[5], 0.65f) / rho;
                }
            }
        }

        // ICON BSD-3 compute_sink proportional sink limiter (exact mass conservation + q >= 0)
        for (int s = 0; s < 6; ++s) {
            float total_sink = 0.0f;
            for (int d = 0; d < 6; ++d) {
                if (d != s) total_sink += sx2x[s][d] * dt_f;
            }
            if (total_sink > q[s] && total_sink > 0.0f) {
                const float scale = q[s] / total_sink;
                for (int d = 0; d < 6; ++d) {
                    if (d != s) sx2x[s][d] *= scale;
                }
            }
        }

        float dq[6] = {};
        float dh = 0.0f;
        for (int s = 0; s < 6; ++s) {
            for (int d = 0; d < 6; ++d) {
                if (s == d) continue;
                const float flux = sx2x[s][d] * dt_f;
                dq[s] -= flux;
                dq[d] += flux;
                dh += flux * lat_heat[s][d];
            }
        }
        for (int s = 0; s < 6; ++s) {
            q[s] = fmaxf(0.0f, q[s] + dq[s]);
            if (q[s] < 1e-13f) {
                if (s != 0) q[0] += q[s];
                q[s] = 0.0f;
            }
        }
        t_k = fmaxf(140.0f, t_k + dh / CP_D_F);

        const float th_new = fmaxf(50.0f, t_k / pi_k);
        const float thv_new = th_new * fmaxf(0.5f, 1.0f + EPS_V_F * q[0] - (q[1] + q[2] + q[3] + q[4] + q[5]));
        thp[idx] = th_new - thb;
        qv[idx] = q[0];
        qc[idx] = q[1];
        qr[idx] = q[2];
        qi[idx] = q[3];
        qs[idx] = q[4];
        qg[idx] = q[5];
        update_pip_diabatic_const_rho(pib, thv_old, thv_new, pip ? &pip[idx] : nullptr);
        const float pi_fin = fmaxf(1e-4f, pib + (pip ? pip[idx] : 0.0f));
        const float t_fin = th_new * pi_fin;
        const float p_fin = P0_PA_F * powf(pi_fin, 1.0f / KAPPA_F);
        rho_f[idx] = fmaxf(1e-5f, p_fin / (R_D_F * fmaxf(140.0f, t_fin)));
        tk_scratch[idx] = t_fin;

        if (lightning_acc && w && t_k <= 268.15f && t_k >= 243.15f) {
            const float w_c = 0.5f * (w[static_cast<size_t>(k) * n2 + col] + w[static_cast<size_t>(k + 1) * n2 + col]);
            if (w_c > 0.5f && (q[5] > 1.0e-5f || (q[1] > 5.0e-5f && (q[3] + q[4]) > 1.0e-4f))) {
                const float q_chg = q[5] + 0.15f * (q[3] + q[4]);
                phi_chg_col += static_cast<double>(w_c - 0.5f) * static_cast<double>(rho)
                             * static_cast<double>(q_chg) * static_cast<double>(dz_k);
            }
        }
    }

    // Pass 2: Subcycled Conservative Float64 Budget Column Fallout (qc, qr, qi, qs, qg)
    // Variable rain intercept N0r for ICE-T (warm coalescence -> smaller drops 1.2e7, melted ice/snow -> larger drops 2.5e6)
    bool has_cold_ice_col = false;
    if (pcfg.cy46_physics != 0) {
        for (int32_t k = 0; k < nz; ++k) {
            const size_t idx = static_cast<size_t>(k) * n2 + col;
            if (qs[idx] > 1e-5f || qg[idx] > 1e-5f) {
                has_cold_ice_col = true;
                break;
            }
        }
    }
    const float n0_rain_col = (pcfg.cy46_physics != 0) ? (has_cold_ice_col ? 2.5e6f : 1.2e7f) : 8.0e6f;

    float* fall_ptrs[5] = {qc, qr, qi, qs, qg};
    const int fall_ids[5] = {1, 2, 3, 4, 5};
    double acc_col[5] = {0.0, 0.0, 0.0, 0.0, 0.0};

    for (int f = 0; f < 5; ++f) {
        float* qf = fall_ptrs[f];
        const int sp_id = fall_ids[f];
        float max_cfl = 0.0f;
        bool any_mass = false;

        for (int32_t k = 0; k < nz; ++k) {
            const size_t idx = static_cast<size_t>(k) * n2 + col;
            const double m_air = static_cast<double>(mair_f[idx]);
            const double q_k = fmax(0.0, static_cast<double>(qf[idx]));
            tri_mass[idx] = m_air * q_k;
            if (q_k > 1e-12) {
                any_mass = true;
                const float rho_act = rho_f[idx];
                const float t_k = tk_scratch[idx];
                const float p_k = rho_act * R_D_F * t_k;
                const float n_drop_k = (pcfg.cy46_physics != 0) ? cy46_cdnc_m3(p_k, k, lsm_v) : n_drop;
                float vt = mp_fall_speed(sp_id, rho_act, t_k, static_cast<float>(q_k), n_drop_k, n0_rain_col);
                if (sp_id == 1 && k == 0) vt += v_dep_fog_k0;
                max_cfl = fmaxf(max_cfl, vt * dt_f / dz_scratch[idx]);
            }
        }
        if (!any_mass) continue;

        const int n_sub = (max_cfl > 0.65f) ? min(512, static_cast<int>(ceilf(max_cfl / 0.65f))) : 1;
        const float dt_sub_f = dt_f / static_cast<float>(n_sub);

        for (int sub = 0; sub < n_sub; ++sub) {
            double flux_above = 0.0;
            for (int32_t k = nz - 1; k >= 0; --k) {
                const size_t idx = static_cast<size_t>(k) * n2 + col;
                const double mk = tri_mass[idx];
                double flux_out = 0.0;
                if (mk > 1e-18) {
                    const float m_air_f = mair_f[idx];
                    const float dz_k = dz_scratch[idx];
                    const float q_k_f = static_cast<float>(mk) / m_air_f;
                    const float rho_act = rho_f[idx];
                    const float t_k = tk_scratch[idx];
                    const float p_k = rho_act * R_D_F * t_k;
                    const float n_drop_k = (pcfg.cy46_physics != 0) ? cy46_cdnc_m3(p_k, k, lsm_v) : n_drop;
                    float vt = mp_fall_speed(sp_id, rho_act, t_k, q_k_f, n_drop_k, n0_rain_col);
                    if (sp_id == 1 && k == 0) vt += v_dep_fog_k0;
                    const float cfl_f = fminf(0.95f, vt * dt_sub_f / dz_k);
                    flux_out = mk * static_cast<double>(cfl_f);
                }
                tri_mass[idx] = mk + flux_above - flux_out;
                flux_above = flux_out;
            }
            acc_col[f] += flux_above;
        }

        for (int32_t k = 0; k < nz; ++k) {
            const size_t idx = static_cast<size_t>(k) * n2 + col;
            qf[idx] = static_cast<float>(fmax(0.0, tri_mass[idx] / static_cast<double>(mair_f[idx])));
        }
    }

    if (rain_acc) rain_acc[col] += acc_col[0] + acc_col[1];
    if (snow_acc) snow_acc[col] += acc_col[2] + acc_col[3];
    if (graupel_acc) graupel_acc[col] += acc_col[4];
    if (lightning_acc && phi_chg_col > 0.0) {
        // McCaul et al. (2009) / Lopez (2016) mixed-phase charging flash density [flashes km^-2]
        lightning_acc[col] += 2.5e-4 * phi_chg_col * dt_s;
    }
    if (precip_liq_rate) precip_liq_rate[col] = static_cast<float>((acc_col[0] + acc_col[1]) / dt_s);
    if (precip_ice_rate) precip_ice_rate[col] = static_cast<float>((acc_col[2] + acc_col[3] + acc_col[4]) / dt_s);
}

// ---------------------------------------------------------------------------
// Lazy Buffer Management & Helpers
// ---------------------------------------------------------------------------

inline DeviceStaticGrid static_view_p(const NhCudaHandle* h) {
    return DeviceStaticGrid{
        h->d_zeta_w, h->d_zeta_s, h->d_dzeta,
        h->d_b_w, h->d_b_s, h->d_db_w, h->d_db_s,
        h->d_hs, h->d_msf, h->d_fcor,
        h->d_zeta_w_f, h->d_zeta_s_f, h->d_dzeta_f,
        h->d_b_w_f, h->d_b_s_f, h->d_db_w_f, h->d_db_s_f,
        h->d_hs_f, h->d_msf_f, h->d_fcor_f
    };
}

__global__ void nh_init_default_surface_kernel(
    size_t n2,
    float* lat_deg, float* lon_deg, float* lsm, float* lake_mask, float* soil_type,
    float* bathy_depth_m, float* z0m_base, float* albedo_base, float* veg_frac,
    float* t_skin, double* soil_t, double* soil_m, float* sst_bulk,
    float* lake_tbot, float* lake_hmld, float* lake_ctheta,
    float* sea_ice_frac, float* sea_ice_thick, float* sea_ice_tsfc, float* sea_ice_albedo
) {
    const size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n2) return;
    lat_deg[col] = 52.1f;
    lon_deg[col] = 5.18f;
    lsm[col] = 1.0f;
    lake_mask[col] = 0.0f;
    soil_type[col] = 9.0f;
    bathy_depth_m[col] = 4.5f;
    z0m_base[col] = 0.05f;
    albedo_base[col] = 0.20f;
    veg_frac[col] = 0.60f;
    t_skin[col] = 286.0f;
    for (int m = 0; m < 4; ++m) {
        soil_t[static_cast<size_t>(m) * n2 + col] = 285.0;
        soil_m[static_cast<size_t>(m) * n2 + col] = 0.28;
    }
    sst_bulk[col] = 284.0f;
    lake_tbot[col] = 281.0f;
    lake_hmld[col] = 2.5f;
    lake_ctheta[col] = 0.65f;
    if (sea_ice_frac) sea_ice_frac[col] = 0.0f;
    if (sea_ice_thick) sea_ice_thick[col] = 0.0f;
    if (sea_ice_tsfc) sea_ice_tsfc[col] = 271.35f;
    if (sea_ice_albedo) sea_ice_albedo[col] = 0.64f;
}

__global__ void nh_fill_const_f32_kernel(size_t n, float* dst, float val) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = val;
}

int32_t ensure_physics_buffers(NhCudaHandle* h) {
    if (!h) {
        nh_internal_set_error("Null NhCudaHandle in ensure_physics_buffers");
        return -1;
    }
    if (h->has_physics_alloc) {
        if (!h->d_tke) {
            NH_CUDA_CHECK(cudaMalloc(&h->d_tke, h->n_s * sizeof(float)));
            h->tke_initialized = 0;
        }
        if (!h->tke_initialized) {
            const uint32_t blk_t = 256;
            const uint32_t grd_t = static_cast<uint32_t>((h->n_s + blk_t - 1) / blk_t);
            nh_fill_const_f32_kernel<<<grd_t, blk_t>>>(h->n_s, h->d_tke, 0.01f);
            NH_CUDA_CHECK(cudaGetLastError());
            h->tke_initialized = 1;
        }
        return 0;
    }

    const size_t n2 = static_cast<size_t>(h->cfg.ny) * static_cast<size_t>(h->cfg.nx);
    auto alloc_z = [&](auto** p, size_t count) -> cudaError_t {
        const size_t nbytes = count * sizeof(**p);
        cudaError_t e = cudaMalloc(p, nbytes);
        if (e != cudaSuccess) return e;
        return cudaMemset(*p, 0, nbytes);
    };

    NH_CUDA_CHECK(alloc_z(&h->d_rad_dth_dt, h->n_s));
    if (!h->d_tke) {
        NH_CUDA_CHECK(cudaMalloc(&h->d_tke, h->n_s * sizeof(float)));
        h->tke_initialized = 0;
    }
    if (!h->tke_initialized) {
        const uint32_t blk_t = 256;
        const uint32_t grd_t = static_cast<uint32_t>((h->n_s + blk_t - 1) / blk_t);
        nh_fill_const_f32_kernel<<<grd_t, blk_t>>>(h->n_s, h->d_tke, 0.01f);
        NH_CUDA_CHECK(cudaGetLastError());
        h->tke_initialized = 1;
    }
    NH_CUDA_CHECK(alloc_z(&h->d_lat_deg, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_lon_deg, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_lsm, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_lake_mask, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_soil_type, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_bathy_depth_m, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_z0m_base, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_albedo_base, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_veg_frac, n2));

    NH_CUDA_CHECK(alloc_z(&h->d_t_skin, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_soil_t, 4 * n2));
    NH_CUDA_CHECK(alloc_z(&h->d_soil_m, 4 * n2));
    NH_CUDA_CHECK(alloc_z(&h->d_snow_swe, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_canopy_water, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_sst_bulk, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_dt_cool, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_dt_warm, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_lake_tbot, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_lake_hmld, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_lake_ctheta, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_lake_hice, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_rain_acc, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_snow_acc, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_graupel_acc, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_lightning_acc, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_sw_down, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_lw_down, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_shf, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_lhf, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_ustar, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_pblh, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_t2m, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_q2m, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_u10m, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_v10m, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_sea_ice_frac, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_sea_ice_thick, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_sea_ice_tsfc, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_sea_ice_albedo, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_precip_liq_rate, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_precip_ice_rate, n2));
    NH_CUDA_CHECK(alloc_z(&h->d_sfc_drag_coeff, n2));

    const uint32_t blk = 256;
    const uint32_t grd = static_cast<uint32_t>((n2 + blk - 1) / blk);
    nh_init_default_surface_kernel<<<grd, blk>>>(
        n2, h->d_lat_deg, h->d_lon_deg, h->d_lsm, h->d_lake_mask, h->d_soil_type,
        h->d_bathy_depth_m, h->d_z0m_base, h->d_albedo_base, h->d_veg_frac,
        h->d_t_skin, h->d_soil_t, h->d_soil_m, h->d_sst_bulk,
        h->d_lake_tbot, h->d_lake_hmld, h->d_lake_ctheta,
        h->d_sea_ice_frac, h->d_sea_ice_thick, h->d_sea_ice_tsfc, h->d_sea_ice_albedo
    );
    NH_CUDA_CHECK(cudaGetLastError());

    if (h->pcfg.cloud_num_land <= 0.0) h->pcfg.cloud_num_land = 200.0e6;
    if (h->pcfg.cloud_num_sea <= 0.0) h->pcfg.cloud_num_sea = 80.0e6;
    if (h->pcfg.co2_ppm <= 0.0) h->pcfg.co2_ppm = 425.0;
    if (h->pcfg.julian_day <= 0.0) h->pcfg.julian_day = 172.0;

    h->has_physics_alloc = 1;
    h->rad_initialized = 0;
    h->rad_timer_s = 0.0;
    return 0;
}

} // namespace

void nh_physics_free_buffers(NhCudaHandle* h) {
    if (!h) return;
    auto cf = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto cd = [](double*& p) { if (p) { cudaFree(p); p = nullptr; } };
    cf(h->d_rad_dth_dt);
    cf(h->d_tke);
    h->tke_initialized = 0;
    cf(h->d_lat_deg); cf(h->d_lon_deg); cf(h->d_lsm); cf(h->d_lake_mask);
    cf(h->d_soil_type); cf(h->d_bathy_depth_m); cf(h->d_z0m_base);
    cf(h->d_albedo_base); cf(h->d_veg_frac);
    cf(h->d_t_skin); cd(h->d_soil_t); cd(h->d_soil_m); cf(h->d_snow_swe); cf(h->d_canopy_water);
    cf(h->d_sst_bulk); cf(h->d_dt_cool); cf(h->d_dt_warm);
    cf(h->d_lake_tbot); cf(h->d_lake_hmld); cf(h->d_lake_ctheta); cf(h->d_lake_hice);
    cd(h->d_rain_acc); cd(h->d_snow_acc); cd(h->d_graupel_acc); cd(h->d_lightning_acc);
    cf(h->d_sw_down); cf(h->d_lw_down); cf(h->d_shf); cf(h->d_lhf);
    cf(h->d_ustar); cf(h->d_pblh); cf(h->d_t2m); cf(h->d_q2m); cf(h->d_u10m); cf(h->d_v10m);
    cf(h->d_sea_ice_frac); cf(h->d_sea_ice_thick); cf(h->d_sea_ice_tsfc); cf(h->d_sea_ice_albedo);
    cf(h->d_precip_liq_rate); cf(h->d_precip_ice_rate); cf(h->d_sfc_drag_coeff);
    h->has_physics_alloc = 0;
    h->rad_initialized = 0;
    h->rad_timer_s = 0.0;
}

extern "C" {

int32_t nh_cuda_set_physics_config(NhCudaHandle* h, const NhPhysicsConfig* pcfg) {
    if (!h || !pcfg) {
        nh_internal_set_error("Null pointer in nh_cuda_set_physics_config");
        return -1;
    }
    h->pcfg = *pcfg;
    if (h->pcfg.cloud_num_land <= 0.0) h->pcfg.cloud_num_land = 200.0e6;
    if (h->pcfg.cloud_num_sea <= 0.0) h->pcfg.cloud_num_sea = 80.0e6;
    if (h->pcfg.co2_ppm <= 0.0) h->pcfg.co2_ppm = 425.0;
    if (h->pcfg.julian_day <= 0.0) h->pcfg.julian_day = 172.0;
    h->rad_initialized = 0;
    h->rad_timer_s = 0.0;
    return ensure_physics_buffers(h);
}

int32_t nh_cuda_set_surface_static(NhCudaHandle* h, const NhSurfaceStaticPtrs* sstatic) {
    if (!h || !sstatic) {
        nh_internal_set_error("Null pointer in nh_cuda_set_surface_static");
        return -1;
    }
    if (ensure_physics_buffers(h) != 0) return -1;
    const size_t n2 = static_cast<size_t>(h->cfg.ny) * static_cast<size_t>(h->cfg.nx);
    auto cp = [&](float* dst, const float* src) -> int32_t {
        if (!src) return 0;
        NH_CUDA_CHECK(cudaMemcpy(dst, src, n2 * sizeof(float), cudaMemcpyHostToDevice));
        return 0;
    };
    if (cp(h->d_lat_deg, sstatic->lat_deg) != 0) return -1;
    if (cp(h->d_lon_deg, sstatic->lon_deg) != 0) return -1;
    if (cp(h->d_lsm, sstatic->lsm) != 0) return -1;
    if (cp(h->d_lake_mask, sstatic->lake_mask) != 0) return -1;
    if (cp(h->d_soil_type, sstatic->soil_type) != 0) return -1;
    if (cp(h->d_bathy_depth_m, sstatic->bathy_depth_m) != 0) return -1;
    if (cp(h->d_z0m_base, sstatic->z0m_base) != 0) return -1;
    if (cp(h->d_albedo_base, sstatic->albedo_base) != 0) return -1;
    if (cp(h->d_veg_frac, sstatic->veg_frac) != 0) return -1;
    h->rad_initialized = 0;
    return 0;
}

int32_t nh_cuda_upload_surface(NhCudaHandle* h, const NhConstSurfaceStatePtrs* src) {
    if (!h || !src) {
        nh_internal_set_error("Null pointer in nh_cuda_upload_surface");
        return -1;
    }
    if (ensure_physics_buffers(h) != 0) return -1;
    const size_t n2 = static_cast<size_t>(h->cfg.ny) * static_cast<size_t>(h->cfg.nx);
    auto cp = [&](float* dst, const float* s, size_t cnt) -> int32_t {
        if (!s) return 0;
        NH_CUDA_CHECK(cudaMemcpy(dst, s, cnt * sizeof(float), cudaMemcpyHostToDevice));
        return 0;
    };
    auto cp_d = [&](double* dst, const double* s, size_t cnt) -> int32_t {
        if (!s) return 0;
        NH_CUDA_CHECK(cudaMemcpy(dst, s, cnt * sizeof(double), cudaMemcpyHostToDevice));
        return 0;
    };
    if (cp(h->d_t_skin, src->t_skin, n2) != 0) return -1;
    if (cp_d(h->d_soil_t, src->soil_t, 4 * n2) != 0) return -1;
    if (cp_d(h->d_soil_m, src->soil_m, 4 * n2) != 0) return -1;
    if (cp(h->d_snow_swe, src->snow_swe, n2) != 0) return -1;
    if (cp(h->d_sst_bulk, src->sst_bulk, n2) != 0) return -1;
    if (cp(h->d_dt_cool, src->dt_cool, n2) != 0) return -1;
    if (cp(h->d_dt_warm, src->dt_warm, n2) != 0) return -1;
    if (cp(h->d_lake_tbot, src->lake_tbot, n2) != 0) return -1;
    if (cp(h->d_lake_hmld, src->lake_hmld, n2) != 0) return -1;
    if (cp(h->d_lake_ctheta, src->lake_ctheta, n2) != 0) return -1;
    if (cp(h->d_lake_hice, src->lake_hice, n2) != 0) return -1;
    if (cp_d(h->d_rain_acc, src->rain_acc, n2) != 0) return -1;
    if (cp_d(h->d_snow_acc, src->snow_acc, n2) != 0) return -1;
    if (cp_d(h->d_graupel_acc, src->graupel_acc, n2) != 0) return -1;
    if (cp(h->d_sw_down, src->sw_down, n2) != 0) return -1;
    if (cp(h->d_lw_down, src->lw_down, n2) != 0) return -1;
    if (cp(h->d_shf, src->shf, n2) != 0) return -1;
    if (cp(h->d_lhf, src->lhf, n2) != 0) return -1;
    if (cp(h->d_ustar, src->ustar, n2) != 0) return -1;
    if (cp(h->d_pblh, src->pblh, n2) != 0) return -1;
    if (cp(h->d_t2m, src->t2m, n2) != 0) return -1;
    if (cp(h->d_q2m, src->q2m, n2) != 0) return -1;
    if (cp(h->d_u10m, src->u10m, n2) != 0) return -1;
    if (cp(h->d_v10m, src->v10m, n2) != 0) return -1;
    if (src->sea_ice_frac) {
        if (cp(h->d_sea_ice_frac, src->sea_ice_frac, n2) != 0) return -1;
    } else {
        NH_CUDA_CHECK(cudaMemset(h->d_sea_ice_frac, 0, n2 * sizeof(float)));
    }
    if (src->sea_ice_thick) {
        if (cp(h->d_sea_ice_thick, src->sea_ice_thick, n2) != 0) return -1;
    } else {
        NH_CUDA_CHECK(cudaMemset(h->d_sea_ice_thick, 0, n2 * sizeof(float)));
    }
    if (cp(h->d_sea_ice_tsfc, src->sea_ice_tsfc, n2) != 0) return -1;
    if (cp(h->d_sea_ice_albedo, src->sea_ice_albedo, n2) != 0) return -1;
    if (src->lightning_acc) {
        if (cp_d(h->d_lightning_acc, src->lightning_acc, n2) != 0) return -1;
    } else {
        NH_CUDA_CHECK(cudaMemset(h->d_lightning_acc, 0, n2 * sizeof(double)));
    }
    if (src->canopy_water) {
        if (cp(h->d_canopy_water, src->canopy_water, n2) != 0) return -1;
    } else {
        NH_CUDA_CHECK(cudaMemset(h->d_canopy_water, 0, n2 * sizeof(float)));
    }
    return 0;
}

int32_t nh_cuda_download_surface(NhCudaHandle* h, const NhSurfaceStatePtrs* dst) {
    if (!h || !dst) {
        nh_internal_set_error("Null pointer in nh_cuda_download_surface");
        return -1;
    }
    if (!h->has_physics_alloc) {
        nh_internal_set_error("Physics buffers not allocated before nh_cuda_download_surface");
        return -1;
    }
    const size_t n2 = static_cast<size_t>(h->cfg.ny) * static_cast<size_t>(h->cfg.nx);
    auto cp = [&](float* d, const float* src, size_t cnt) -> int32_t {
        if (!d) return 0;
        NH_CUDA_CHECK(cudaMemcpy(d, src, cnt * sizeof(float), cudaMemcpyDeviceToHost));
        return 0;
    };
    auto cp_d = [&](double* d, const double* src, size_t cnt) -> int32_t {
        if (!d) return 0;
        NH_CUDA_CHECK(cudaMemcpy(d, src, cnt * sizeof(double), cudaMemcpyDeviceToHost));
        return 0;
    };
    if (cp(dst->t_skin, h->d_t_skin, n2) != 0) return -1;
    if (cp_d(dst->soil_t, h->d_soil_t, 4 * n2) != 0) return -1;
    if (cp_d(dst->soil_m, h->d_soil_m, 4 * n2) != 0) return -1;
    if (cp(dst->snow_swe, h->d_snow_swe, n2) != 0) return -1;
    if (cp(dst->sst_bulk, h->d_sst_bulk, n2) != 0) return -1;
    if (cp(dst->dt_cool, h->d_dt_cool, n2) != 0) return -1;
    if (cp(dst->dt_warm, h->d_dt_warm, n2) != 0) return -1;
    if (cp(dst->lake_tbot, h->d_lake_tbot, n2) != 0) return -1;
    if (cp(dst->lake_hmld, h->d_lake_hmld, n2) != 0) return -1;
    if (cp(dst->lake_ctheta, h->d_lake_ctheta, n2) != 0) return -1;
    if (cp(dst->lake_hice, h->d_lake_hice, n2) != 0) return -1;
    if (cp_d(dst->rain_acc, h->d_rain_acc, n2) != 0) return -1;
    if (cp_d(dst->snow_acc, h->d_snow_acc, n2) != 0) return -1;
    if (cp_d(dst->graupel_acc, h->d_graupel_acc, n2) != 0) return -1;
    if (cp(dst->sw_down, h->d_sw_down, n2) != 0) return -1;
    if (cp(dst->lw_down, h->d_lw_down, n2) != 0) return -1;
    if (cp(dst->shf, h->d_shf, n2) != 0) return -1;
    if (cp(dst->lhf, h->d_lhf, n2) != 0) return -1;
    if (cp(dst->ustar, h->d_ustar, n2) != 0) return -1;
    if (cp(dst->pblh, h->d_pblh, n2) != 0) return -1;
    if (cp(dst->t2m, h->d_t2m, n2) != 0) return -1;
    if (cp(dst->q2m, h->d_q2m, n2) != 0) return -1;
    if (cp(dst->u10m, h->d_u10m, n2) != 0) return -1;
    if (cp(dst->v10m, h->d_v10m, n2) != 0) return -1;
    if (cp(dst->sea_ice_frac, h->d_sea_ice_frac, n2) != 0) return -1;
    if (cp(dst->sea_ice_thick, h->d_sea_ice_thick, n2) != 0) return -1;
    if (cp(dst->sea_ice_tsfc, h->d_sea_ice_tsfc, n2) != 0) return -1;
    if (cp(dst->sea_ice_albedo, h->d_sea_ice_albedo, n2) != 0) return -1;
    if (cp_d(dst->lightning_acc, h->d_lightning_acc, n2) != 0) return -1;
    if (cp(dst->canopy_water, h->d_canopy_water, n2) != 0) return -1;
    return 0;
}

int32_t nh_cuda_step_physics(NhCudaHandle* h, double dt_s) {
    if (!h) {
        nh_internal_set_error("Null NhCudaHandle in nh_cuda_step_physics");
        return -1;
    }
    if (!(dt_s > 0.0)) {
        nh_internal_set_error("dt_s must be positive in nh_cuda_step_physics");
        return -1;
    }
    if (ensure_physics_buffers(h) != 0) return -1;

    const DeviceStaticGrid g = static_view_p(h);
    const size_t n2 = static_cast<size_t>(h->cfg.ny) * static_cast<size_t>(h->cfg.nx);
    const dim3 block(16, 16);
    const dim3 grid((h->cfg.nx + 15) / 16, (h->cfg.ny + 15) / 16);

    // 1. Cloud-interactive 3-region Tripleclouds SW/LW Radiation (ecRad) using zero extra VRAM
    if (h->pcfg.enable_radiation) {
        if (!h->rad_initialized || h->pcfg.rad_interval_s <= 0.0 ||
            (h->rad_timer_s + 1e-9 >= h->pcfg.rad_interval_s)) {
            const size_t n_w = h->n_w;
            float* rad_a0 = reinterpret_cast<float*>(h->d_tri_c);
            float* rad_a1 = rad_a0 + n_w;
            float* rad_a2 = reinterpret_cast<float*>(h->d_tri_d);
            float* rad_b0 = rad_a2 + n_w;
            float* rad_b1 = h->d_rw;
            float* rad_b2 = h->d_w_n;
            nh_radiation_ecrad_kernel<<<grid, block>>>(
                h->cfg, h->pcfg, g,
                h->d_thp, h->d_pip, h->d_qv, h->d_qc, h->d_qr, h->d_qi, h->d_qs, h->d_qg,
                h->d_lat_deg, h->d_lon_deg, h->d_lsm, h->d_albedo_base, h->d_snow_swe,
                h->d_lake_mask, h->d_lake_hice, h->d_t_skin,
                h->d_sea_ice_frac, h->d_sea_ice_tsfc, h->d_sea_ice_albedo,
                h->d_rad_dth_dt, h->d_sw_down, h->d_lw_down,
                rad_a0, rad_a1, rad_a2, rad_b0, rad_b1, rad_b2
            );
            NH_CUDA_CHECK(cudaGetLastError());
            h->rad_initialized = 1;
            h->rad_timer_s = 0.0;
        }
        h->rad_timer_s += dt_s;
        nh_apply_rad_kernel<<<grid, block>>>(h->cfg, g, dt_s, h->d_rad_dth_dt, h->d_thp, h->d_pip);
        NH_CUDA_CHECK(cudaGetLastError());
    }

    // 2. Surface Layer, Land LSM, Ocean COARE 3.6 + Skin + SI3 Sea-Ice Mosaic, FLake
    if (h->pcfg.enable_surface) {
        nh_surface_and_lsm_kernel<<<grid, block>>>(
            h->cfg, h->pcfg, g, dt_s,
            h->d_u, h->d_v, h->d_thp, h->d_pip,
            h->d_qv, h->d_qc, h->d_qr, h->d_qi, h->d_qs, h->d_qg,
            h->d_lsm, h->d_lake_mask, h->d_soil_type, h->d_bathy_depth_m,
            h->d_z0m_base, h->d_albedo_base, h->d_veg_frac,
            h->d_sw_down, h->d_lw_down, h->d_precip_liq_rate, h->d_precip_ice_rate,
            h->d_t_skin, h->d_soil_t, h->d_soil_m, h->d_snow_swe, h->d_canopy_water,
            h->d_sst_bulk, h->d_dt_cool, h->d_dt_warm,
            h->d_lake_tbot, h->d_lake_hmld, h->d_lake_ctheta, h->d_lake_hice,
            h->d_sea_ice_frac, h->d_sea_ice_thick, h->d_sea_ice_tsfc,
            h->d_shf, h->d_lhf, h->d_ustar, h->d_t2m, h->d_q2m, h->d_u10m, h->d_v10m,
            h->d_sfc_drag_coeff
        );
        NH_CUDA_CHECK(cudaGetLastError());
    } else {
        NH_CUDA_CHECK(cudaMemset(h->d_shf, 0, n2 * sizeof(float)));
        NH_CUDA_CHECK(cudaMemset(h->d_lhf, 0, n2 * sizeof(float)));
        NH_CUDA_CHECK(cudaMemset(h->d_sfc_drag_coeff, 0, n2 * sizeof(float)));
    }

    auto run_pbl = [&]() -> int32_t {
        // 3. YSU Nonlocal / HARATU 1.5-Order TKE PBL + Shallow EDMF + Implicit Vertical Diffusion
        if (h->pcfg.enable_pbl) {
            const int32_t km_direct = (h->pcfg.cy46_physics != 0 && h->d_tke != nullptr) ? 1 : 0;
            nh_pbl_scalar_kernel<<<grid, block>>>(
                h->cfg, h->pcfg, g, dt_s,
                h->d_u, h->d_v, h->d_pip,
                h->d_lsm, h->d_shf, h->d_lhf, h->d_ustar,
                h->pcfg.enable_radiation ? h->d_rad_dth_dt : nullptr,
                h->d_thp, h->d_qv, h->d_qc, h->d_qr, h->d_qi, h->d_qs, h->d_qg,
                h->d_tke, h->d_pblh,
                h->d_div, h->d_q_tmp, h->d_tri_c, h->d_tri_d
            );
            NH_CUDA_CHECK(cudaGetLastError());

            nh_pbl_momentum_u_kernel<<<grid, block>>>(
                h->cfg, g, dt_s, 0, km_direct, h->d_pblh, h->d_ustar, h->d_sfc_drag_coeff,
                h->d_shf, h->d_q_tmp, h->d_u, h->d_tri_c, h->d_tri_d
            );
            nh_pbl_momentum_u_kernel<<<dim3(1, (h->cfg.ny + 15) / 16), dim3(1, 16)>>>(
                h->cfg, g, dt_s, 1, km_direct, h->d_pblh, h->d_ustar, h->d_sfc_drag_coeff,
                h->d_shf, h->d_q_tmp, h->d_u, h->d_tri_c, h->d_tri_d
            );
            nh_pbl_momentum_v_kernel<<<grid, block>>>(
                h->cfg, g, dt_s, 0, km_direct, h->d_pblh, h->d_ustar, h->d_sfc_drag_coeff,
                h->d_shf, h->d_q_tmp, h->d_v, h->d_tri_c, h->d_tri_d
            );
            nh_pbl_momentum_v_kernel<<<dim3((h->cfg.nx + 15) / 16, 1), dim3(16, 1)>>>(
                h->cfg, g, dt_s, 1, km_direct, h->d_pblh, h->d_ustar, h->d_sfc_drag_coeff,
                h->d_shf, h->d_q_tmp, h->d_v, h->d_tri_c, h->d_tri_d
            );
            NH_CUDA_CHECK(cudaGetLastError());
        }
        return 0;
    };

    auto run_microphysics = [&]() -> int32_t {
        // 4. 6-Class Mixed-Phase Microphysics + SLW Preservation + Subcycled Fallout
        if (h->pcfg.enable_microphysics && h->cfg.has_moist) {
            nh_microphysics_kernel<<<grid, block>>>(
                h->cfg, h->pcfg, g, dt_s, h->d_lsm, h->d_ustar, h->d_z0m_base, h->d_w,
                h->d_thp, h->d_pip, h->d_qv, h->d_qc, h->d_qr, h->d_qi, h->d_qs, h->d_qg,
                h->d_rain_acc, h->d_snow_acc, h->d_graupel_acc, h->d_lightning_acc,
                h->d_precip_liq_rate, h->d_precip_ice_rate,
                h->d_div, h->d_tri_c, h->d_tri_d, h->d_q_tmp
            );
            NH_CUDA_CHECK(cudaGetLastError());
        }
        return 0;
    };

    if (h->pcfg.pbl_last != 0) {
        if (run_microphysics() != 0) return -1;
        if (run_pbl() != 0) return -1;
    } else {
        if (run_pbl() != 0) return -1;
        if (run_microphysics() != 0) return -1;
    }

    // Advance solar UTC clock continuously across diurnal physics steps
    h->pcfg.utc_seconds += dt_s;
    while (h->pcfg.utc_seconds >= 86400.0) {
        h->pcfg.utc_seconds -= 86400.0;
        h->pcfg.julian_day += 1.0;
        if (h->pcfg.julian_day > 366.0) h->pcfg.julian_day -= 365.0;
    }

    NH_CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
}

int32_t nh_cuda_sync_physics_cache(
    NhCudaHandle* h,
    float* rad_dth_dt,
    float* precip_liq_rate,
    float* precip_ice_rate,
    int32_t* rad_init,
    double* rad_timer,
    int32_t to_device
) {
    if (!h) return -1;
    if (ensure_physics_buffers(h) != 0) return -1;
    const size_t n2 = static_cast<size_t>(h->cfg.ny) * static_cast<size_t>(h->cfg.nx);
    if (to_device) {
        if (rad_dth_dt) NH_CUDA_CHECK(cudaMemcpy(h->d_rad_dth_dt, rad_dth_dt, h->n_s * sizeof(float), cudaMemcpyHostToDevice));
        if (precip_liq_rate) NH_CUDA_CHECK(cudaMemcpy(h->d_precip_liq_rate, precip_liq_rate, n2 * sizeof(float), cudaMemcpyHostToDevice));
        if (precip_ice_rate) NH_CUDA_CHECK(cudaMemcpy(h->d_precip_ice_rate, precip_ice_rate, n2 * sizeof(float), cudaMemcpyHostToDevice));
        if (rad_init) h->rad_initialized = *rad_init;
        if (rad_timer) h->rad_timer_s = *rad_timer;
    } else {
        if (rad_dth_dt) NH_CUDA_CHECK(cudaMemcpy(rad_dth_dt, h->d_rad_dth_dt, h->n_s * sizeof(float), cudaMemcpyDeviceToHost));
        if (precip_liq_rate) NH_CUDA_CHECK(cudaMemcpy(precip_liq_rate, h->d_precip_liq_rate, n2 * sizeof(float), cudaMemcpyDeviceToHost));
        if (precip_ice_rate) NH_CUDA_CHECK(cudaMemcpy(precip_ice_rate, h->d_precip_ice_rate, n2 * sizeof(float), cudaMemcpyDeviceToHost));
        if (rad_init) *rad_init = h->rad_initialized;
        if (rad_timer) *rad_timer = h->rad_timer_s;
    }
    return 0;
}

} // extern "C"
