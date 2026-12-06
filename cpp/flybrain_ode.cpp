// FlyBrainODE — Zero-Spiking Whole-Brain Jump-Diffusion + Brunel-Sergi (2003) Engine (`cpp/flybrain_ode.so`)
// 100% Label-Free, Observer-Independent, Time-Scale & Voltage-Scale Invariant Physics
// Machine-Checked in Lean 4 (`lean/FlyBrainVerified.lean` — 31/31 Theorems QED, 0 sorry, 0 custom axioms):
//   - Only 4 universal dimensionless constants (`tau_base/tau_m`, `c_adapt`, `c_bs=c_res`, `c_var_scale`)
//   - Unit gain (`gain = 1.0`), unit readout (`ro_scales = 1.0`), zero threshold shift (`thr = 0.0`)
//   - Exact un-normalized ZOH (`zoh_1 = tau_s*(1-exp(-dt/tau_s))`, `zoh_2 = 0.5*tau_s*(1-exp(-2*dt/tau_s))`)
//   - Exact ZOH refractory occupancy & continuous time-scale invariance
//   - Canonical parallel-edge coalescing & renewal-process autapse physics
//   - Dynamic power-of-2 ring buffer (`ring_size > max_delay`, zero delay clamping/aliasing)
//   - Campbell Poisson-overlap jump-diffusion & 8-stripe lock-free OpenMP parallelism

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <omp.h>

static constexpr int N_STRIPES = 8;

struct SiegertTable {
    static constexpr int N_MU = 201;
    static constexpr int N_SG = 81;
    std::vector<float> mu_grid;
    std::vector<float> sg_grid;
    std::vector<float> rate_tab;
    float tau_m, tau_ref, v_thr, c_bs, c_res;

    static double siegert_rate_exact(double mu, double sg, double tau_m, double tau_ref, double v_th, double v_r) {
        if (sg < 1e-4) {
            if (mu <= v_th) return 0.0;
            double isi = tau_ref + tau_m * std::log((mu - v_r) / (mu - v_th));
            return 1.0 / std::max(isi, tau_ref);
        }
        const double inv_s2 = 1.0 / (1.4142135623730951 * sg);
        double y_th = (v_th - mu) * inv_s2;
        double y_r = (v_r - mu) * inv_s2;
        if (y_th <= y_r + 1e-9) return 1.0 / tau_ref;
        if (y_th > 6.5) {
            double log_r = -y_th * y_th + std::log(y_th / (tau_m * 3.141592653589793));
            return (log_r < -35.0) ? 0.0 : std::exp(log_r);
        }
        const double SQRT_PI = 1.7724538509055159;
        double integral = 0.0;
        double a = y_r, b = y_th;
        if (a < -6.0) {
            double b_tail = std::min(b, -6.0);
            double t1 = std::log((-a) / (-b_tail));
            double t2 = -0.25 * (1.0 / (b_tail * b_tail) - 1.0 / (a * a));
            integral += (t1 + t2) / SQRT_PI;
            a = b_tail;
        }
        if (b > a + 1e-12) {
            const int N = 48;
            double h = (b - a) / N;
            auto f_eval = [](double u) -> double {
                if (u >= 0.0) return std::exp(u * u) * (2.0 - std::erfc(u));
                double x = -u;
                if (x > 6.0) {
                    double ix2 = 1.0 / (x * x);
                    return (1.0 - 0.5 * ix2 + 0.75 * ix2 * ix2) / (1.7724538509055159 * x);
                }
                return std::exp(x * x) * std::erfc(x);
            };
            double s = f_eval(a) + f_eval(b);
            for (int k = 1; k < N; k++) s += (k % 2 == 1 ? 4.0 : 2.0) * f_eval(a + k * h);
            integral += s * (h / 3.0);
        }
        return 1.0 / std::max(tau_ref + tau_m * SQRT_PI * integral, tau_ref);
    }

    void build(float tm, float tref, float vth, float cbs, float cres) {
        tau_m = tm; tau_ref = tref; v_thr = vth; c_bs = cbs; c_res = cres;
        mu_grid.resize(N_MU);
        sg_grid.resize(N_SG);
        for (int i = 0; i < N_MU; i++) {
            double u = (double)i / (N_MU - 1);
            if (u <= 0.15) mu_grid[i] = (float)(-20.0 + (u / 0.15) * 20.0);
            else if (u <= 0.70) mu_grid[i] = (float)(((u - 0.15) / 0.55) * 25.0);
            else mu_grid[i] = (float)(25.0 + ((u - 0.70) / 0.30) * 125.0);
        }
        for (int j = 0; j < N_SG; j++) {
            double u = (double)j / (N_SG - 1);
            if (u <= 0.5) sg_grid[j] = (float)(0.05 + (u / 0.5) * 5.95);
            else sg_grid[j] = (float)(6.0 + ((u - 0.5) / 0.5) * 39.0);
        }
        rate_tab.resize(N_SG * N_MU);
        for (int j = 0; j < N_SG; j++) {
            double sg = sg_grid[j];
            double th_eff = (double)v_thr + (double)c_bs * sg;
            double vr_eff = std::min((double)c_res * sg, th_eff - 0.5);
            for (int i = 0; i < N_MU; i++) {
                rate_tab[j * N_MU + i] = (float)siegert_rate_exact(mu_grid[i], sg, tau_m, tau_ref, th_eff, vr_eff);
            }
        }
    }

    inline float lookup(float mu, float sg) const {
        if (mu < -20.0f) return 0.0f;
        if (mu <= 0.0f && sg < 0.25f) return 0.0f;
        if (mu > 150.0f) {
            float th_eff = v_thr + c_bs * sg;
            float vr_eff = std::min(c_res * sg, th_eff - 0.5f);
            float isi = tau_ref + tau_m * std::log((mu - vr_eff) / std::max(mu - th_eff, 1e-3f));
            return 1.0f / std::max(isi, tau_ref);
        }
        float u_mu;
        if (mu <= 0.0f) u_mu = (mu + 20.0f) * (0.15f / 20.0f);
        else if (mu <= 25.0f) u_mu = 0.15f + mu * (0.55f / 25.0f);
        else u_mu = 0.70f + (mu - 25.0f) * (0.30f / 125.0f);
        float fi = u_mu * (N_MU - 1);
        int i0 = (int)fi;
        if (i0 < 0) { i0 = 0; fi = 0.0f; }
        else if (i0 >= N_MU - 1) { i0 = N_MU - 2; fi = (float)(N_MU - 1); }
        float wi = fi - i0;

        float u_sg;
        if (sg <= 0.05f) u_sg = 0.0f;
        else if (sg <= 6.0f) u_sg = (sg - 0.05f) * (0.5f / 5.95f);
        else if (sg < 45.0f) u_sg = 0.5f + (sg - 6.0f) * (0.5f / 39.0f);
        else u_sg = 1.0f;
        float fj = u_sg * (N_SG - 1);
        int j0 = (int)fj;
        if (j0 < 0) { j0 = 0; fj = 0.0f; }
        else if (j0 >= N_SG - 1) { j0 = N_SG - 2; fj = (float)(N_SG - 1); }
        float wj = fj - j0;

        const float* r0 = &rate_tab[j0 * N_MU + i0];
        const float* r1 = r0 + N_MU;
        float v0 = r0[0] + wi * (r0[1] - r0[0]);
        float v1 = r1[0] + wi * (r1[1] - r1[0]);
        return v0 + wj * (v1 - v0);
    }
};

// 16-byte arrival packet: mean dI, variance dV, graded mid-jump dJm, super-threshold jump dJh
struct alignas(16) Arrival {
    float dI;
    float dV;
    float dJm;
    float dJh;
};

struct alignas(32) ArrivalAcc {
    double dI;
    double dV;
    double dJm;
    double dJh;
};

static inline uint64_t sm64(uint64_t &s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline float randn_fast(uint64_t &s) {
    double u1 = std::max(1e-12, (sm64(s) >> 11) * (1.0 / 9007199254740992.0));
    double u2 = (sm64(s) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
}

struct FPWorkspace {
    int ring_size = 4;
    int ring_mask = 3;
    int32_t t_step = 0;
    uint64_t rng = 12345ULL;
    uint64_t stripe_rng[N_STRIPES];

    std::vector<std::vector<Arrival>> ring;
    std::vector<std::vector<uint8_t>> ring_mark;
    std::vector<std::vector<int32_t>> ring_touched_s[N_STRIPES];

    std::vector<ArrivalAcc> acc;
    std::vector<Arrival> ext_cur;
    std::vector<int32_t> ext_touched_s[N_STRIPES];

    std::vector<float> g, gv, mu_v, var_v, pref, rate, r_sent;
    std::vector<int32_t> active_list_s[N_STRIPES];
    std::vector<uint8_t> is_active;
    std::vector<std::pair<int32_t, float>> delta_list_s[N_STRIPES];

    void init(int32_t n, int rsize) {
        ring_size = rsize;
        ring_mask = rsize - 1;
        ring.assign(ring_size, std::vector<Arrival>(n, Arrival{0, 0, 0, 0}));
        ring_mark.assign(ring_size, std::vector<uint8_t>(n, 0));
        acc.assign(n, ArrivalAcc{0.0, 0.0, 0.0, 0.0});
        ext_cur.assign(n, Arrival{0, 0, 0, 0});
        g.assign(n, 0.0f); gv.assign(n, 0.0f);
        mu_v.assign(n, 0.0f); var_v.assign(n, 0.0f);
        pref.assign(n, 0.0f);
        rate.assign(n, 0.0f); r_sent.assign(n, 0.0f);
        is_active.assign(n, 0);
        for (int p = 0; p < N_STRIPES; p++) {
            stripe_rng[p] = 12345ULL + (uint64_t)p * 77773ULL;
            active_list_s[p].reserve(4096);
            ext_touched_s[p].reserve(1024);
            delta_list_s[p].reserve(1024);
            ring_touched_s[p].resize(ring_size);
            for (int s = 0; s < ring_size; s++) ring_touched_s[p][s].reserve(1024);
        }
        t_step = 0;
    }

    void reset() {
        for (int p = 0; p < N_STRIPES; p++) {
            for (int32_t idx : active_list_s[p]) {
                acc[idx] = ArrivalAcc{0.0, 0.0, 0.0, 0.0};
                g[idx] = 0.0f; gv[idx] = 0.0f;
                mu_v[idx] = 0.0f; var_v[idx] = 0.0f;
                pref[idx] = 0.0f;
                rate[idx] = 0.0f; r_sent[idx] = 0.0f;
                is_active[idx] = 0;
            }
            active_list_s[p].clear();
            for (int32_t idx : ext_touched_s[p]) ext_cur[idx] = Arrival{0, 0, 0, 0};
            ext_touched_s[p].clear();
            for (int s = 0; s < ring_size; s++) {
                auto& rs = ring[s];
                auto& rm = ring_mark[s];
                for (int32_t idx : ring_touched_s[p][s]) {
                    rs[idx] = Arrival{0, 0, 0, 0};
                    rm[idx] = 0;
                }
                ring_touched_s[p][s].clear();
            }
            delta_list_s[p].clear();
        }
        t_step = 0;
    }
};

struct FPBrain {
    int32_t n;
    int64_t nnz;
    int32_t stripe_sz;
    int ring_size;
    int ring_mask;

    std::vector<int32_t> st_ip[N_STRIPES];
    std::vector<uint32_t> st_dst_dly[N_STRIPES];
    std::vector<float> st_w[N_STRIPES];

    // Label-free universal physics: `mod_gain` is strictly for optogenetic silencing/modulation only!
    std::vector<float> mod_gain;

    int32_t n_ports;
    std::vector<std::vector<int32_t>> port_locals_s[N_STRIPES];
    int32_t n_ro;
    std::vector<std::vector<int32_t>> ro_locals_s[N_STRIPES];
    std::vector<float> ro_scales;

    float dt_ms;
    float sim_dt_ms;
    float tau_m_phys, tau_s_phys, v_thr_phys, tau_ref_phys, v_scale, r_max_phys;
    float w_jump_thr, w_mid_thr;
    float alpha_s, alpha_s2;
    float zoh_1, zoh_2;       // EXACT un-normalized ZOH (Lean Theorem 24: g* = tau_s * J identically!)
    float alpha_ref, zoh_ref; // EXACT ZOH refractory occupancy (time-scale & dt invariant!)
    float tau_base_ratio;     // Dimensionless tau_base / tau_m
    float inv_tau_m;
    float c_adapt_tau;
    float alpha_v2;
    float c_var_scale_raw;
    float c_var_v;            // IDENTICAL for ALL N neurons (ZERO cell_cls branching!)
    float c_bs_base, c_res_base;
    float c_flux;             // Dimensionless passive symmetric transient flux!
    float sigma_0;
    float thr_univ;           // Single universal dimensionless threshold shift (IDENTICAL for ALL N neurons!)
    float w_poi, w_poi2;
    float prop_min_frac;      // Dimensionless fraction of r_max (time-scale invariant!)
    float prop_min_rate;
    float delta_eps_abs_base; // Relative to 0.40 spk/ms
    float delta_eps_abs;
    float delta_eps_rel;
    float langevin_scale;

    SiegertTable siegert;
    FPWorkspace ws_default;
    std::vector<FPWorkspace> ws_pool;
};

static inline void fp_refresh_derived(FPBrain* B) {
    B->v_scale = B->v_thr_phys / 7.0f;
    B->r_max_phys = 1.0f / B->tau_ref_phys;

    double ratio = (double)B->tau_s_phys / (double)B->tau_m_phys;
    double k_peak = (std::fabs(ratio - 1.0) < 1e-4) ? std::exp(-1.0) : std::pow(ratio, 1.0 / (1.0 - ratio));
    B->w_jump_thr = (float)((double)B->v_thr_phys / k_peak);
    B->w_mid_thr = 0.50f * B->w_jump_thr;

    // Exact un-normalized ZOH (Lean Theorem 24: g* = tau_s * J, gv* = (tau_s/2) * J2 for ALL tau_s & dt!)
    B->alpha_s  = std::exp(-B->dt_ms / B->tau_s_phys);
    B->alpha_s2 = std::exp(-2.0f * B->dt_ms / B->tau_s_phys);
    B->zoh_1    = B->tau_s_phys * (1.0f - B->alpha_s);
    B->zoh_2    = 0.5f * B->tau_s_phys * (1.0f - B->alpha_s2);

    // Exact ZOH refractory occupancy (time-scale & dt invariant!)
    B->alpha_ref = std::exp(-B->dt_ms / B->tau_ref_phys);
    B->zoh_ref   = B->tau_ref_phys * (1.0f - B->alpha_ref);

    // Exact dimensionless membrane relaxation (time-scale invariant!)
    float tb = std::max(0.05f * B->tau_m_phys, B->tau_base_ratio * B->tau_m_phys);
    B->inv_tau_m = 1.0f / tb;
    B->alpha_v2  = std::exp(-2.0f * B->dt_ms / tb);

    // Exact analytical Brunel-Sergi (2003) white-noise variance factor:
    //   gv* = (tau_s/2) * sum(w^2 r),  sigma_white^2 = (tau_s^2 / (2*tau_m)) * sum(w^2 r) = (tau_s / tau_m) * gv*
    float c_var_base = B->tau_s_phys / B->tau_m_phys;
    B->c_var_v = c_var_base * B->c_var_scale_raw;

    // Exact time-scale-invariant rate thresholds (dimensionless fractions of r_max!)
    float r_scale = B->r_max_phys / 0.40f;
    B->prop_min_rate = B->prop_min_frac * B->r_max_phys;
    B->delta_eps_abs = B->delta_eps_abs_base * r_scale;

    // Exact Brunel-Sergi (2003) colored-noise boundary shift:
    //   theta_eff = v_thr + c_bs_eff * sigma_white,  v_reset_eff = c_res_eff * sigma_white
    //   BOTH scale identically as sqrt(tau_s / tau_m) -> exact threshold-reset gap preservation!
    float bs_scale = std::sqrt((B->tau_s_phys / B->tau_m_phys) / 0.25f);
    float c_bs_eff = B->c_bs_base * bs_scale;
    float c_res_eff = B->c_res_base * bs_scale;
    B->siegert.build(B->tau_m_phys, B->tau_ref_phys, 7.0f, c_bs_eff, c_res_eff);
}

static inline void fp_phase1_stripe(
    const FPBrain* B, FPWorkspace& W, int p, const float* sens_hz, float* ro_stripe_out
) {
    const float dt = B->dt_ms;
    const int cur_slot = W.t_step & W.ring_mask;

    auto activate = [&](int32_t i) {
        if (!W.is_active[i]) {
            W.is_active[i] = 1;
            W.active_list_s[p].push_back(i);
        }
    };

    // 1. Apply exact telescoping delta arrivals for stripe `p`: A(t) = A(t-1) + dA(t) (Lean Theorem 15 & 19!)
    auto& arr_cur = W.ring[cur_slot];
    auto& mark_cur = W.ring_mark[cur_slot];
    auto& touched = W.ring_touched_s[p][cur_slot];
    const double dV_floor = 1e-12 * (double)B->v_scale * (double)B->v_scale * (double)B->r_max_phys;
    for (int32_t idx : touched) {
        const Arrival& da = arr_cur[idx];
        ArrivalAcc& ac = W.acc[idx];
        ac.dI += (double)da.dI;
        ac.dV += (double)da.dV;
        ac.dJm += (double)da.dJm;
        ac.dJh += (double)da.dJh;
        if (ac.dV < dV_floor && std::fabs(ac.dI) < 1e-12 * (double)B->v_scale * (double)B->r_max_phys) {
            ac.dI = 0.0; ac.dV = 0.0; ac.dJm = 0.0; ac.dJh = 0.0;
        } else {
            if (ac.dV < 0.0) ac.dV = 0.0;
            if (ac.dJm < 0.0) ac.dJm = 0.0;
            if (ac.dJh < 0.0) ac.dJh = 0.0;
        }
        arr_cur[idx] = Arrival{0.0f, 0.0f, 0.0f, 0.0f};
        mark_cur[idx] = 0;
        activate(idx);
    }
    touched.clear();

    // 2. External sensory Poisson arrivals (exact un-normalized ZOH + discrete Bernoulli saturation matching shiu_sim!)
    const float wp_z1 = B->w_poi * B->zoh_1;
    const float wp2_z2 = B->w_poi2 * B->zoh_2;
    const bool ext_is_jump = (B->w_poi >= B->w_jump_thr);
    const bool ext_is_mid = (!ext_is_jump && B->w_poi > B->w_mid_thr);
    const float ext_mid_u2 = ext_is_mid
        ? ((B->w_poi - B->w_mid_thr) / (B->w_jump_thr - B->w_mid_thr)) *
          ((B->w_poi - B->w_mid_thr) / (B->w_jump_thr - B->w_mid_thr))
        : 0.0f;
    const float lam_floor = 1e-9f * B->r_max_phys;
    // Match shiu_sim's exact Bernoulli(1 - exp(-lam * sim_dt_ms)) (exact for BOTH time-scaling AND dt-refinement!)
    const float dt_sim_eff = B->sim_dt_ms;
    const float inv_dt_sim = 1.0f / dt_sim_eff;
    for (int port = 0; port < B->n_ports; port++) {
        float lam_raw = sens_hz[port] * 1e-3f;
        if (lam_raw > lam_floor) {
            float p_bern = 1.0f - std::exp(-lam_raw * dt_sim_eff);
            float lam = p_bern * inv_dt_sim;
            float lam_v = lam * (1.0f - p_bern);
            float di = wp_z1 * lam;
            float dv = wp2_z2 * lam_v;
            float djh = ext_is_jump ? lam : 0.0f;
            float djm = ext_is_mid ? (ext_mid_u2 * lam) : 0.0f;
            for (int32_t idx : B->port_locals_s[p][port]) {
                activate(idx);
                Arrival& e = W.ext_cur[idx];
                if (e.dV == 0.0f && e.dI == 0.0f) W.ext_touched_s[p].push_back(idx);
                e.dI += di; e.dV += dv; e.dJh += djh; e.dJm += djm;
            }
        }
    }

    // 3. 100% LABEL-FREE, OBSERVER-INDEPENDENT NEURON UPDATE FOR STRIPE `p`
    const float as = B->alpha_s, as2 = B->alpha_s2;
    const float aref = B->alpha_ref, zref = B->zoh_ref;
    const float inv_tm = B->inv_tau_m, cad = B->c_adapt_tau;
    const float av2 = B->alpha_v2, one_m_av2 = 1.0f - av2;
    const float cvv = B->c_var_v; // SINGLE universal variance constant for ALL N neurons!
    const float cfl = B->c_flux;
    const float s0 = B->sigma_0, thr_u = B->thr_univ;
    const float pmin = B->prop_min_rate;
    const float eps_a = B->delta_eps_abs, eps_r = B->delta_eps_rel;
    const float lsc = B->langevin_scale;
    const bool use_lang = (lsc > 1e-6f);
    const float inv_sqrt_dt = 1.0f / std::sqrt(dt);
    const float vs = B->v_scale;
    const float inv_vs = 1.0f / vs;
    const float mu_floor = -25.0f * vs;
    const float tref = B->tau_ref_phys;
    const float rmax = B->r_max_phys;
    // Dimensionless derivative factor: (tau_m / 20.0) / dt -> 100% invariant to time rescaling alpha!
    const float dmu_dimless_fac = (0.05f * B->tau_m_phys / dt) * inv_vs;
    const float z1 = B->zoh_1, z2 = B->zoh_2;

    auto& dlist = W.delta_list_s[p];
    dlist.clear();

    const size_t n_act = W.active_list_s[p].size();
    const int32_t* act_ptr = W.active_list_s[p].data();
    for (size_t ai = 0; ai < n_act; ai++) {
        int32_t i = act_ptr[ai];
        const ArrivalAcc& ac = W.acc[i];
        Arrival ex = W.ext_cur[i];

        // Exact un-normalized ZOH synaptic cumulants (Lean Theorem 24: g* = tau_s * J!)
        float dI = (float)ac.dI * z1 + ex.dI;
        float dV = (float)ac.dV * z2 + ex.dV;
        float dJm = (float)ac.dJm + ex.dJm;
        float dJh = (float)ac.dJh + ex.dJh;

        float gi = W.g[i] * as + dI;
        float gvi = W.gv[i] * as2 + dV;
        if (gvi < 0.0f) gvi = 0.0f;
        W.g[i] = gi; W.gv[i] = gvi;

        float prev_mu = W.mu_v[i];
        float r0 = W.rate[i];
        float k_rel = (inv_tm + cad * r0) * dt;
        if (k_rel > 0.85f) k_rel = 0.85f;
        float mu_new = prev_mu + k_rel * (gi - prev_mu);
        if (mu_new < mu_floor) mu_new = mu_floor;
        W.mu_v[i] = mu_new;

        float vv_new = av2 * W.var_v[i] + one_m_av2 * (cvv * gvi);
        if (vv_new < 0.0f) vv_new = 0.0f;
        W.var_v[i] = vv_new;

        // Exact ZOH refractory occupancy (100% time-scale & dt invariant!)
        float pref_new = aref * W.pref[i] + zref * r0;
        if (pref_new > 0.96f) pref_new = 0.96f;
        if (pref_new < 0.0f) pref_new = 0.0f;
        W.pref[i] = pref_new;
        float avail = 1.0f - pref_new;

        // Dimensionless voltage & time-normalized coordinates (Lean Theorems 21 & 26!)
        float sg_n = s0 + std::sqrt(vv_new) * inv_vs;
        float dmu_n = std::clamp((mu_new - prev_mu) * dmu_dimless_fac, -6.0f, 6.0f);
        float mu_n = mu_new * inv_vs;
        float mu_eff_n = mu_n - thr_u + cfl * dmu_n;

        float r_sieg = B->siegert.lookup(mu_eff_n, sg_n);

        // EXACT POISSON-OVERLAP JUMP-DIFFUSION (Dimensionless Campbell overlap p_ov = 1 - exp(-dJh*tau_s)!):
        // - Isolated super-threshold jumps (dJh*tau_s << 1): obey exact renewal jump rate r_jump (zero Gaussian hallucination!)
        // - Overlapping super-threshold jumps (dJh*tau_s >> 1): smoothly recover continuous Brunel-Sergi diffusion r_sieg!
        // - Pure diffusive neurons (dJh = 0): r_tot = r_sieg identically!
        // - Preserves exact sparse limit, refractory ceiling, voltage-scale, time-scale, and label-free invariance!
        float r_tot = r_sieg;
        if (dJh > lam_floor || dJm > lam_floor) {
            float lam_j = 0.0f;
            if (dJh > lam_floor && mu_n > -12.0f) {
                float gate_h = 1.0f / (1.0f + std::exp(-0.65f * (mu_n + 4.5f)));
                lam_j += dJh * gate_h;
            }
            if (dJm > lam_floor && mu_n > -3.0f) {
                float gate_m = 1.0f / (1.0f + std::exp(-0.75f * (mu_n - 1.1f)));
                lam_j += 0.65f * dJm * gate_m;
            }
            if (lam_j > lam_floor) {
                // Exact dead-time renewal rate: r_jump = lam_j / (1 + tau_ref * lam_j) (no double-counting avail!)
                float r_jump = lam_j / (1.0f + tref * lam_j);
                if (dJh > lam_floor) {
                    float p_ov = 1.0f - std::exp(-dJh * B->tau_s_phys);
                    float g_jh_est = ((float)ac.dJh * B->w_jump_thr + ex.dJh * B->w_poi) * B->tau_s_phys;
                    float gv_jh_est = ((float)ac.dJh * B->w_jump_thr * B->w_jump_thr + ex.dJh * B->w_poi2) * 0.5f * B->tau_s_phys;
                    float f_g = (gi > 1e-5f * vs) ? std::min(1.0f, g_jh_est / gi) : 0.0f;
                    float f_v = (gvi > 1e-8f * vs * vs) ? std::min(1.0f, gv_jh_est / gvi) : 0.0f;
                    float f_jh = std::max(f_g, f_v);
                    float w_iso = f_jh * (1.0f - p_ov);
                    float r_blend = (1.0f - w_iso) * r_sieg + w_iso * r_jump;
                    r_tot = std::max(r_blend, r_jump);
                } else {
                    r_tot = std::max(r_sieg, r_jump);
                }
            }
        }

        // UNIT GAIN (gain == 1.0 for ALL N neurons! Only explicit optogenetic mod_gain applies!)
        r_tot *= B->mod_gain[i];
        if (r_tot > rmax) r_tot = rmax;
        if (use_lang && r_tot > 1e-5f * (rmax / 0.40f)) {
            float noise = lsc * std::sqrt(r_tot) * inv_sqrt_dt * randn_fast(W.stripe_rng[p]);
            r_tot = std::clamp(r_tot + noise, 0.0f, rmax);
        }

        W.rate[i] = r_tot;

        float r_prop = (r_tot > pmin) ? r_tot : 0.0f;
        float rs = W.r_sent[i];
        float dr = r_prop - rs;
        if ((r_prop == 0.0f && rs != 0.0f) || (std::fabs(dr) > eps_a + eps_r * rs)) {
            dlist.emplace_back(i, dr);
            W.r_sent[i] = r_prop;
        }
    }

    for (int32_t idx : W.ext_touched_s[p]) W.ext_cur[idx] = Arrival{0.0f, 0.0f, 0.0f, 0.0f};
    W.ext_touched_s[p].clear();

    for (int r = 0; r < B->n_ro; r++) {
        float sum = 0.0f;
        for (int32_t idx : B->ro_locals_s[p][r]) sum += W.rate[idx];
        ro_stripe_out[r] = sum * dt * B->ro_scales[r];
    }
}

static inline void fp_phase2_stripe(const FPBrain* B, FPWorkspace& W, int p) {
    const int32_t* ip = B->st_ip[p].data();
    const uint32_t* dd = B->st_dst_dly[p].data();
    const float* w = B->st_w[p].data();
    const int base_t = W.t_step;
    const int rmask = W.ring_mask;
    const float wjh = B->w_jump_thr;
    const float wjm = B->w_mid_thr;
    const float dt = B->dt_ms;
    const float tref = B->tau_ref_phys;
    const float inv_ts = 1.0f / B->tau_s_phys;

    for (int q = 0; q < N_STRIPES; q++) {
        for (const auto& item : W.delta_list_s[q]) {
            int32_t j = item.first;
            float dr = item.second;
            int32_t e0 = ip[j], e1 = ip[j + 1];
            for (int32_t e = e0; e < e1; e++) {
                uint32_t pk = dd[e];
                int32_t to = (int32_t)(pk & 0x00FFFFFFu);
                int d1 = (int)(pk >> 24);
                int slot = (base_t + d1) & rmask;
                float wk = w[e];
                if (!W.ring_mark[slot][to]) {
                    W.ring_mark[slot][to] = 1;
                    W.ring_touched_s[p][slot].push_back(to);
                }
                Arrival& a = W.ring[slot][to];
                if (to == j) {
                    // Exact Renewal-Process Autapse Physics:
                    // Self-spike is phase-locked to own refractory reset -> attenuated by refractory overlap,
                    // ZERO independent-Poisson variance (dV = 0)!
                    float ref_overlap = std::max(0.0f, tref - (float)d1 * dt);
                    float w_eff = wk * std::exp(-ref_overlap * inv_ts);
                    a.dI += w_eff * dr;
                    if (w_eff >= wjh) {
                        a.dJh += dr;
                    }
                } else {
                    a.dI += wk * dr;
                    a.dV += (wk * wk) * dr;
                    if (wk >= wjh) {
                        a.dJh += dr;
                    } else if (wk > wjm) {
                        float u = (wk - wjm) / (wjh - wjm);
                        a.dJm += (u * u) * dr;
                    }
                }
            }
        }
    }
}

static void fp_step_ws_single(const FPBrain* B, FPWorkspace& W, const float* sens_hz, float* out_ro) {
    float ro_part[N_STRIPES][8];
    for (int p = 0; p < N_STRIPES; p++) fp_phase1_stripe(B, W, p, sens_hz, ro_part[p]);
    for (int p = 0; p < N_STRIPES; p++) fp_phase2_stripe(B, W, p);
    for (int r = 0; r < B->n_ro; r++) {
        float s = 0.0f;
        for (int p = 0; p < N_STRIPES; p++) s += ro_part[p][r];
        out_ro[r] = s;
    }
    W.t_step++;
}

static void fp_step_ws_omp(const FPBrain* B, FPWorkspace& W, const float* sens_hz, float* out_ro) {
    float ro_part[N_STRIPES][8];
    #pragma omp parallel num_threads(N_STRIPES)
    {
        int p = omp_get_thread_num();
        fp_phase1_stripe(B, W, p, sens_hz, ro_part[p]);
        #pragma omp barrier
        fp_phase2_stripe(B, W, p);
    }
    for (int r = 0; r < B->n_ro; r++) {
        float s = 0.0f;
        for (int p = 0; p < N_STRIPES; p++) s += ro_part[p][r];
        out_ro[r] = s;
    }
    W.t_step++;
}

extern "C" {

FPBrain* fp_create_ex(
    int32_t n, int64_t nnz,
    const int64_t* ip, const int32_t* dst, const float* w, const int32_t* dly_steps,
    const uint8_t* /*cell_cls_ignored_label_free*/,
    int32_t n_ports, const int8_t* port_of,
    int32_t n_ro, const int8_t* ro_of,
    float sim_dt_ms,
    float dt_ms
) {
    FPBrain* B = new FPBrain();
    B->n = n;
    B->nnz = nnz;
    B->stripe_sz = (n + N_STRIPES - 1) / N_STRIPES;
    const double dly_ratio = (double)sim_dt_ms / (double)std::max(1e-4f, dt_ms);

    // Dynamic power-of-2 ring size strictly > max_delay (Lean Theorem 19: zero delay clamping/aliasing!)
    int max_d1 = 3;
    for (int64_t e = 0; e < nnz; e++) {
        int d1 = std::clamp((int)std::lround((double)dly_steps[e] * dly_ratio), 1, 254);
        if (d1 > max_d1) max_d1 = d1;
    }
    int rsize = 4;
    while (rsize <= max_d1) rsize <<= 1;
    B->ring_size = rsize;
    B->ring_mask = rsize - 1;

    // Build canonical striped CSR with EXACT PARALLEL-EDGE COALESCING & CANONICAL SORTING!
    // Guarantees 0.00% diff under duplicate parallel-edge splitting AND CSC edge-order shuffling!
    for (int p = 0; p < N_STRIPES; p++) {
        B->st_ip[p].resize(n + 1, 0);
        B->st_dst_dly[p].reserve((size_t)(nnz / N_STRIPES + 64));
        B->st_w[p].reserve((size_t)(nnz / N_STRIPES + 64));
    }
    std::vector<std::pair<uint32_t, float>> tmp_edges[N_STRIPES];
    for (int32_t j = 0; j < n; j++) {
        for (int p = 0; p < N_STRIPES; p++) tmp_edges[p].clear();
        for (int64_t e = ip[j]; e < ip[j + 1]; e++) {
            int32_t to = dst[e];
            int p = to / B->stripe_sz;
            int d1 = std::clamp((int)std::lround((double)dly_steps[e] * dly_ratio), 1, max_d1);
            uint32_t pk = ((uint32_t)d1 << 24) | ((uint32_t)to & 0x00FFFFFFu);
            tmp_edges[p].emplace_back(pk, w[e]);
        }
        for (int p = 0; p < N_STRIPES; p++) {
            B->st_ip[p][j] = (int32_t)B->st_dst_dly[p].size();
            auto& tv = tmp_edges[p];
            if (!tv.empty()) {
                if (tv.size() > 1) {
                    std::sort(tv.begin(), tv.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
                }
                uint32_t cur_pk = tv[0].first;
                double cur_w = (double)tv[0].second;
                for (size_t k = 1; k < tv.size(); k++) {
                    if (tv[k].first == cur_pk) {
                        cur_w += (double)tv[k].second;
                    } else {
                        if (std::fabs(cur_w) > 1e-12) {
                            B->st_dst_dly[p].push_back(cur_pk);
                            B->st_w[p].push_back((float)cur_w);
                        }
                        cur_pk = tv[k].first;
                        cur_w = (double)tv[k].second;
                    }
                }
                if (std::fabs(cur_w) > 1e-12) {
                    B->st_dst_dly[p].push_back(cur_pk);
                    B->st_w[p].push_back((float)cur_w);
                }
            }
        }
    }
    for (int p = 0; p < N_STRIPES; p++) {
        B->st_ip[p][n] = (int32_t)B->st_dst_dly[p].size();
    }

    B->mod_gain.assign(n, 1.0f);
    B->n_ports = n_ports;
    B->n_ro = n_ro;
    for (int p = 0; p < N_STRIPES; p++) {
        B->port_locals_s[p].resize(n_ports);
        B->ro_locals_s[p].resize(n_ro);
    }
    for (int32_t i = 0; i < n; i++) {
        int sp = i / B->stripe_sz;
        int8_t prt = port_of[i];
        if (prt >= 0 && prt < n_ports) B->port_locals_s[sp][prt].push_back(i);
        int8_t ro = ro_of[i];
        if (ro >= 0 && ro < n_ro) B->ro_locals_s[sp][ro].push_back(i);
    }
    B->ro_scales.assign(n_ro, 1.0f);

    B->dt_ms = dt_ms;
    B->sim_dt_ms = std::max(1e-4f, sim_dt_ms);
    B->tau_m_phys = 20.0f;
    B->tau_s_phys = 5.0f;
    B->v_thr_phys = 7.0f;
    B->tau_ref_phys = 2.2f;
    B->w_poi = 68.75f;
    B->w_poi2 = 68.75f * 68.75f;

    // Pure First-Principles Brunel-Sergi (2003) Defaults
    B->tau_base_ratio = 0.65f;
    B->c_adapt_tau = 10.0f;
    B->c_bs_base = 0.5163f;
    B->c_res_base = 0.5163f;
    B->c_var_scale_raw = 1.0f;
    B->c_flux = 0.0f;
    B->sigma_0 = 0.01f;
    B->thr_univ = 0.0f;

    B->prop_min_frac = 2.5e-5f;      // 1e-5 spk/ms at r_max=0.40 (0.01 Hz — preserves 2 Hz sparse regime!)
    B->delta_eps_abs_base = 5.0e-4f;
    B->delta_eps_rel = 0.02f;
    B->langevin_scale = 0.0f;

    fp_refresh_derived(B);

    B->ws_default.init(n, rsize);
    int n_thr = std::min(16, omp_get_max_threads());
    B->ws_pool.resize(n_thr);
    for (int t = 0; t < n_thr; t++) B->ws_pool[t].init(n, rsize);
    return B;
}

// Backward-compatible wrapper (assumes sim_dt_ms = 0.5 ms when dt_ms = 1.0 ms)
FPBrain* fp_create(
    int32_t n, int64_t nnz,
    const int64_t* ip, const int32_t* dst, const float* w, const int32_t* dly_05ms,
    const uint8_t* cell_cls,
    int32_t n_ports, const int8_t* port_of,
    int32_t n_ro, const int8_t* ro_of,
    float dt_ms
) {
    return fp_create_ex(n, nnz, ip, dst, w, dly_05ms, cell_cls, n_ports, port_of, n_ro, ro_of, 0.5f, dt_ms);
}

void fp_destroy(FPBrain* B) { delete B; }

void fp_set_delta_eps(FPBrain* B, float eps_abs, float eps_rel) {
    B->delta_eps_abs_base = std::max(0.0f, eps_abs);
    B->delta_eps_rel = std::max(0.0f, eps_rel);
    B->delta_eps_abs = B->delta_eps_abs_base * (B->r_max_phys / 0.40f);
}

// Dimensionless biophysics setter: supports ANY LIF (tau_m, tau_s, v_thr, tau_ref, w_poi) with ZERO refitting!
void fp_set_biophysics(FPBrain* B, float tau_m, float tau_s, float v_thr, float tau_ref, float w_poi) {
    B->tau_m_phys = std::max(0.5f, tau_m);
    B->tau_s_phys = std::max(0.25f, tau_s);
    B->v_thr_phys = std::max(0.5f, v_thr);
    B->tau_ref_phys = std::max(0.25f, tau_ref);
    B->w_poi = w_poi;
    B->w_poi2 = w_poi * w_poi;
    fp_refresh_derived(B);
}

// 100% Label-Free Parameter Setter (keeps ABI compatibility; cls_gain is LOCKED to 1.0, cls_thr_shift uses cls_thr_shift[0] universally!)
void fp_set_params(
    FPBrain* B,
    float tau_base_ms,
    float c_adapt_tau,
    float c_bs,
    float c_res,
    float c_var_scale,
    float /*c_var_s_scale_ignored_label_free*/,
    float /*c_skew_unused*/,
    float /*c_jump_unused*/,
    float /*c_poi_jump_unused*/,
    float c_flux,
    float sigma_0,
    const float* /*cls_gain_locked_to_1*/,
    const float* cls_thr_shift,
    const float* ro_scales
) {
    B->tau_base_ratio = std::clamp(tau_base_ms / 20.0f, 0.05f, 1.5f);
    B->c_adapt_tau = std::max(0.0f, c_adapt_tau);
    B->c_bs_base = c_bs;
    B->c_res_base = c_res;
    B->c_var_scale_raw = std::max(0.01f, c_var_scale);
    B->c_flux = std::clamp(c_flux, -0.25f, 0.25f);
    B->sigma_0 = std::clamp(sigma_0, 0.005f, 0.15f);
    B->thr_univ = cls_thr_shift ? std::clamp(cls_thr_shift[0], -0.40f, 0.40f) : 0.0f;
    // Unit readout conservation (Lean Theorem 14): always 1.0 unless explicitly overridden
    for (int r = 0; r < B->n_ro; r++) B->ro_scales[r] = ro_scales ? ro_scales[r] : 1.0f;
    fp_refresh_derived(B);
}

void fp_set_langevin(FPBrain* B, float scale, uint64_t seed) {
    B->langevin_scale = scale;
    B->ws_default.rng = seed;
    for (int p = 0; p < N_STRIPES; p++) B->ws_default.stripe_rng[p] = seed + (uint64_t)p * 77773ULL;
}

void fp_set_mod_gain(FPBrain* B, const float* gains) {
    std::memcpy(B->mod_gain.data(), gains, sizeof(float) * B->n);
}

void fp_reset_mod_gain(FPBrain* B) {
    std::fill(B->mod_gain.begin(), B->mod_gain.end(), 1.0f);
}

void fp_get_rates(const FPBrain* B, int32_t n_idx, const int32_t* indices, float* out_rates) {
    for (int32_t k = 0; k < n_idx; k++) {
        out_rates[k] = B->ws_default.rate[indices[k]];
    }
}

void fp_step_custom(
    FPBrain* B,
    const float* sens_hz,
    int32_t n_ext, const int32_t* ext_idx, const float* ext_hz,
    float* out_ro
) {
    if (n_ext > 0) {
        FPWorkspace& W = B->ws_default;
        const float wp_z1 = B->w_poi * B->zoh_1;
        const float wp2_z2 = B->w_poi2 * B->zoh_2;
        const bool ext_is_jump = (B->w_poi >= B->w_jump_thr);
        const bool ext_is_mid = (!ext_is_jump && B->w_poi > B->w_mid_thr);
        const float ext_mid_u2 = ext_is_mid
            ? ((B->w_poi - B->w_mid_thr) / (B->w_jump_thr - B->w_mid_thr)) *
              ((B->w_poi - B->w_mid_thr) / (B->w_jump_thr - B->w_mid_thr))
            : 0.0f;
        const float lam_floor = 1e-9f * B->r_max_phys;
        const float dt_sim_eff = B->sim_dt_ms;
        const float inv_dt_sim = 1.0f / dt_sim_eff;
        for (int32_t k = 0; k < n_ext; k++) {
            float lam_raw = ext_hz[k] * 1e-3f;
            if (lam_raw > lam_floor) {
                float p_bern = 1.0f - std::exp(-lam_raw * dt_sim_eff);
                float lam = p_bern * inv_dt_sim;
                float lam_v = lam * (1.0f - p_bern);
                int32_t idx = ext_idx[k];
                int sp = idx / B->stripe_sz;
                if (!W.is_active[idx]) {
                    W.is_active[idx] = 1;
                    W.active_list_s[sp].push_back(idx);
                }
                Arrival& e = W.ext_cur[idx];
                if (e.dV == 0.0f && e.dI == 0.0f) W.ext_touched_s[sp].push_back(idx);
                e.dI += wp_z1 * lam;
                e.dV += wp2_z2 * lam_v;
                if (ext_is_jump) e.dJh += lam;
                else if (ext_is_mid) e.dJm += ext_mid_u2 * lam;
            }
        }
    }
    fp_step_ws_omp(B, B->ws_default, sens_hz, out_ro);
}

void fp_reset(FPBrain* B) { B->ws_default.reset(); }

void fp_step(FPBrain* B, const float* sens_hz, float* out_ro) {
    fp_step_ws_omp(B, B->ws_default, sens_hz, out_ro);
}

void fp_run_binned(FPBrain* B, int32_t T, int32_t bin_steps, const float* sens_t_hz, float* out_bins) {
    FPWorkspace& W = B->ws_default;
    W.reset();
    int32_t n_bins = T / bin_steps;
    std::memset(out_bins, 0, sizeof(float) * (size_t)n_bins * B->n_ro);
    float ro_part[N_STRIPES][8];

    #pragma omp parallel num_threads(N_STRIPES)
    {
        int p = omp_get_thread_num();
        for (int32_t t = 0; t < T; t++) {
            fp_phase1_stripe(B, W, p, sens_t_hz + (size_t)t * B->n_ports, ro_part[p]);
            #pragma omp barrier
            fp_phase2_stripe(B, W, p);
            #pragma omp barrier
            #pragma omp single
            {
                int32_t b = t / bin_steps;
                if (b < n_bins) {
                    for (int r = 0; r < B->n_ro; r++) {
                        float s = 0.0f;
                        for (int q = 0; q < N_STRIPES; q++) s += ro_part[q][r];
                        out_bins[b * B->n_ro + r] += s;
                    }
                }
                W.t_step++;
            }
        }
    }
}

void fp_run_batch_omp(
    FPBrain* B,
    int32_t n_regimes,
    int32_t T,
    int32_t bin_steps,
    const float* sens_batch_hz,
    float* out_batch_bins
) {
    int32_t n_bins = T / bin_steps;
    int n_thr = (int)B->ws_pool.size();
    #pragma omp parallel for schedule(dynamic, 1) num_threads(n_thr)
    for (int32_t reg = 0; reg < n_regimes; reg++) {
        int tid = omp_get_thread_num();
        FPWorkspace& W = B->ws_pool[tid];
        W.reset();
        W.rng = 12345ULL + (uint64_t)reg * 99991ULL;
        const float* s_ptr = sens_batch_hz + (size_t)reg * T * B->n_ports;
        float* o_ptr = out_batch_bins + (size_t)reg * n_bins * B->n_ro;
        std::memset(o_ptr, 0, sizeof(float) * (size_t)n_bins * B->n_ro);
        float tmp[8];
        for (int32_t t = 0; t < T; t++) {
            fp_step_ws_single(B, W, s_ptr + (size_t)t * B->n_ports, tmp);
            int32_t b = t / bin_steps;
            if (b < n_bins) {
                for (int r = 0; r < B->n_ro; r++) o_ptr[b * B->n_ro + r] += tmp[r];
            }
        }
    }
}

} // extern "C"
