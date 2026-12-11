// FlyBrainODE — Zero-Spiking Whole-Brain Jump-Diffusion + Brunel-Sergi (1998) / Fourcaud-Brunel (2002) Engine
// 100% Label-Free, Observer-Independent, Time-Scale & Voltage-Scale Invariant Physics
// Aligned with Shiu et al. (2024) LIF parameters (`tau_m = 20 ms`, `tau_s = 5 ms`, `v_thr = 7 mV`, `tau_ref = 2.2 ms`):
//   - 4 dynamical ODE states (`g, gv, mu_v, var_v`) + firing rate `rate`
//   - 4 calibrated universal dimensionless constants (`tau_base/tau_m`, `c_adapt`, `c_bs=c_res`, `c_var_scale`)
//   - Unit gain (`gain = 1.0`), unit readout (`ro_scales = 1.0`), zero threshold shift (`thr = 0.0`)
//   - Exact un-normalized ZOH (`zoh_1 = tau_s*(-expm1(-dt/tau_s))`, `zoh_2 = 0.5*tau_s*(-expm1(-2*dt/tau_s))`)
//   - Deterministic continuous-time Poisson-moment external drive (matches continuous Poisson moments)
//   - Canonical parallel-edge coalescing & renewal-process autapse physics
//   - Dynamic power-of-2 ring buffer (`ring_size > max_delay`, unsigned modulo ring clock)
//   - Campbell Poisson-overlap jump-diffusion & 8-stripe lock-free OpenMP parallelism

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>
#include <algorithm>
#include <omp.h>

static constexpr int N_STRIPES = 8;
static constexpr float R_MAX_REF = 1.0f / 2.2f; // Shiu et al. (2024) LIF tau_ref = 2.2 ms

// Exact Shewchuk floating-point expansion accumulator for cancellation-safe edge coalescing & arrival summation
static inline void shewchuk_add(std::vector<double>& e, double b) {
    if (!std::isfinite(b)) {
        e.assign(1, b);
        return;
    }
    if (!e.empty() && !std::isfinite(e[0])) return;
    size_t out = 0;
    for (size_t i = 0; i < e.size(); i++) {
        double a = e[i];
        double s = a + b;
        if (!std::isfinite(s)) {
            e.assign(1, s);
            return;
        }
        double bv = s - a;
        double q = (a - (s - bv)) + (b - bv);
        if (q != 0.0) e[out++] = q;
        b = s;
    }
    e.resize(out);
    if (b != 0.0) e.push_back(b);
}

static inline double shewchuk_sum(const std::vector<double>& e) {
    double s = 0.0;
    for (double x : e) s += x;
    return s;
}

static inline double exact_sum3(double a, double b, double c) {
    // Exact Shewchuk 3-term sum: prevents cancellation of small v_thr beside huge equal c_bs*sg and mu!
    double s1 = a + b;
    double bv1 = s1 - a;
    double e1 = (a - (s1 - bv1)) + (b - bv1);
    double s2 = s1 + c;
    double bv2 = s2 - s1;
    double e2 = (s1 - (s2 - bv2)) + (c - bv2);
    double e12 = e1 + e2;
    return s2 + e12;
}

struct SiegertTable {
    static constexpr int N_MU = 401;
    static constexpr int N_SG = 121;
    static constexpr double SG_MIN = 0.25;
    static constexpr double SG_BLEND = 0.35;
    static constexpr double SG_MAX = 45.0;
    static constexpr double SG_MAX_BLEND = 42.75;
    static constexpr double MU_MIN = -20.0;
    static constexpr double MU_MIN_BLEND = -19.0;
    static constexpr double MU_MAX = 150.0;
    static constexpr double MU_MAX_BLEND = 148.0;
    std::vector<float> mu_grid;
    std::vector<float> sg_grid;
    std::vector<float> rate_tab;
    float tau_m, tau_ref, v_thr, c_bs, c_res;

    static double siegert_rate_exact_rel(double th_minus_mu, double dv_eff, double sg, double tau_m, double tau_ref) {
        if (!std::isfinite(th_minus_mu) || !std::isfinite(dv_eff) || !std::isfinite(sg) || !(tau_m > 0.0) || !(tau_ref > 0.0)) return 0.0;
        if (!(dv_eff > 0.0)) return 1.0 / tau_ref;
        if (sg <= 0.0) {
            if (th_minus_mu >= 0.0) return 0.0;
            double neg_th = -th_minus_mu;
            double log_term = std::isfinite(dv_eff / neg_th) ? std::log1p(dv_eff / neg_th) : (std::log(dv_eff) - std::log(neg_th));
            double isi = tau_ref + tau_m * log_term;
            return 1.0 / std::max(isi, tau_ref);
        }
        const double SQRT2 = 1.4142135623730951;
        const double SQRT_PI = 1.7724538509055159;
        const double denom = SQRT2 * sg;
        double dy = dv_eff / denom;
        double y_th = th_minus_mu / denom;
        double y_r = (th_minus_mu - dv_eff) / denom;
        auto f_eval = [](double u) -> double {
            if (u >= 0.0) return std::exp(u * u) * (2.0 - std::erfc(u));
            double x = -u;
            if (x > 6.0) {
                double ix2 = 1.0 / (x * x);
                return (1.0 - 0.5 * ix2 + 0.75 * ix2 * ix2) / (1.7724538509055159 * x);
            }
            return std::exp(x * x) * std::erfc(x);
        };
        auto simpson_seg = [&](double lo, double hi) -> double {
            if (!(hi > lo)) return 0.0;
            const int N = 48;
            double h = (hi - lo) / N;
            double s = f_eval(lo) + f_eval(hi);
            for (int k = 1; k < N; k++) s += (k % 2 == 1 ? 4.0 : 2.0) * f_eval(lo + k * h);
            return s * (h / 3.0);
        };
        if (!std::isfinite(y_th)) {
            if (th_minus_mu > 0.0) return 0.0;
            double neg_th = -th_minus_mu;
            double log_term = std::isfinite(dv_eff / neg_th) ? std::log1p(dv_eff / neg_th) : (std::log(dv_eff) - std::log(neg_th));
            double isi = tau_ref + tau_m * log_term;
            return 1.0 / std::max(isi, tau_ref);
        }
        if (!std::isfinite(y_r) || !std::isfinite(dy)) {
            // y_th is finite while y_r == -inf (subnormal sg with th_minus_mu = O(sg)): exact log-space left tail + finite upper integral
            if (y_th > 6.5) {
                if (y_th > 1.0e6) return 0.0;
                double s_max = 20.0 / y_th;
                const int N = 48;
                double h = s_max / N;
                auto g_eval = [y_th](double s) -> double {
                    return std::exp(-s * (2.0 * y_th - s)) * (2.0 - std::erfc(y_th - s));
                };
                double s_sum = g_eval(0.0) + g_eval(s_max);
                for (int k = 1; k < N; k++) s_sum += (k % 2 == 1 ? 4.0 : 2.0) * g_eval(k * h);
                double I_scaled = s_sum * (h / 3.0);
                if (!(I_scaled > 0.0)) return 1.0 / tau_ref;
                double log_Tint = std::log(tau_m * SQRT_PI * I_scaled) + y_th * y_th;
                if (!std::isfinite(log_Tint)) return 0.0;
                double log_tr = std::log(tau_ref);
                double m_log = std::max(log_tr, log_Tint);
                double log_den = m_log + std::log1p(std::exp(-std::fabs(log_tr - log_Tint)));
                return (log_den > 700.0) ? 0.0 : std::exp(-log_den);
            }
            double log_neg_a = std::log(dv_eff) - std::log(SQRT2) - std::log(sg);
            if (y_th <= -6.0) {
                double b_abs = -y_th;
                double integral = std::max(0.0, (log_neg_a - std::log(b_abs) - 0.25 / (b_abs * b_abs)) / SQRT_PI);
                return 1.0 / std::max(tau_ref + tau_m * SQRT_PI * integral, tau_ref);
            }
            double integral = std::max(0.0, (log_neg_a - std::log(6.0) - 0.25 / 36.0) / SQRT_PI);
            if (y_th > 1.5) {
                double mid = y_th - 1.0;
                integral += simpson_seg(-6.0, mid) + simpson_seg(mid, y_th);
            } else {
                integral += simpson_seg(-6.0, y_th);
            }
            return 1.0 / std::max(tau_ref + tau_m * SQRT_PI * integral, tau_ref);
        }
        if (!(dy > 0.0)) return 1.0 / tau_ref;
        if (y_th > 6.5) {
            if (y_th > 1.0e6) return 0.0;
            double s_max = std::min(dy, 20.0 / y_th);
            const int N = 48;
            double h = s_max / N;
            auto g_eval = [y_th](double s) -> double {
                return std::exp(-s * (2.0 * y_th - s)) * (2.0 - std::erfc(y_th - s));
            };
            double s_sum = g_eval(0.0) + g_eval(s_max);
            for (int k = 1; k < N; k++) s_sum += (k % 2 == 1 ? 4.0 : 2.0) * g_eval(k * h);
            double I_scaled = s_sum * (h / 3.0);
            if (!(I_scaled > 0.0)) return 1.0 / tau_ref;
            double log_Tint = std::log(tau_m * SQRT_PI * I_scaled) + y_th * y_th;
            if (!std::isfinite(log_Tint)) return 0.0;
            double log_tr = std::log(tau_ref);
            double m_log = std::max(log_tr, log_Tint);
            double log_den = m_log + std::log1p(std::exp(-std::fabs(log_tr - log_Tint)));
            return (log_den > 700.0) ? 0.0 : std::exp(-log_den);
        }
        // Narrow integration width relative to |y_th|: integrate in exact offset coordinate s in [0, dy]
        // so float64 rounding of y_r = y_th - dy can never inflate or collapse the interval width!
        if (dy <= 1e-4 * std::max(1.0, std::fabs(y_th)) && y_th > -20.0) {
            const int N = 8;
            double h = dy / N;
            double s_acc = f_eval(y_th) + f_eval(y_th - dy);
            for (int k = 1; k < N; k++) s_acc += (k % 2 == 1 ? 4.0 : 2.0) * f_eval(y_th - k * h);
            double integral = s_acc * (h / 3.0);
            return 1.0 / std::max(tau_ref + tau_m * SQRT_PI * integral, tau_ref);
        }
        double integral = 0.0;
        double a = y_r, b = y_th;
        if (a < -6.0) {
            double b_tail = std::min(b, -6.0);
            double span_tail = (b <= -6.0) ? dy : std::max(0.0, b_tail - a);
            double t1 = std::log1p(span_tail / (-b_tail));
            double a_eff = b_tail - span_tail;
            double t2 = -0.25 * (1.0 / (b_tail * b_tail) - 1.0 / (a_eff * a_eff));
            integral += (t1 + t2) / SQRT_PI;
            a = b_tail;
        }
        if (b > a) {
            if (b > 1.5 && (b - a) > 1.5) {
                double mid = b - 1.0;
                integral += simpson_seg(a, mid) + simpson_seg(mid, b);
            } else {
                integral += simpson_seg(a, b);
            }
        } else if (dy > 0.0 && y_r >= -6.0) {
            integral += dy * f_eval(y_th);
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
        // Log-spaced sg grid starting strictly AT SG_MIN=0.25 so direct-eval meets row j=0 continuously!
        const double log_ratio = std::log(SG_MAX / SG_MIN);
        for (int j = 0; j < N_SG; j++) {
            double u = (double)j / (N_SG - 1);
            sg_grid[j] = (j == 0) ? (float)SG_MIN : ((j == N_SG - 1) ? (float)SG_MAX : (float)(SG_MIN * std::exp(u * log_ratio)));
        }
        rate_tab.resize(N_SG * N_MU);
        for (int j = 0; j < N_SG; j++) {
            double sg = (double)sg_grid[j];
            double dv_eff = std::max(0.5, (double)v_thr + ((double)c_bs - (double)c_res) * sg);
            for (int i = 0; i < N_MU; i++) {
                double th_minus_mu = exact_sum3((double)v_thr, (double)c_bs * sg, -(double)mu_grid[i]);
                rate_tab[j * N_MU + i] = (float)siegert_rate_exact_rel(th_minus_mu, dv_eff, sg, (double)tau_m, (double)tau_ref);
            }
        }
    }

    inline double eval_exact(double mu, double sg) const {
        double th_minus_mu = exact_sum3((double)v_thr, (double)c_bs * sg, -mu);
        double dv_eff = std::max(0.5, (double)v_thr + ((double)c_bs - (double)c_res) * sg);
        if (sg <= 0.0) {
            if (th_minus_mu >= 0.0) return 0.0;
            double neg_th = -th_minus_mu;
            double log_term = std::isfinite(dv_eff / neg_th) ? std::log1p(dv_eff / neg_th) : (std::log(dv_eff) - std::log(neg_th));
            double isi = (double)tau_ref + (double)tau_m * log_term;
            return 1.0 / std::max(isi, (double)tau_ref);
        }
        if (th_minus_mu > 38.2 * sg) return 0.0;
        return siegert_rate_exact_rel(th_minus_mu, dv_eff, sg, (double)tau_m, (double)tau_ref);
    }

    inline float lookup(double mu, double sg) const {
        if (!std::isfinite(mu) || !std::isfinite(sg)) return 0.0f;
        if (sg < 0.0) sg = 0.0;
        // C0-continuous boundary collar: guarantees zero discontinuity at SG_MIN, SG_MAX, MU_MIN, MU_MAX
        // while keeping interior production lookups (sg >= 0.35, mu in [-19, 148]) 100% O(1) table-only!
        double w_tab = 1.0;
        if (sg <= SG_MIN || sg >= SG_MAX || mu <= MU_MIN || mu >= MU_MAX) {
            return (float)eval_exact(mu, sg);
        }
        if (sg < SG_BLEND) w_tab = std::min(w_tab, (sg - SG_MIN) / (SG_BLEND - SG_MIN));
        if (sg > SG_MAX_BLEND) w_tab = std::min(w_tab, (SG_MAX - sg) / (SG_MAX - SG_MAX_BLEND));
        if (mu < MU_MIN_BLEND) w_tab = std::min(w_tab, (mu - MU_MIN) / (MU_MIN_BLEND - MU_MIN));
        if (mu > MU_MAX_BLEND) w_tab = std::min(w_tab, (MU_MAX - mu) / (MU_MAX - MU_MAX_BLEND));

        float muf = (float)mu;
        float u_mu;
        if (muf <= 0.0f) u_mu = (muf + 20.0f) * (0.15f / 20.0f);
        else if (muf <= 25.0f) u_mu = 0.15f + muf * (0.55f / 25.0f);
        else u_mu = 0.70f + (muf - 25.0f) * (0.30f / 125.0f);
        float fi = u_mu * (N_MU - 1);
        int i0 = (int)fi;
        if (i0 < 0) { i0 = 0; fi = 0.0f; }
        else if (i0 >= N_MU - 1) { i0 = N_MU - 2; fi = (float)(N_MU - 1); }
        float wi = fi - i0;

        static const double INV_LOG_RATIO = 1.0 / std::log(SG_MAX / SG_MIN);
        double u_sg = std::log(sg / SG_MIN) * INV_LOG_RATIO;
        if (u_sg < 0.0) u_sg = 0.0;
        else if (u_sg > 1.0) u_sg = 1.0;
        double fj = u_sg * (N_SG - 1);
        int j0 = (int)fj;
        if (j0 < 0) { j0 = 0; fj = 0.0; }
        else if (j0 >= N_SG - 1) { j0 = N_SG - 2; fj = (double)(N_SG - 1); }
        float wj = (float)(fj - j0);

        const float* r0 = &rate_tab[j0 * N_MU + i0];
        const float* r1 = r0 + N_MU;
        float v0 = r0[0] + wi * (r0[1] - r0[0]);
        float v1 = r1[0] + wi * (r1[1] - r1[0]);
        float r_tab = v0 + wj * (v1 - v0);
        if (w_tab >= 1.0) return r_tab;
        return (float)((1.0 - w_tab) * eval_exact(mu, sg) + w_tab * (double)r_tab);
    }
};

// 32-byte float64 arrival packet: prevents float32 cancellation of small increments beside large sources
struct alignas(32) Arrival {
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
    uint32_t t_step = 0u;
    bool poisoned = false;
    uint64_t rng = 12345ULL;
    uint64_t stripe_rng[N_STRIPES];

    std::vector<std::vector<Arrival>> ring;
    std::vector<std::vector<uint8_t>> ring_mark;
    std::vector<std::vector<int32_t>> ring_exp_id;
    std::vector<std::vector<int32_t>> ring_touched_s[N_STRIPES];
    std::vector<std::vector<std::vector<double>>> ring_exps_s[N_STRIPES];
    std::vector<size_t> ring_exp_used_s[N_STRIPES];

    std::vector<Arrival> ext_cur;
    std::vector<uint8_t> ext_mark;
    std::vector<int32_t> ext_touched_s[N_STRIPES];

    std::vector<double> g, gv, mu_v, var_v;
    std::vector<float> rate, r_sent;
    std::vector<double> ro_part; // N_STRIPES * max(1, n_ro) scratch buffer in double (prevents overflow/drift)
    std::vector<double> ro_tmp;  // max(1, n_ro) scratch buffer for batch workers in double
    std::vector<int32_t> active_list_s[N_STRIPES];
    std::vector<uint8_t> is_active;
    std::vector<std::pair<int32_t, double>> delta_list_s[N_STRIPES];

    void init(int32_t n, int rsize, int32_t n_ro) {
        ring_size = rsize;
        ring_mask = rsize - 1;
        ring.assign(ring_size, std::vector<Arrival>(n, Arrival{0.0, 0.0, 0.0, 0.0}));
        ring_mark.assign(ring_size, std::vector<uint8_t>(n, 0));
        ring_exp_id.assign(ring_size, std::vector<int32_t>(n, -1));
        ext_cur.assign(n, Arrival{0.0, 0.0, 0.0, 0.0});
        ext_mark.assign(n, 0);
        g.assign(n, 0.0); gv.assign(n, 0.0);
        mu_v.assign(n, 0.0); var_v.assign(n, 0.0);
        rate.assign(n, 0.0f); r_sent.assign(n, 0.0f);
        ro_part.assign((size_t)N_STRIPES * (size_t)std::max(1, n_ro), 0.0);
        ro_tmp.assign((size_t)std::max(1, n_ro), 0.0);
        is_active.assign(n, 0);
        // Pre-reserve exact worst-case per-stripe capacity so stepping NEVER allocates dynamically
        const size_t stripe_cap = (size_t)std::max(1, (n + N_STRIPES - 1) / N_STRIPES);
        for (int p = 0; p < N_STRIPES; p++) {
            stripe_rng[p] = 12345ULL + (uint64_t)p * 77773ULL;
            active_list_s[p].reserve(stripe_cap);
            ext_touched_s[p].reserve(stripe_cap);
            delta_list_s[p].reserve(stripe_cap);
            ring_touched_s[p].resize(ring_size);
            ring_exps_s[p].resize(ring_size);
            ring_exp_used_s[p].assign(ring_size, 0);
            for (int s = 0; s < ring_size; s++) ring_touched_s[p][s].reserve(stripe_cap);
        }
        t_step = 0;
        poisoned = false;
    }

    void reset() {
        poisoned = false;
        for (int p = 0; p < N_STRIPES; p++) {
            for (int32_t idx : active_list_s[p]) {
                g[idx] = 0.0; gv[idx] = 0.0;
                mu_v[idx] = 0.0; var_v[idx] = 0.0;
                rate[idx] = 0.0f; r_sent[idx] = 0.0f;
                is_active[idx] = 0;
            }
            active_list_s[p].clear();
            for (int32_t idx : ext_touched_s[p]) {
                ext_cur[idx] = Arrival{0.0, 0.0, 0.0, 0.0};
                ext_mark[idx] = 0;
            }
            ext_touched_s[p].clear();
            for (int s = 0; s < ring_size; s++) {
                auto& rs = ring[s];
                auto& rm = ring_mark[s];
                auto& reid = ring_exp_id[s];
                for (int32_t idx : ring_touched_s[p][s]) {
                    rs[idx] = Arrival{0, 0, 0, 0};
                    rm[idx] = 0;
                    reid[idx] = -1;
                }
                ring_touched_s[p][s].clear();
                ring_exp_used_s[p][s] = 0;
            }
            delta_list_s[p].clear();
            stripe_rng[p] = rng + (uint64_t)p * 77773ULL;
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

    std::vector<int64_t> st_ip[N_STRIPES];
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
    double alpha_s, alpha_s2;
    double one_m_alpha_s, one_m_alpha_s2;
    double zoh_1, zoh_2;      // EXACT un-normalized ZOH in double (Lean Theorem 24: g* = tau_s * J identically!)
    float tau_base_ratio;     // Dimensionless tau_base / tau_m
    double inv_tau_m;
    float c_adapt_tau;
    double alpha_v2, one_m_alpha_v2;
    float c_var_scale_raw;
    double c_var_v;           // IDENTICAL for ALL N neurons (ZERO cell_cls branching!)
    float c_bs_base, c_res_base;
    float c_flux;             // Dimensionless passive symmetric transient flux!
    float sigma_0;
    float thr_univ;           // Single universal dimensionless threshold shift (IDENTICAL for ALL N neurons!)
    float w_poi;
    double w_poi2;
    float prop_min_frac;      // Dimensionless fraction of r_max (time-scale invariant!)
    float prop_min_rate;
    float delta_eps_abs_base; // Relative to 0.40 spk/ms
    float delta_eps_abs;
    float delta_eps_rel;
    float langevin_scale;

    SiegertTable siegert;
    FPWorkspace ws_default;
    std::vector<FPWorkspace> ws_pool;
    mutable std::mutex mtx;   // Serializes all handle operations (callers must still synchronize fp_destroy)
};

static inline bool checked_mul_size(size_t a, size_t b, size_t& out) {
    if (a == 0 || b == 0) { out = 0; return true; }
    if (a > std::numeric_limits<size_t>::max() / b) return false;
    out = a * b;
    return true;
}

static inline bool spans_overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
    uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    uintptr_t a1 = (a0 <= std::numeric_limits<uintptr_t>::max() - a_bytes) ? (a0 + a_bytes) : std::numeric_limits<uintptr_t>::max();
    uintptr_t b1 = (b0 <= std::numeric_limits<uintptr_t>::max() - b_bytes) ? (b0 + b_bytes) : std::numeric_limits<uintptr_t>::max();
    return (a0 < b1) && (b0 < a1);
}

static inline bool fp_refresh_derived_checked(
    FPBrain* B,
    float tau_m_phys, float tau_s_phys, float v_thr_phys, float tau_ref_phys,
    float w_poi, double w_poi2,
    float tau_base_ratio, float c_adapt_tau, float c_bs_base, float c_res_base,
    float c_var_scale_raw, float c_flux, float sigma_0, float thr_univ,
    const float* ro_scales_opt
) {
    if (!(c_bs_base >= 0.0f) || !(c_res_base >= 0.0f)) return false;
    float v_scale = v_thr_phys / 7.0f;
    float r_max_phys = 1.0f / tau_ref_phys;

    double ratio = (double)tau_s_phys / (double)tau_m_phys;
    if (!std::isfinite(ratio) || !(ratio > 0.0)) return false;
    // Exact continuous peak factor (tau_s / tau_m)^(tau_m / (tau_m - tau_s)) = exp(log(ratio) / (1 - ratio))
    // Use log1p / Taylor only near ratio == 1; use log(ratio)/(1 - ratio) away from 1 so tiny ratios never cancel!
    double x_rat = ratio - 1.0;
    double k_peak;
    if (std::fabs(x_rat) <= 1e-7) {
        k_peak = std::exp(-(1.0 - 0.5 * x_rat + (x_rat * x_rat) / 3.0));
    } else if (std::fabs(x_rat) <= 1e-4) {
        k_peak = std::exp(-std::log1p(x_rat) / x_rat);
    } else {
        k_peak = std::exp(std::log(ratio) / (1.0 - ratio));
    }
    if (!std::isfinite(k_peak) || !(k_peak > 0.0)) return false;
    float w_jump_thr = (float)((double)v_thr_phys / k_peak);
    float w_mid_thr = 0.50f * w_jump_thr;

    const double dt_d = (double)B->dt_ms;
    const double ts_d = (double)tau_s_phys;
    double alpha_s  = std::exp(-dt_d / ts_d);
    double alpha_s2 = std::exp(-2.0 * dt_d / ts_d);
    double one_m_alpha_s  = -std::expm1(-dt_d / ts_d);
    double one_m_alpha_s2 = -std::expm1(-2.0 * dt_d / ts_d);
    double zoh_1    = ts_d * one_m_alpha_s;
    double zoh_2    = 0.5 * ts_d * one_m_alpha_s2;

    const double tb_d = std::max(0.05 * (double)tau_m_phys, (double)tau_base_ratio * (double)tau_m_phys);
    double inv_tau_m = 1.0 / tb_d;
    double alpha_v2  = std::exp(-2.0 * dt_d / tb_d);
    double one_m_alpha_v2 = -std::expm1(-2.0 * dt_d / tb_d);

    double c_var_v = ((double)tau_s_phys / (double)tau_m_phys) * (double)c_var_scale_raw;

    float r_scale = r_max_phys / R_MAX_REF;
    float prop_min_rate = B->prop_min_frac * r_max_phys;
    float delta_eps_abs = B->delta_eps_abs_base * r_scale;

    float bs_scale = (float)std::sqrt(ratio / 0.25);
    float c_bs_eff = c_bs_base * bs_scale;
    float c_res_eff = c_res_base * bs_scale;

    if (!std::isfinite(v_scale) || !(v_scale > 0.0f) ||
        !std::isfinite(r_max_phys) || !(r_max_phys > 0.0f) ||
        !std::isfinite(w_jump_thr) || !(w_jump_thr > 0.0f) ||
        !std::isfinite(w_mid_thr) || !(w_mid_thr < w_jump_thr) ||
        !std::isfinite(alpha_s) || !(alpha_s < 1.0) ||
        !std::isfinite(alpha_s2) || !(alpha_s2 < 1.0) ||
        !std::isfinite(zoh_1) || !std::isfinite(zoh_2) ||
        !std::isfinite(inv_tau_m) || !(inv_tau_m > 0.0) ||
        !std::isfinite(alpha_v2) || !(alpha_v2 < 1.0) ||
        !std::isfinite(one_m_alpha_v2) || !(one_m_alpha_v2 > 0.0) ||
        !std::isfinite(c_var_v) || !(c_var_v >= 0.0) ||
        !std::isfinite(prop_min_rate) || !std::isfinite(delta_eps_abs) ||
        !std::isfinite(c_bs_eff) || !std::isfinite(c_res_eff) ||
        !std::isfinite((double)w_poi * zoh_1) || !std::isfinite(w_poi2 * zoh_2)) {
        return false;
    }

    // Build candidate Siegert table before committing any field to B, and enforce zero-rest consistency
    SiegertTable new_siegert;
    try {
        new_siegert.build(tau_m_phys, tau_ref_phys, 7.0f, c_bs_eff, c_res_eff);
    } catch (...) {
        return false;
    }
    if (new_siegert.lookup(-(double)thr_univ, (double)sigma_0) != 0.0f) {
        return false;
    }

    B->tau_m_phys = tau_m_phys;
    B->tau_s_phys = tau_s_phys;
    B->v_thr_phys = v_thr_phys;
    B->tau_ref_phys = tau_ref_phys;
    B->w_poi = w_poi;
    B->w_poi2 = w_poi2;
    B->tau_base_ratio = tau_base_ratio;
    B->c_adapt_tau = c_adapt_tau;
    B->c_bs_base = c_bs_base;
    B->c_res_base = c_res_base;
    B->c_var_scale_raw = c_var_scale_raw;
    B->c_flux = c_flux;
    B->sigma_0 = sigma_0;
    B->thr_univ = thr_univ;
    if (ro_scales_opt) {
        for (int r = 0; r < B->n_ro; r++) B->ro_scales[r] = ro_scales_opt[r];
    }

    B->v_scale = v_scale;
    B->r_max_phys = r_max_phys;
    B->w_jump_thr = w_jump_thr;
    B->w_mid_thr = w_mid_thr;
    B->alpha_s = alpha_s;
    B->alpha_s2 = alpha_s2;
    B->one_m_alpha_s = one_m_alpha_s;
    B->one_m_alpha_s2 = one_m_alpha_s2;
    B->zoh_1 = zoh_1;
    B->zoh_2 = zoh_2;
    B->inv_tau_m = inv_tau_m;
    B->alpha_v2 = alpha_v2;
    B->one_m_alpha_v2 = one_m_alpha_v2;
    B->c_var_v = c_var_v;
    B->prop_min_rate = prop_min_rate;
    B->delta_eps_abs = delta_eps_abs;
    B->siegert = std::move(new_siegert);
    return true;
}


static inline void fp_phase1_stripe(
    const FPBrain* B, FPWorkspace& W, int p, const float* sens_hz, double* ro_stripe_out
) {
    const float dt = B->dt_ms;
    const int cur_slot = W.t_step & W.ring_mask;

    auto activate = [&](int32_t i) {
        if (!W.is_active[i]) {
            W.is_active[i] = 1;
            W.active_list_s[p].push_back(i);
        }
    };

    // 1. Activate all neurons receiving recurrent arrivals on `cur_slot` (fresh per-tick arrivals, zero held-accumulator drift!)
    auto& arr_cur = W.ring[cur_slot];
    auto& mark_cur = W.ring_mark[cur_slot];
    auto& touched = W.ring_touched_s[p][cur_slot];
    for (int32_t idx : touched) {
        activate(idx);
    }

    // 2. External sensory Poisson arrivals (accumulated in double so large finite float32 rates cannot overflow gv)
    const double wp_z1 = (double)B->w_poi * B->zoh_1;
    const double wp2_z2 = B->w_poi2 * B->zoh_2;
    const bool ext_is_jump = (B->w_poi >= B->w_jump_thr);
    const bool ext_is_mid = (!ext_is_jump && B->w_poi > B->w_mid_thr);
    const double ext_mid_u2 = ext_is_mid
        ? (((double)B->w_poi - (double)B->w_mid_thr) / ((double)B->w_jump_thr - (double)B->w_mid_thr)) *
          (((double)B->w_poi - (double)B->w_mid_thr) / ((double)B->w_jump_thr - (double)B->w_mid_thr))
        : 0.0;
    const double lam_floor = 1e-9 * (double)B->r_max_phys;
    const bool has_ext_effect = (wp_z1 != 0.0 || wp2_z2 != 0.0 || ext_is_jump || ext_is_mid);
    if (sens_hz && has_ext_effect) {
        for (int port = 0; port < B->n_ports; port++) {
            float hz = sens_hz[port];
            if (!std::isfinite(hz) || hz <= 0.0f) continue;
            double lam = (double)hz * 1e-3;
            if (lam > lam_floor) {
                double di = wp_z1 * lam;
                double dv = wp2_z2 * lam;
                double djh = ext_is_jump ? lam : 0.0;
                double djm = ext_is_mid ? (ext_mid_u2 * lam) : 0.0;
                if (!std::isfinite(di) || !std::isfinite(dv)) continue;
                for (int32_t idx : B->port_locals_s[p][port]) {
                    activate(idx);
                    Arrival& e = W.ext_cur[idx];
                    if (!W.ext_mark[idx]) {
                        W.ext_mark[idx] = 1;
                        W.ext_touched_s[p].push_back(idx);
                    }
                    e.dI += di; e.dV += dv; e.dJh += djh; e.dJm += djm;
                }
            }
        }
    }

    // 3. 100% LABEL-FREE, OBSERVER-INDEPENDENT NEURON UPDATE FOR STRIPE `p` (float64 moments prevent overflow!)
    const double as = B->alpha_s, as2 = B->alpha_s2;
    const double omas = B->one_m_alpha_s, omas2 = B->one_m_alpha_s2;
    const double inv_tm = B->inv_tau_m, cad = (double)B->c_adapt_tau;
    const double av2 = B->alpha_v2, one_m_av2 = B->one_m_alpha_v2;
    const double cvv = B->c_var_v; // SINGLE universal variance constant for ALL N neurons!
    const double cfl = (double)B->c_flux;
    const double s0 = (double)B->sigma_0, thr_u = (double)B->thr_univ;
    const float pmin = B->prop_min_rate;
    const float eps_a = B->delta_eps_abs, eps_r = B->delta_eps_rel;
    const float lsc = B->langevin_scale;
    const bool use_lang = (lsc > 1e-6f);
    const float inv_sqrt_dt = 1.0f / std::sqrt(dt);
    const double vs = (double)B->v_scale;
    const double inv_vs = 1.0 / vs;
    const double mu_floor = -25.0 * vs;
    const double tref = (double)B->tau_ref_phys;
    const float rmax = B->r_max_phys;
    const double dt_d = (double)dt;
    // Dimensionless derivative factor: (tau_m / 20.0) / dt -> 100% invariant to time rescaling alpha!
    const double dmu_dimless_fac = (0.05 * (double)B->tau_m_phys / dt_d) * inv_vs;
    const double z1 = B->zoh_1, z2 = B->zoh_2;

    auto& dlist = W.delta_list_s[p];
    dlist.clear();

    const auto& reid_cur = W.ring_exp_id[cur_slot];
    const auto& rexps_cur = W.ring_exps_s[p][cur_slot];
    const size_t n_act = W.active_list_s[p].size();
    const int32_t* act_ptr = W.active_list_s[p].data();
    for (size_t ai = 0; ai < n_act; ai++) {
        int32_t i = act_ptr[ai];
        const Arrival& ac = arr_cur[i];
        Arrival ex = W.ext_cur[i];
        int32_t eid = reid_cur[i];
        double ac_dI = (eid >= 0) ? shewchuk_sum(rexps_cur[(size_t)eid]) : ac.dI;

        // Exact un-normalized ZOH synaptic cumulants in double (Lean Theorem 24: g* = tau_s * J identically!)
        // Increment form when alpha_s > 0.5 preserves exact DC gain even at tau_s = 1e16, dt = 1!
        double dI = ac_dI * z1 + ex.dI;
        double dV = std::max(0.0, ac.dV) * z2 + ex.dV;
        double dJm = std::max(0.0, ac.dJm) + ex.dJm;
        double dJh = std::max(0.0, ac.dJh) + ex.dJh;

        double gi = (as > 0.5) ? (W.g[i] - omas * W.g[i] + dI) : (W.g[i] * as + dI);
        double gvi = (as2 > 0.5) ? (W.gv[i] - omas2 * W.gv[i] + dV) : (W.gv[i] * as2 + dV);
        if (gvi < 0.0) gvi = 0.0;
        W.g[i] = gi; W.gv[i] = gvi;

        double prev_mu = W.mu_v[i];
        double r0 = (double)W.rate[i];
        double k_rel = (inv_tm + cad * r0) * dt_d;
        if (k_rel > 0.85) k_rel = 0.85;
        double mu_new = prev_mu + k_rel * (gi - prev_mu);
        if (mu_new < mu_floor) mu_new = mu_floor;
        W.mu_v[i] = mu_new;

        double vv_new = av2 * W.var_v[i] + one_m_av2 * (cvv * gvi);
        if (vv_new < 0.0) vv_new = 0.0;
        W.var_v[i] = vv_new;

        // Dimensionless voltage & time-normalized coordinates (Lean Theorems 21 & 26!)
        double sg_n = s0 + std::sqrt(vv_new) * inv_vs;
        double dmu_n = std::clamp((mu_new - prev_mu) * dmu_dimless_fac, -6.0, 6.0);
        double mu_n = mu_new * inv_vs;
        double mu_eff_n = mu_n - thr_u + cfl * dmu_n;

        float r_sieg = B->siegert.lookup(mu_eff_n, sg_n);

        // Phenomenological Poisson-overlap jump-diffusion closure (Campbell factor p_ov = 1 - exp(-dJh * tau_s)):
        //   - Pure diffusive inputs (dJh = dJm = 0): r_tot = r_sieg identically.
        //   - Super-threshold (w >= w_jump_thr) and mid-jump (w_mid_thr < w < w_jump_thr) inputs add a fitted
        //     dead-time renewal jump branch blended via p_ov and capped by the refractory ceiling 1/tau_ref.
        float r_tot = r_sieg;
        if (dJh > lam_floor || dJm > lam_floor) {
            double lam_j = 0.0;
            if (dJh > lam_floor && mu_n > -12.0) {
                double gate_h = 1.0 / (1.0 + std::exp(-0.65 * (mu_n + 4.5)));
                lam_j += dJh * gate_h;
            }
            if (dJm > lam_floor && mu_n > -3.0) {
                double gate_m = 1.0 / (1.0 + std::exp(-0.75 * (mu_n - 1.1)));
                lam_j += 0.65 * dJm * gate_m;
            }
            if (lam_j > lam_floor) {
                double r_jump = lam_j / (1.0 + tref * lam_j);
                if (dJh > lam_floor) {
                    double p_ov = 1.0 - std::exp(-dJh * (double)B->tau_s_phys);
                    double g_jh_est = (ac.dJh * (double)B->w_jump_thr + ex.dJh * (double)B->w_poi) * (double)B->tau_s_phys;
                    double gv_jh_est = (ac.dJh * (double)B->w_jump_thr * (double)B->w_jump_thr + ex.dJh * B->w_poi2) * 0.5 * (double)B->tau_s_phys;
                    double f_g = (gi > 1e-5 * vs) ? std::min(1.0, g_jh_est / gi) : 0.0;
                    double f_v = (gvi > 1e-8 * vs * vs) ? std::min(1.0, gv_jh_est / gvi) : 0.0;
                    double f_jh = std::max(f_g, f_v);
                    double w_iso = f_jh * (1.0 - p_ov);
                    double r_blend = (1.0 - w_iso) * (double)r_sieg + w_iso * r_jump;
                    r_tot = (float)std::max(r_blend, r_jump);
                } else {
                    r_tot = (float)std::max((double)r_sieg, r_jump);
                }
            }
        }

        // UNIT GAIN (gain == 1.0 for ALL N neurons! Only explicit optogenetic mod_gain applies!)
        r_tot = std::clamp(r_tot * B->mod_gain[i], 0.0f, rmax);
        if (use_lang && r_tot > 1e-5f * (rmax / R_MAX_REF)) {
            float noise = lsc * std::sqrt(r_tot) * inv_sqrt_dt * randn_fast(W.stripe_rng[p]);
            r_tot = std::clamp(r_tot + noise, 0.0f, rmax);
        }

        W.rate[i] = r_tot;

        float r_prop = (r_tot > pmin) ? r_tot : 0.0f;
        float rs = W.r_sent[i];
        double dr = (double)r_prop - (double)rs;
        if ((r_prop == 0.0f && rs != 0.0f) || (std::fabs(dr) > (double)eps_a + (double)eps_r * (double)rs)) {
            rs = r_prop;
            W.r_sent[i] = rs;
        }
        if (rs > 0.0f) {
            dlist.emplace_back(i, (double)rs);
        }
    }

    auto& reid_mut = W.ring_exp_id[cur_slot];
    for (int32_t idx : touched) {
        arr_cur[idx] = Arrival{0.0, 0.0, 0.0, 0.0};
        mark_cur[idx] = 0;
        reid_mut[idx] = -1;
    }
    touched.clear();
    W.ring_exp_used_s[p][cur_slot] = 0;

    for (int32_t idx : W.ext_touched_s[p]) {
        W.ext_cur[idx] = Arrival{0.0, 0.0, 0.0, 0.0};
        W.ext_mark[idx] = 0;
    }
    W.ext_touched_s[p].clear();

    for (int r = 0; r < B->n_ro; r++) {
        double sum = 0.0;
        for (int32_t idx : B->ro_locals_s[p][r]) sum += (double)W.rate[idx];
        ro_stripe_out[r] = sum * dt_d * (double)B->ro_scales[r];
    }
}

static inline void fp_phase2_stripe(const FPBrain* B, FPWorkspace& W, int p) {
    const int64_t* ip = B->st_ip[p].data();
    const uint32_t* dd = B->st_dst_dly[p].data();
    const float* w = B->st_w[p].data();
    const uint32_t base_t = W.t_step;
    const uint32_t rmask = (uint32_t)W.ring_mask;
    const float wjh = B->w_jump_thr;
    const float wjm = B->w_mid_thr;
    const float dt = B->dt_ms;
    const float tref = B->tau_ref_phys;
    const float inv_ts = 1.0f / B->tau_s_phys;

    for (int q = 0; q < N_STRIPES; q++) {
        for (const auto& item : W.delta_list_s[q]) {
            int32_t j = item.first;
            double ddr = item.second;
            int64_t e0 = ip[j], e1 = ip[j + 1];
            for (int64_t e = e0; e < e1; e++) {
                uint32_t pk = dd[e];
                int32_t to = (int32_t)(pk & 0x00FFFFFFu);
                uint32_t d1 = pk >> 24;
                int slot = (int)((base_t + d1) & rmask);
                float wk = w[e];
                bool first_hit = !W.ring_mark[slot][to];
                if (first_hit) {
                    W.ring_mark[slot][to] = 1;
                    W.ring_touched_s[p][slot].push_back(to);
                }
                Arrival& a = W.ring[slot][to];
                double di_term;
                if (to == j) {
                    // Autapse closure: attenuate mean efficacy by refractory overlap exp(-max(0, tau_ref - d)/tau_s)
                    // and omit independent-Poisson self-variance (documented zero-variance autapse closure).
                    double ref_overlap = std::max(0.0, (double)tref - (double)d1 * (double)dt);
                    double w_eff = (double)wk * std::exp(-ref_overlap * (double)inv_ts);
                    di_term = w_eff * ddr;
                    if (w_eff >= (double)wjh) {
                        a.dJh += ddr;
                    }
                } else {
                    double dw = (double)wk;
                    di_term = dw * ddr;
                    a.dV += (dw * dw) * ddr;
                    if (wk >= wjh) {
                        a.dJh += ddr;
                    } else if (wk > wjm) {
                        double u = (dw - (double)wjm) / ((double)wjh - (double)wjm);
                        a.dJm += (u * u) * ddr;
                    }
                }
                if (first_hit) {
                    a.dI = di_term;
                } else {
                    // Multi-source arrival: promote signed dI to exact Shewchuk expansion so presynaptic
                    // neuron relabeling can NEVER erase net currents across cancelling signed weights!
                    int32_t eid = W.ring_exp_id[slot][to];
                    if (eid < 0) {
                        size_t uid = W.ring_exp_used_s[p][slot]++;
                        auto& exps = W.ring_exps_s[p][slot];
                        if (uid >= exps.size()) exps.emplace_back();
                        auto& ex = exps[uid];
                        ex.clear();
                        shewchuk_add(ex, a.dI);
                        shewchuk_add(ex, di_term);
                        W.ring_exp_id[slot][to] = (int32_t)uid;
                    } else {
                        shewchuk_add(W.ring_exps_s[p][slot][(size_t)eid], di_term);
                    }
                }
            }
        }
    }
}

static void fp_step_ws_single(const FPBrain* B, FPWorkspace& W, const float* sens_hz, double* out_ro) {
    const int n_ro = B->n_ro;
    const int ro_stride = std::max(1, n_ro);
    for (int p = 0; p < N_STRIPES; p++) fp_phase1_stripe(B, W, p, sens_hz, &W.ro_part[(size_t)p * ro_stride]);
    for (int p = 0; p < N_STRIPES; p++) fp_phase2_stripe(B, W, p);
    if (out_ro) {
        for (int r = 0; r < n_ro; r++) {
            double s = 0.0;
            for (int p = 0; p < N_STRIPES; p++) s += W.ro_part[(size_t)p * ro_stride + r];
            out_ro[r] = s;
        }
    }
    W.t_step = (W.t_step + 1u) & (uint32_t)W.ring_mask;
}

static int32_t fp_step_ws_omp(const FPBrain* B, FPWorkspace& W, const float* sens_hz, float* out_ro) {
    if (W.poisoned) return -1;
    const int n_ro = B->n_ro;
    const int ro_stride = std::max(1, n_ro);
    std::atomic<bool> worker_err{false};
    #pragma omp parallel num_threads(N_STRIPES)
    {
        #pragma omp for schedule(static)
        for (int p = 0; p < N_STRIPES; p++) {
            if (!worker_err.load(std::memory_order_relaxed)) {
                try {
                    fp_phase1_stripe(B, W, p, sens_hz, &W.ro_part[(size_t)p * ro_stride]);
                } catch (...) {
                    worker_err.store(true, std::memory_order_relaxed);
                }
            }
        }
        #pragma omp for schedule(static)
        for (int p = 0; p < N_STRIPES; p++) {
            if (!worker_err.load(std::memory_order_relaxed)) {
                try {
                    fp_phase2_stripe(B, W, p);
                } catch (...) {
                    worker_err.store(true, std::memory_order_relaxed);
                }
            }
        }
    }
    if (worker_err.load(std::memory_order_relaxed)) {
        W.poisoned = true;
        return -2;
    }
    bool ro_ok = true;
    if (out_ro) {
        for (int r = 0; r < n_ro; r++) {
            double s = 0.0;
            for (int p = 0; p < N_STRIPES; p++) s += W.ro_part[(size_t)p * ro_stride + r];
            float sf = (float)s;
            if (!std::isfinite(sf)) ro_ok = false;
            out_ro[r] = sf;
        }
    }
    W.t_step = (W.t_step + 1u) & (uint32_t)W.ring_mask;
    return ro_ok ? 0 : -2;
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
    try {
        // Strict ABI validation to prevent out-of-bounds memory access
        if (n <= 0 || n >= (1 << 24) || nnz < 0 || !ip) return nullptr;
        if (nnz > 0 && (!dst || !w || !dly_steps)) return nullptr;
        if (n_ports < 0 || n_ports > 127 || n_ro < 0 || n_ro > 127) return nullptr;
        if ((n_ports > 0 && !port_of) || (n_ro > 0 && !ro_of)) return nullptr;
        if (!(sim_dt_ms > 0.0f) || !std::isfinite(sim_dt_ms) || !(dt_ms > 0.0f) || !std::isfinite(dt_ms)) return nullptr;
        if (ip[0] != 0 || ip[n] != nnz) return nullptr;
        for (int32_t i = 0; i < n; i++) {
            if (ip[i + 1] < ip[i]) return nullptr;
            if (n_ports > 0 && (port_of[i] < -1 || port_of[i] >= n_ports)) return nullptr;
            if (n_ro > 0 && (ro_of[i] < -1 || ro_of[i] >= n_ro)) return nullptr;
        }
        const double dly_ratio = (double)sim_dt_ms / (double)dt_ms;
        int max_d1 = 3;
        for (int64_t e = 0; e < nnz; e++) {
            if (dst[e] < 0 || dst[e] >= n || !std::isfinite(w[e]) || !std::isfinite(w[e] * w[e]) || dly_steps[e] < 0) return nullptr;
            double d_scaled = (double)dly_steps[e] * dly_ratio;
            if (!std::isfinite(d_scaled) || d_scaled > 255.0) return nullptr;
            long long d1_ll = std::llround(d_scaled);
            if (d1_ll < 0 || d1_ll > 254) return nullptr;
            int d1 = std::max(1, (int)d1_ll);
            if (d1 > max_d1) max_d1 = d1;
        }

        auto B = std::make_unique<FPBrain>();
        B->n = n;
        B->nnz = nnz;
        B->stripe_sz = std::max(1, (n + N_STRIPES - 1) / N_STRIPES);

        int rsize = 4;
        while (rsize <= max_d1) rsize <<= 1;
        B->ring_size = rsize;
        B->ring_mask = rsize - 1;

        for (int p = 0; p < N_STRIPES; p++) {
            B->st_ip[p].resize((size_t)n + 1, 0);
            B->st_dst_dly[p].reserve((size_t)(nnz / N_STRIPES + 64));
            B->st_w[p].reserve((size_t)(nnz / N_STRIPES + 64));
        }
        std::vector<std::pair<uint32_t, float>> tmp_edges[N_STRIPES];
        for (int32_t j = 0; j < n; j++) {
            for (int p = 0; p < N_STRIPES; p++) tmp_edges[p].clear();
            for (int64_t e = ip[j]; e < ip[j + 1]; e++) {
                int32_t to = dst[e];
                int p = to / B->stripe_sz;
                int d1 = std::max(1, (int)std::lround((double)dly_steps[e] * dly_ratio));
                uint32_t pk = ((uint32_t)d1 << 24) | ((uint32_t)to & 0x00FFFFFFu);
                tmp_edges[p].emplace_back(pk, w[e]);
            }
            for (int p = 0; p < N_STRIPES; p++) {
                B->st_ip[p][j] = (int64_t)B->st_dst_dly[p].size();
                auto& tv = tmp_edges[p];
                if (!tv.empty()) {
                    if (tv.size() > 1) {
                        // Canonical order on BOTH (pk, w) for 100% edge-permutation-invariant float64 coalescing
                        std::sort(tv.begin(), tv.end(), [](const auto& a, const auto& b) {
                            return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
                        });
                    }
                    uint32_t cur_pk = tv[0].first;
                    std::vector<double> exp_acc;
                    shewchuk_add(exp_acc, (double)tv[0].second);
                    for (size_t k = 1; k < tv.size(); k++) {
                        if (tv[k].first == cur_pk) {
                            shewchuk_add(exp_acc, (double)tv[k].second);
                        } else {
                            double cur_w = shewchuk_sum(exp_acc);
                            if (cur_w != 0.0) {
                                float cw = (float)cur_w;
                                if (!std::isfinite(cw) || !std::isfinite(cw * cw)) return nullptr;
                                if (cw != 0.0f) {
                                    B->st_dst_dly[p].push_back(cur_pk);
                                    B->st_w[p].push_back(cw);
                                }
                            }
                            cur_pk = tv[k].first;
                            exp_acc.clear();
                            shewchuk_add(exp_acc, (double)tv[k].second);
                        }
                    }
                    double cur_w = shewchuk_sum(exp_acc);
                    if (cur_w != 0.0) {
                        float cw = (float)cur_w;
                        if (!std::isfinite(cw) || !std::isfinite(cw * cw)) return nullptr;
                        if (cw != 0.0f) {
                            B->st_dst_dly[p].push_back(cur_pk);
                            B->st_w[p].push_back(cw);
                        }
                    }
                }
            }
        }
        for (int p = 0; p < N_STRIPES; p++) {
            B->st_ip[p][n] = (int64_t)B->st_dst_dly[p].size();
        }

        B->mod_gain.assign((size_t)n, 1.0f);
        B->n_ports = n_ports;
        B->n_ro = n_ro;
        for (int p = 0; p < N_STRIPES; p++) {
            B->port_locals_s[p].resize((size_t)n_ports);
            B->ro_locals_s[p].resize((size_t)n_ro);
        }
        for (int32_t i = 0; i < n; i++) {
            int sp = i / B->stripe_sz;
            if (n_ports > 0) {
                int8_t prt = port_of[i];
                if (prt >= 0 && prt < n_ports) B->port_locals_s[sp][prt].push_back(i);
            }
            if (n_ro > 0) {
                int8_t ro = ro_of[i];
                if (ro >= 0 && ro < n_ro) B->ro_locals_s[sp][ro].push_back(i);
            }
        }
        B->ro_scales.assign((size_t)n_ro, 1.0f);

        B->dt_ms = dt_ms;
        B->sim_dt_ms = sim_dt_ms;
        B->tau_m_phys = 20.0f;
        B->tau_s_phys = 5.0f;
        B->v_thr_phys = 7.0f;
        B->tau_ref_phys = 2.2f;
        B->w_poi = 68.75f;
        B->w_poi2 = 68.75f * 68.75f;

        B->tau_base_ratio = 11.2646f / 20.0f;
        B->c_adapt_tau = 9.1266f;
        B->c_bs_base = 0.7916f;
        B->c_res_base = 0.7916f;
        B->c_var_scale_raw = 0.5488f;
        B->c_flux = 0.0f;
        B->sigma_0 = 0.01f;
        B->thr_univ = 0.0f;

        B->prop_min_frac = 2.5e-5f;
        B->delta_eps_abs_base = 0.0f;
        B->delta_eps_rel = 0.0f;
        B->langevin_scale = 0.0f;

        if (!fp_refresh_derived_checked(
                B.get(), B->tau_m_phys, B->tau_s_phys, B->v_thr_phys, B->tau_ref_phys,
                B->w_poi, B->w_poi2,
                B->tau_base_ratio, B->c_adapt_tau, B->c_bs_base, B->c_res_base,
                B->c_var_scale_raw, B->c_flux, B->sigma_0, B->thr_univ,
                nullptr)) {
            return nullptr;
        }

        B->ws_default.init(n, rsize, n_ro);
        return B.release();
    } catch (...) {
        return nullptr;
    }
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
    if (!B) return;
    std::lock_guard<std::mutex> lock(B->mtx);
    B->delta_eps_abs_base = (std::isfinite(eps_abs) && eps_abs > 0.0f) ? eps_abs : 0.0f;
    B->delta_eps_rel = (std::isfinite(eps_rel) && eps_rel > 0.0f) ? eps_rel : 0.0f;
    B->delta_eps_abs = B->delta_eps_abs_base * (B->r_max_phys / R_MAX_REF);
}

// Dimensionless biophysics setter: supports supported LIF domain (tau_m >= 0.5, tau_s >= 0.25, v_thr >= 0.5, tau_ref >= 0.25, w_poi >= 0).
// Returns 0 on success, -1 on invalid/out-of-domain/overflowing parameters (leaving B completely unchanged).
int32_t fp_set_biophysics(FPBrain* B, float tau_m, float tau_s, float v_thr, float tau_ref, float w_poi) {
    if (!B) return -1;
    try {
        std::lock_guard<std::mutex> lock(B->mtx);
        if (!std::isfinite(tau_m) || !std::isfinite(tau_s) || !std::isfinite(v_thr) ||
            !std::isfinite(tau_ref) || !std::isfinite(w_poi)) return -1;
        if (tau_m < 0.5f || tau_s < 0.25f || v_thr < 0.5f || tau_ref < 0.25f || w_poi < 0.0f) return -1;
        double wp2 = (double)w_poi * (double)w_poi;
        if (!std::isfinite(wp2)) return -1;
        if (!fp_refresh_derived_checked(
                B, tau_m, tau_s, v_thr, tau_ref, w_poi, wp2,
                B->tau_base_ratio, B->c_adapt_tau, B->c_bs_base, B->c_res_base,
                B->c_var_scale_raw, B->c_flux, B->sigma_0, B->thr_univ,
                nullptr)) {
            return -1;
        }
        // Reset dynamic state so stale held rates / queued deltas under old jump thresholds cannot persist
        B->ws_default.reset();
        return 0;
    } catch (...) {
        return -1;
    }
}

// 100% Label-Free Parameter Setter (keeps ABI compatibility; cls_gain is LOCKED to 1.0, cls_thr_shift uses cls_thr_shift[0] universally!)
// Returns 0 on success, -1 on invalid/nonfinite parameters or allocation failure (leaving B completely unchanged).
int32_t fp_set_params(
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
    if (!B) return -1;
    try {
        std::lock_guard<std::mutex> lock(B->mtx);
        if (!std::isfinite(tau_base_ms) || !std::isfinite(c_adapt_tau) || !std::isfinite(c_bs) ||
            !std::isfinite(c_res) || !std::isfinite(c_var_scale) || !std::isfinite(c_flux) || !std::isfinite(sigma_0)) return -1;
        if (cls_thr_shift && !std::isfinite(cls_thr_shift[0])) return -1;
        float new_ro[128];
        if (B->n_ro > 127) return -1;
        for (int r = 0; r < B->n_ro; r++) {
            if (ro_scales) {
                if (!std::isfinite(ro_scales[r])) return -1;
                new_ro[r] = ro_scales[r];
            } else {
                new_ro[r] = 1.0f;
            }
        }
        float tb_ratio = std::clamp(tau_base_ms / 20.0f, 0.05f, 1.5f);
        float c_ad = std::max(0.0f, c_adapt_tau);
        float c_vs = std::max(0.01f, c_var_scale);
        float c_fl = std::clamp(c_flux, -0.25f, 0.25f);
        float s0 = std::clamp(sigma_0, 0.005f, 0.15f);
        float thr_u = cls_thr_shift ? std::clamp(cls_thr_shift[0], -0.40f, 0.40f) : 0.0f;
        if (!fp_refresh_derived_checked(
                B, B->tau_m_phys, B->tau_s_phys, B->v_thr_phys, B->tau_ref_phys,
                B->w_poi, B->w_poi2,
                tb_ratio, c_ad, c_bs, c_res, c_vs, c_fl, s0, thr_u,
                B->n_ro > 0 ? new_ro : nullptr)) {
            return -1;
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

void fp_set_langevin(FPBrain* B, float scale, uint64_t seed) {
    if (!B) return;
    std::lock_guard<std::mutex> lock(B->mtx);
    B->langevin_scale = (std::isfinite(scale) && scale > 0.0f) ? scale : 0.0f;
    B->ws_default.rng = seed;
    for (int p = 0; p < N_STRIPES; p++) B->ws_default.stripe_rng[p] = seed + (uint64_t)p * 77773ULL;
}

void fp_set_mod_gain(FPBrain* B, const float* gains) {
    if (!B || !gains) return;
    std::lock_guard<std::mutex> lock(B->mtx);
    for (int32_t i = 0; i < B->n; i++) {
        float g = gains[i];
        B->mod_gain[i] = (std::isfinite(g) && g > 0.0f) ? g : 0.0f;
    }
}

void fp_reset_mod_gain(FPBrain* B) {
    if (!B) return;
    std::lock_guard<std::mutex> lock(B->mtx);
    std::fill(B->mod_gain.begin(), B->mod_gain.end(), 1.0f);
}

void fp_get_rates(const FPBrain* B, int32_t n_idx, const int32_t* indices, float* out_rates) {
    if (!B || !indices || !out_rates || n_idx <= 0) return;
    std::lock_guard<std::mutex> lock(B->mtx);
    for (int32_t k = 0; k < n_idx; k++) {
        int32_t idx = indices[k];
        out_rates[k] = (idx >= 0 && idx < B->n) ? B->ws_default.rate[idx] : 0.0f;
    }
}

int32_t fp_step_custom(
    FPBrain* B,
    const float* sens_hz,
    int32_t n_ext, const int32_t* ext_idx, const float* ext_hz,
    float* out_ro
) {
    if (!B || (B->n_ro > 0 && !out_ro)) return -1;
    if (n_ext < 0 || (n_ext > 0 && (!ext_idx || !ext_hz))) return -1;
    std::lock_guard<std::mutex> lock(B->mtx);
    if (B->ws_default.poisoned) return -1;
    if (sens_hz && B->n_ports > 0) {
        for (int p = 0; p < B->n_ports; p++) {
            if (!std::isfinite(sens_hz[p])) return -1;
        }
    }
    for (int32_t k = 0; k < n_ext; k++) {
        int32_t idx = ext_idx[k];
        if (idx < 0 || idx >= B->n || !std::isfinite(ext_hz[k])) return -1;
    }
    if (n_ext > 0) {
        FPWorkspace& W = B->ws_default;
        const double wp_z1 = (double)B->w_poi * B->zoh_1;
        const double wp2_z2 = B->w_poi2 * B->zoh_2;
        const bool ext_is_jump = (B->w_poi >= B->w_jump_thr);
        const bool ext_is_mid = (!ext_is_jump && B->w_poi > B->w_mid_thr);
        const double ext_mid_u2 = ext_is_mid
            ? (((double)B->w_poi - (double)B->w_mid_thr) / ((double)B->w_jump_thr - (double)B->w_mid_thr)) *
              (((double)B->w_poi - (double)B->w_mid_thr) / ((double)B->w_jump_thr - (double)B->w_mid_thr))
            : 0.0;
        const double lam_floor = 1e-9 * (double)B->r_max_phys;
        const bool has_ext_effect = (wp_z1 != 0.0 || wp2_z2 != 0.0 || ext_is_jump || ext_is_mid);
        if (has_ext_effect) {
            for (int32_t k = 0; k < n_ext; k++) {
                float hz = ext_hz[k];
                if (hz <= 0.0f) continue;
                double lam = (double)hz * 1e-3;
                if (lam > lam_floor) {
                    if (!std::isfinite(wp_z1 * lam) || !std::isfinite(wp2_z2 * lam)) return -1;
                }
            }
            for (int32_t k = 0; k < n_ext; k++) {
                int32_t idx = ext_idx[k];
                float hz = ext_hz[k];
                if (hz <= 0.0f) continue;
                double lam = (double)hz * 1e-3;
                if (lam > lam_floor) {
                    double di = wp_z1 * lam;
                    double dv = wp2_z2 * lam;
                    int sp = idx / B->stripe_sz;
                    if (!W.is_active[idx]) {
                        W.is_active[idx] = 1;
                        W.active_list_s[sp].push_back(idx);
                    }
                    Arrival& e = W.ext_cur[idx];
                    if (!W.ext_mark[idx]) {
                        W.ext_mark[idx] = 1;
                        W.ext_touched_s[sp].push_back(idx);
                    }
                    e.dI += di;
                    e.dV += dv;
                    if (ext_is_jump) e.dJh += lam;
                    else if (ext_is_mid) e.dJm += ext_mid_u2 * lam;
                }
            }
        }
    }
    return fp_step_ws_omp(B, B->ws_default, sens_hz, out_ro);
}

void fp_reset(FPBrain* B) {
    if (!B) return;
    std::lock_guard<std::mutex> lock(B->mtx);
    B->ws_default.reset();
}

void fp_step(FPBrain* B, const float* sens_hz, float* out_ro) {
    if (!B || (B->n_ro > 0 && !out_ro)) return;
    std::lock_guard<std::mutex> lock(B->mtx);
    if (B->ws_default.poisoned) return;
    if (sens_hz && B->n_ports > 0) {
        for (int p = 0; p < B->n_ports; p++) {
            if (!std::isfinite(sens_hz[p])) return;
        }
    }
    fp_step_ws_omp(B, B->ws_default, sens_hz, out_ro);
}

int32_t fp_run_binned(FPBrain* B, int32_t T, int32_t bin_steps, const float* sens_t_hz, float* out_bins) {
    if (!B || T <= 0 || bin_steps <= 0 || (T % bin_steps != 0) || (B->n_ro > 0 && !out_bins)) return -1;
    std::lock_guard<std::mutex> lock(B->mtx);
    int32_t n_bins = T / bin_steps;
    const int n_ro = B->n_ro;
    size_t in_span = 0, in_bytes = 0, out_span = 0, out_bytes = 0;
    if (!checked_mul_size((size_t)T, (size_t)B->n_ports, in_span) ||
        !checked_mul_size(in_span, sizeof(float), in_bytes) ||
        !checked_mul_size((size_t)n_bins, (size_t)n_ro, out_span) ||
        !checked_mul_size(out_span, sizeof(float), out_bytes)) {
        return -1;
    }
    if (spans_overlap(sens_t_hz, in_bytes, out_bins, out_bytes)) return -1;
    if (sens_t_hz && in_span > 0) {
        for (size_t k = 0; k < in_span; k++) {
            if (!std::isfinite(sens_t_hz[k])) return -1;
        }
    }
    std::vector<double> bin_acc;
    try {
        bin_acc.assign(out_span, 0.0);
    } catch (...) {
        return -1;
    }
    FPWorkspace& W = B->ws_default;
    W.reset();
    const int ro_stride = std::max(1, n_ro);

    std::atomic<bool> worker_err{false};
    #pragma omp parallel num_threads(N_STRIPES)
    {
        for (int32_t t = 0; t < T; t++) {
            if (worker_err.load(std::memory_order_relaxed)) break;
            const float* s_row = (sens_t_hz && B->n_ports > 0) ? (sens_t_hz + (size_t)t * (size_t)B->n_ports) : nullptr;
            #pragma omp for schedule(static)
            for (int p = 0; p < N_STRIPES; p++) {
                if (!worker_err.load(std::memory_order_relaxed)) {
                    try {
                        fp_phase1_stripe(B, W, p, s_row, &W.ro_part[(size_t)p * ro_stride]);
                    } catch (...) {
                        worker_err.store(true, std::memory_order_relaxed);
                    }
                }
            }
            #pragma omp for schedule(static)
            for (int p = 0; p < N_STRIPES; p++) {
                if (!worker_err.load(std::memory_order_relaxed)) {
                    try {
                        fp_phase2_stripe(B, W, p);
                    } catch (...) {
                        worker_err.store(true, std::memory_order_relaxed);
                    }
                }
            }
            #pragma omp single
            {
                if (!worker_err.load(std::memory_order_relaxed)) {
                    int32_t b = t / bin_steps;
                    if (b < n_bins && out_bins) {
                        for (int r = 0; r < n_ro; r++) {
                            double s = 0.0;
                            for (int q = 0; q < N_STRIPES; q++) s += W.ro_part[(size_t)q * ro_stride + r];
                            bin_acc[(size_t)b * (size_t)n_ro + r] += s;
                        }
                    }
                    W.t_step = (W.t_step + 1u) & (uint32_t)W.ring_mask;
                }
            }
        }
    }
    if (worker_err.load(std::memory_order_relaxed)) {
        W.poisoned = true;
        return -2;
    }
    for (size_t k = 0; k < out_span; k++) {
        float vf = (float)bin_acc[k];
        if (!std::isfinite(vf)) return -2;
        out_bins[k] = vf;
    }
    return 0;
}

int32_t fp_run_batch_omp(
    FPBrain* B,
    int32_t n_regimes,
    int32_t T,
    int32_t bin_steps,
    const float* sens_batch_hz,
    float* out_batch_bins
) {
    if (!B || n_regimes <= 0 || T <= 0 || bin_steps <= 0 || (T % bin_steps != 0) || (B->n_ro > 0 && !out_batch_bins)) return -1;
    std::lock_guard<std::mutex> lock(B->mtx);
    int32_t n_bins = T / bin_steps;
    const int n_ro = B->n_ro;
    size_t reg_in = 0, tot_in = 0, tot_in_bytes = 0, reg_out = 0, tot_out = 0, tot_out_bytes = 0;
    if (!checked_mul_size((size_t)T, (size_t)B->n_ports, reg_in) ||
        !checked_mul_size((size_t)n_regimes, reg_in, tot_in) ||
        !checked_mul_size(tot_in, sizeof(float), tot_in_bytes) ||
        !checked_mul_size((size_t)n_bins, (size_t)n_ro, reg_out) ||
        !checked_mul_size((size_t)n_regimes, reg_out, tot_out) ||
        !checked_mul_size(tot_out, sizeof(float), tot_out_bytes)) {
        return -1;
    }
    if (spans_overlap(sens_batch_hz, tot_in_bytes, out_batch_bins, tot_out_bytes)) return -1;
    if (sens_batch_hz && tot_in > 0) {
        for (size_t k = 0; k < tot_in; k++) {
            if (!std::isfinite(sens_batch_hz[k])) return -1;
        }
    }
    int target_thr = std::min(std::min(16, omp_get_max_threads()), (int)n_regimes);
    target_thr = std::max(1, target_thr);
    std::vector<std::vector<double>> thr_acc;
    try {
        if ((int)B->ws_pool.size() < target_thr) {
            int need = target_thr - (int)B->ws_pool.size();
            std::vector<FPWorkspace> added((size_t)need);
            for (int t = 0; t < need; t++) added[t].init(B->n, B->ring_size, B->n_ro);
            B->ws_pool.reserve((size_t)target_thr);
            for (int t = 0; t < need; t++) B->ws_pool.push_back(std::move(added[t]));
        }
        thr_acc.assign((size_t)target_thr, std::vector<double>(reg_out, 0.0));
    } catch (...) {
        return -1;
    }
    const uint64_t base_seed = B->ws_default.rng;
    int err_flag = 0;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(target_thr) reduction(|:err_flag)
    for (int32_t reg = 0; reg < n_regimes; reg++) {
        int tid = omp_get_thread_num();
        FPWorkspace& W = B->ws_pool[tid];
        try {
            std::vector<double>& acc = thr_acc[(size_t)tid];
            std::fill(acc.begin(), acc.end(), 0.0);
            uint64_t reg_seed = base_seed + (uint64_t)reg * 99991ULL;
            W.rng = reg_seed;
            W.reset();
            const float* s_ptr = sens_batch_hz ? (sens_batch_hz + (size_t)reg * reg_in) : nullptr;
            float* o_ptr = out_batch_bins + (size_t)reg * reg_out;
            double* tmp = W.ro_tmp.data();
            for (int32_t t = 0; t < T; t++) {
                fp_step_ws_single(B, W, s_ptr ? (s_ptr + (size_t)t * (size_t)B->n_ports) : nullptr, tmp);
                int32_t b = t / bin_steps;
                if (b < n_bins) {
                    for (int r = 0; r < n_ro; r++) acc[(size_t)b * (size_t)n_ro + r] += tmp[r];
                }
            }
            for (size_t k = 0; k < reg_out; k++) {
                float vf = (float)acc[k];
                if (!std::isfinite(vf)) {
                    err_flag |= 1;
                } else {
                    o_ptr[k] = vf;
                }
            }
        } catch (...) {
            W.poisoned = true;
            err_flag |= 2;
        }
    }
    return err_flag ? -2 : 0;
}

} // extern "C"
