// Event-driven heterogeneous-delay Shiu-LIF whole-brain simulator with live Swap-In / Relink hook.
// Exact analytical exponential integration matching Brian2 2.10.1 `method="exact"` scheduling:
//   groups     : dv/dt = (-v + g + I_ext) / tau_m (unless refractory);
//                dg/dt = -g / tau_s [or (unless refractory) when shiu_exact_refractory=1]
//   thresholds : spike if not_refractory and v > v_thr -> schedule outgoing to t + dly (dly >= 0)
//   synapses   : deliver ring[t] arrivals + external synaptic jumps (blocked if shiu_exact_refractory=1 & refractory)
//   resets     : v = 0 [and g = 0 if shiu_exact_refractory=1], C = refr_steps (= max(0, floor(tau_ref/dt + 1e-3) - 1))
// Shifted coordinates: v_rest = v_reset = 0.0 mV, v_thr = 7.0 mV (Shiu et al. 2024: -52 -> -45 mV).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

struct Event {
    int32_t dst;
    float w;
};

struct SparseShewchukAcc {
    std::vector<double> first;
    std::vector<uint8_t> state;
    std::vector<int32_t> exp_id;
    std::vector<int32_t> touched;
    std::vector<std::vector<double>> exps;
    size_t n_used_exps = 0;

    void init(int32_t n) {
        first.assign((size_t)n, 0.0);
        state.assign((size_t)n, 0);
        exp_id.assign((size_t)n, -1);
        touched.clear();
        touched.reserve((size_t)n);
        exps.clear();
        n_used_exps = 0;
    }

    static inline void shewchuk_add(std::vector<double> &e, double b) {
        if (!std::isfinite(b)) {
            e.assign(1, b);
            return;
        }
        if (!e.empty() && !std::isfinite(e[0])) return;
        size_t q_len = 0;
        for (size_t k = 0; k < e.size(); k++) {
            double a = e[k];
            double s = a + b;
            if (!std::isfinite(s)) {
                e.assign(1, s);
                return;
            }
            double bv = s - a;
            double err = (a - (s - bv)) + (b - bv);
            if (err != 0.0) e[q_len++] = err;
            b = s;
        }
        e.resize(q_len);
        if (b != 0.0) e.push_back(b);
    }

    static inline double shewchuk_sum(const std::vector<double> &e) {
        double s = 0.0;
        for (double v : e) s += v;
        return s;
    }

    inline void add(int32_t idx, double val) {
        uint8_t st = state[idx];
        if (st == 0) {
            state[idx] = 1;
            first[idx] = val;
            touched.push_back(idx);
        } else if (st == 1) {
            state[idx] = 2;
            int32_t eid = (int32_t)n_used_exps++;
            if (n_used_exps > exps.size()) exps.emplace_back();
            auto &e = exps[(size_t)eid];
            e.clear();
            shewchuk_add(e, first[idx]);
            shewchuk_add(e, val);
            exp_id[idx] = eid;
        } else {
            shewchuk_add(exps[(size_t)exp_id[idx]], val);
        }
    }

    inline double value(int32_t idx) const {
        uint8_t st = state[idx];
        if (st == 0) return 0.0;
        if (st == 1) return first[idx];
        return shewchuk_sum(exps[(size_t)exp_id[idx]]);
    }

    void clear() {
        for (int32_t idx : touched) {
            state[idx] = 0;
            first[idx] = 0.0;
        }
        touched.clear();
        n_used_exps = 0;
    }
};

struct SimState {
    int32_t n;
    int32_t max_delay;
    int32_t max_jitter;
    double dt;
    double tau_s;
    double alpha_s;
    bool shiu_exact_refractory;   // if true: reset G=0 on spike and freeze/block G writes during refractory (literal Shiu model.py)
    bool poisoned;                // set true if sim_step fails mid-tick; requires sim_reset before stepping again

    // Graph in CSC (column j = presynaptic neuron j -> outgoing edges ip[j]..ip[j+1])
    std::vector<int64_t> ip;
    std::vector<int32_t> ix;
    std::vector<float> w;
    std::vector<int32_t> dly;

    // Per-neuron biophysical constants (precomputed and stored in double for exact DC gain at arbitrarily small dt/tau)
    std::vector<double> alpha_m;  // exp(-dt / tau_m)
    std::vector<double> c_mg;     // (tau_s / (tau_m - tau_s)) * (alpha_m - alpha_s)
    std::vector<double> c_mi;     // -expm1(-dt / tau_m)
    std::vector<double> v_thr;
    std::vector<int32_t> refr_steps;

    // Dynamic state (widened to double to eliminate float32 intermediate overflow and DC-gain rounding error)
    std::vector<double> V;
    std::vector<double> G;
    std::vector<int32_t> C;
    std::vector<double> Iext;     // per-step continuous current scratch (cleared after use)
    std::vector<double> bin_buf;  // per-tick boundary incoming synaptic/external arrivals for deleted neurons
    std::vector<uint8_t> bin_mark;// 1 if neuron is already in touched_bin this tick (prevents cancellation duplicates)
    SparseShewchukAcc g_acc;      // cancellation-safe per-tick synaptic+external G arrival accumulator
    SparseShewchukAcc bin_acc;    // cancellation-safe per-tick deleted-boundary arrival accumulator
    SparseShewchukAcc i_acc;      // cancellation-safe per-tick external current accumulator
    std::vector<uint8_t> keep;    // 1 = transmits spikes, 0 = lesioned
    std::vector<uint8_t> deleted; // 1 = replaced by external Swap-In module
    std::vector<uint8_t> jmask;   // 1 = jittered transmission
    int32_t jitter_D;
    int32_t jitter_fixed;
    uint64_t rng_poi;             // independent RNG stream for sensory Poisson drive
    uint64_t rng_jit;             // independent RNG stream for timing jitter
    uint32_t t_cursor;            // bounded ring cursor in [0, ring_size - 1] (zero signed overflow UB)

    // Circular event ring buffer of size ring_size = max_delay + max_jitter + 4
    int32_t ring_size;
    std::vector<std::vector<Event>> ring;
    std::vector<int32_t> last_spikes;
    std::vector<int32_t> touched_bin;
    mutable std::mutex mtx;       // Serializes all handle operations (callers must still synchronize sim_destroy)
};

static inline bool checked_mul_size(size_t a, size_t b, size_t &out) {
    if (a == 0 || b == 0) { out = 0; return true; }
    if (a > std::numeric_limits<size_t>::max() / b) return false;
    out = a * b;
    return true;
}

static inline bool spans_overlap(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
    uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    uintptr_t a1 = (a0 <= std::numeric_limits<uintptr_t>::max() - a_bytes) ? (a0 + a_bytes) : std::numeric_limits<uintptr_t>::max();
    uintptr_t b1 = (b0 <= std::numeric_limits<uintptr_t>::max() - b_bytes) ? (b0 + b_bytes) : std::numeric_limits<uintptr_t>::max();
    return (a0 < b1) && (b0 < a1);
}

static inline uint64_t splitmix64(uint64_t &s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double uniform01(uint64_t &s) {
    return (splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
}

// Exact Poisson(lambda) sampler for representable lambda in (0, 1e9]:
//   lambda < 30 : Knuth's exact multiplicative method
//   lambda >= 30: Atkinson's (1979) exact PA rejection algorithm (zero Gaussian skew error)
static inline int32_t poisson_sample(double lambda, uint64_t &s) {
    if (!(lambda > 0.0) || !std::isfinite(lambda)) return 0;
    if (lambda > 1.0e9) lambda = 1.0e9;
    if (lambda < 30.0) {
        const double L = std::exp(-lambda);
        int32_t k = 0;
        double p = 1.0;
        do {
            k++;
            p *= uniform01(s);
        } while (p > L);
        return k - 1;
    }
    const double c = 0.767 - 3.36 / lambda;
    const double beta = 3.14159265358979323846 / std::sqrt(3.0 * lambda);
    const double alpha = beta * lambda;
    const double k_c = std::log(c) - lambda - std::log(beta);
    const double log_lam = std::log(lambda);
    for (;;) {
        double u = 1e-15 + (1.0 - 2e-15) * uniform01(s);
        double x = (alpha - std::log((1.0 - u) / u)) / beta;
        if (!std::isfinite(x) || x < -0.5 || x > 2.0e9) continue;
        int64_t n = (int64_t)std::floor(x + 0.5);
        if (n < 0 || n > 2147483647LL) continue;
        double v = 1e-15 + (1.0 - 2e-15) * uniform01(s);
        double y = alpha - beta * x;
        double ay = std::fabs(y);
        double lhs = std::log(v) - ay - 2.0 * std::log1p(std::exp(-ay));
        double rhs = k_c + (double)n * log_lam - std::lgamma((double)n + 1.0);
        if (lhs <= rhs) {
            return (int32_t)n;
        }
    }
}

// Stable exact exponential coupling coefficient:
//   c_mg = (tau_s / (tau_m - tau_s)) * (exp(-dt/tau_m) - exp(-dt/tau_s))
// Accurate for small dt/tau, large dt/tau (factors out larger exponential), and tau_m == tau_s.
static inline double compute_c_mg(double dt, double tm, double ts) {
    const double km = dt / tm;
    const double ks = dt / ts;
    const double scale = std::max(tm, ts);
    if (std::fabs(tm - ts) <= 1e-6 * scale) {
        const double eps = (tm - ts) / tm;
        return km * std::exp(-km) * (1.0 - 0.5 * eps * km);
    }
    if (tm > ts) {
        // exp(-km) > exp(-ks): factor out exp(-km) -> exp(-km) * (-expm1(-(ks - km)))
        return (ts / (tm - ts)) * std::exp(-km) * (-std::expm1(-(ks - km)));
    } else {
        // exp(-ks) > exp(-km): factor out exp(-ks) -> exp(-ks) * (-expm1(-(km - ks)))
        return (ts / (ts - tm)) * std::exp(-ks) * (-std::expm1(-(km - ks)));
    }
}

extern "C" {

SimState* sim_create(
    int32_t n,
    int64_t nnz,
    const int64_t *ip,
    const int32_t *ix,
    const float *w,
    const int32_t *dly,
    float dt,
    float tau_s,
    const float *tau_m,
    const float *v_thr,
    const int32_t *refr_steps,
    int32_t max_jitter
) {
    try {
        if (n <= 0 || nnz < 0 || !ip || !tau_m || !v_thr || !refr_steps) return nullptr;
        if (nnz > 0 && (!ix || !w || !dly)) return nullptr;
        if (!(dt > 0.0f) || !std::isfinite(dt) || !(tau_s > 0.0f) || !std::isfinite(tau_s)) return nullptr;
        if (ip[0] != 0 || ip[n] != nnz) return nullptr;
        for (int32_t i = 0; i < n; i++) {
            if (ip[i + 1] < ip[i]) return nullptr;
            if (!(tau_m[i] > 0.0f) || !std::isfinite(tau_m[i]) || !std::isfinite(v_thr[i])) return nullptr;
        }
        int32_t md = 0;
        for (int64_t e = 0; e < nnz; e++) {
            if (ix[e] < 0 || ix[e] >= n || !std::isfinite(w[e]) || dly[e] < 0) return nullptr;
            if (dly[e] > md) md = dly[e];
        }

        auto S = std::make_unique<SimState>();
        S->n = n;
        S->dt = (double)dt;
        S->tau_s = (double)tau_s;
        S->shiu_exact_refractory = false;
        S->poisoned = false;
        const double dt_d = (double)dt;
        const double ts_d = (double)tau_s;
        S->alpha_s = std::exp(-dt_d / ts_d);
        if (!std::isfinite(S->alpha_s) || !(S->alpha_s < 1.0)) return nullptr;
        S->ip.assign(ip, ip + n + 1);
        if (nnz > 0) {
            S->ix.assign(ix, ix + nnz);
            S->w.assign(w, w + nnz);
            S->dly.assign(dly, dly + nnz);
        }

        S->max_delay = md;
        S->max_jitter = max_jitter > 0 ? max_jitter : 0;
        int64_t rs64 = (int64_t)md + (int64_t)S->max_jitter + 4LL;
        if (rs64 > 10000000LL) return nullptr;
        S->ring_size = (int32_t)rs64;
        S->ring.resize((size_t)S->ring_size);

        S->alpha_m.resize((size_t)n);
        S->c_mg.resize((size_t)n);
        S->c_mi.resize((size_t)n);
        S->v_thr.resize((size_t)n);
        S->refr_steps.resize((size_t)n);

        for (int32_t i = 0; i < n; i++) {
            S->refr_steps[i] = refr_steps[i] > 0 ? refr_steps[i] : 0;
            S->v_thr[i] = (double)v_thr[i];
            const double tm_d = (double)tau_m[i];
            double am = std::exp(-dt_d / tm_d);
            double cmi = -std::expm1(-dt_d / tm_d);
            double cmg = compute_c_mg(dt_d, tm_d, ts_d);
            if (!std::isfinite(am) || !(am < 1.0) || !std::isfinite(cmi) || !(cmi > 0.0) || !std::isfinite(cmg)) return nullptr;
            S->alpha_m[i] = am;
            S->c_mi[i] = cmi;
            S->c_mg[i] = cmg;
        }

        S->V.assign((size_t)n, 0.0);
        S->G.assign((size_t)n, 0.0);
        S->C.assign((size_t)n, 0);
        S->Iext.assign((size_t)n, 0.0);
        S->bin_buf.assign((size_t)n, 0.0);
        S->bin_mark.assign((size_t)n, 0);
        S->g_acc.init(n);
        S->bin_acc.init(n);
        S->i_acc.init(n);
        S->keep.assign((size_t)n, 1);
        S->deleted.assign((size_t)n, 0);
        S->jmask.assign((size_t)n, 0);
        S->jitter_D = 1;
        S->jitter_fixed = -1;
        S->rng_poi = 123456789ULL;
        uint64_t jit_init = 123456789ULL ^ 0xD1B54A32D192ED03ULL;
        S->rng_jit = splitmix64(jit_init);
        S->t_cursor = 0u;
        S->last_spikes.reserve((size_t)n);
        S->touched_bin.reserve((size_t)n);
        return S.release();
    } catch (...) {
        return nullptr;
    }
}

void sim_set_shiu_exact_refractory(SimState *S, int32_t enable) {
    if (!S) return;
    std::lock_guard<std::mutex> lock(S->mtx);
    S->shiu_exact_refractory = (enable != 0);
}

void sim_destroy(SimState *S) {
    delete S;
}

int32_t sim_reset(
    SimState *S,
    const float *V0,
    const float *G0,
    const uint8_t *keep,
    const uint8_t *deleted,
    const uint8_t *jmask,
    int32_t jitter_D,
    int32_t jitter_fixed,
    uint64_t seed
) {
    if (!S) return -1;
    std::lock_guard<std::mutex> lock(S->mtx);
    if (V0) {
        for (int32_t i = 0; i < S->n; i++) {
            if (!std::isfinite(V0[i])) return -1;
        }
    }
    if (G0) {
        for (int32_t i = 0; i < S->n; i++) {
            if (!std::isfinite(G0[i])) return -1;
        }
    }
    if (V0) {
        for (int32_t i = 0; i < S->n; i++) S->V[i] = (double)V0[i];
    } else {
        std::fill(S->V.begin(), S->V.end(), 0.0);
    }

    if (G0) {
        for (int32_t i = 0; i < S->n; i++) S->G[i] = (double)G0[i];
    } else {
        std::fill(S->G.begin(), S->G.end(), 0.0);
    }

    std::fill(S->C.begin(), S->C.end(), 0);
    std::fill(S->Iext.begin(), S->Iext.end(), 0.0);
    std::fill(S->bin_buf.begin(), S->bin_buf.end(), 0.0);
    std::fill(S->bin_mark.begin(), S->bin_mark.end(), 0);
    S->g_acc.clear();
    S->bin_acc.clear();
    S->i_acc.clear();
    S->touched_bin.clear();

    if (keep) S->keep.assign(keep, keep + S->n);
    else std::fill(S->keep.begin(), S->keep.end(), 1);

    if (deleted) S->deleted.assign(deleted, deleted + S->n);
    else std::fill(S->deleted.begin(), S->deleted.end(), 0);

    if (jmask) S->jmask.assign(jmask, jmask + S->n);
    else std::fill(S->jmask.begin(), S->jmask.end(), 0);

    int32_t max_extra = S->max_jitter;
    S->jitter_D = jitter_D > 0 ? (jitter_D > max_extra + 1 ? max_extra + 1 : jitter_D) : 1;
    S->jitter_fixed = (jitter_fixed >= 0) ? (jitter_fixed > max_extra ? max_extra : jitter_fixed) : -1;
    S->rng_poi = seed;
    uint64_t jit_init = seed ^ 0xD1B54A32D192ED03ULL;
    S->rng_jit = splitmix64(jit_init);
    S->t_cursor = 0u;
    S->poisoned = false;
    for (auto &slot : S->ring) slot.clear();
    S->last_spikes.clear();
    return 0;
}

// Exact 4-term Shewchuk sum: prevents cancellation of small Iext beside huge cancelling V and G terms,
// while preserving exact DC steady state V - c_mi*V + c_mi*Iext == V at tiny dt/tau_m!
static inline double shewchuk_sum4(double a, double b, double c, double d) {
    double e[4];
    int n = 0;
    auto grow = [&](double x) {
        if (!std::isfinite(x)) { e[0] = x; n = 1; return; }
        if (n > 0 && !std::isfinite(e[0])) return;
        if (x == 0.0) return;
        int out = 0;
        for (int i = 0; i < n; i++) {
            double ai = e[i];
            double s = ai + x;
            if (!std::isfinite(s)) { e[0] = s; n = 1; return; }
            double bv = s - ai;
            double q = (ai - (s - bv)) + (x - bv);
            if (q != 0.0) e[out++] = q;
            x = s;
        }
        if (x != 0.0) e[out++] = x;
        n = out;
    };
    grow(a); grow(b); grow(c); grow(d);
    double s = 0.0;
    for (int i = 0; i < n; i++) s += e[i];
    return s;
}

static int32_t sim_step_unlocked(
    SimState *S,
    int32_t n_ext_g, const int32_t *ext_g_idx, const float *ext_g_val,
    int32_t n_ext_i, const int32_t *ext_i_idx, const float *ext_i_val,
    int32_t n_bin_query, const int32_t *bin_query_idx, float *bin_query_out,
    int32_t *out_spikes, int32_t max_out,
    const double *ext_g_val_d = nullptr
) {
    if (!S || S->poisoned) return -1;
    if (n_ext_g < 0 || (n_ext_g > 0 && (!ext_g_idx || (!ext_g_val && !ext_g_val_d)))) return -1;
    if (n_ext_i < 0 || (n_ext_i > 0 && (!ext_i_idx || !ext_i_val))) return -1;
    if (n_bin_query < 0 || (n_bin_query > 0 && (!bin_query_idx || !bin_query_out))) return -1;
    if (max_out < 0 || (max_out > 0 && !out_spikes)) return -1;
    // Validate ALL indices and finiteness of external inputs BEFORE mutating any dynamic state!
    const int32_t n = S->n;
    for (int32_t k = 0; k < n_ext_g; k++) {
        int32_t idx = ext_g_idx[k];
        double gv = ext_g_val_d ? ext_g_val_d[k] : (double)ext_g_val[k];
        if (idx < 0 || idx >= n || !std::isfinite(gv)) return -1;
    }
    for (int32_t k = 0; k < n_ext_i; k++) {
        int32_t idx = ext_i_idx[k];
        if (idx < 0 || idx >= n || !std::isfinite(ext_i_val[k])) return -1;
    }
    for (int32_t k = 0; k < n_bin_query; k++) {
        int32_t idx = bin_query_idx[k];
        if (idx < 0 || idx >= n) return -1;
    }
    try {
        const uint32_t rs_u = (uint32_t)S->ring_size;
        const int32_t cur_slot = (int32_t)S->t_cursor;
        const bool exact_ref = S->shiu_exact_refractory;

        // Clear previous tick's boundary arrivals so unqueried ticks never accumulate stale inputs
        for (int32_t idx : S->touched_bin) {
            S->bin_buf[idx] = 0.0;
            S->bin_mark[idx] = 0;
        }
        S->touched_bin.clear();

        // External continuous currents (cancellation-safe Shewchuk accumulation; validate before advancing state)
        if (n_ext_i > 0) {
            S->i_acc.clear();
            for (int32_t k = 0; k < n_ext_i; k++) {
                int32_t idx = ext_i_idx[k];
                if (!S->deleted[idx]) {
                    S->i_acc.add(idx, (double)ext_i_val[k]);
                }
            }
            bool iext_ok = true;
            for (int32_t idx : S->i_acc.touched) {
                double val = S->i_acc.value(idx);
                if (!std::isfinite(val)) {
                    iext_ok = false;
                    break;
                }
                S->Iext[idx] = val;
            }
            if (!iext_ok) {
                for (int32_t idx : S->i_acc.touched) S->Iext[idx] = 0.0;
                S->i_acc.clear();
                return -1;
            }
        }

        // 1) `groups` + `thresholds` (exact analytical exponential update in double:
        //    use increment form when alpha_m > 0.5 for exact DC gain at tiny dt/tau_m, and
        //    direct convex form when alpha_m <= 0.5 so huge |V0| never cancels Iext under large decay!)
        S->last_spikes.clear();
        const double as = S->alpha_s;
        bool state_ok = true;
        for (int32_t i = 0; i < n; i++) {
            if (S->deleted[i]) continue;
            double g = S->G[i];
            double ie = S->Iext[i];
            if (S->C[i] > 0) {
                S->V[i] = 0.0;
                if (!exact_ref) {
                    S->G[i] = g * as;
                }
            } else {
                double v = (S->alpha_m[i] <= 0.5)
                    ? shewchuk_sum4(S->alpha_m[i] * S->V[i], S->c_mg[i] * g, S->c_mi[i] * ie, 0.0)
                    : shewchuk_sum4(S->V[i], -S->c_mi[i] * S->V[i], S->c_mg[i] * g, S->c_mi[i] * ie);
                // Check double finiteness here; float32 representability is checked AFTER spike resets in step 4
                // so a finite super-threshold transient that resets cleanly to V=0 never poisons a valid tick!
                if (!std::isfinite(v)) state_ok = false;
                if (v > S->v_thr[i]) {
                    S->last_spikes.push_back(i);
                }
                S->V[i] = v;
                S->G[i] = g * as;
            }
        }

        // Clear touched Iext entries
        if (n_ext_i > 0) {
            for (int32_t idx : S->i_acc.touched) S->Iext[idx] = 0.0;
            S->i_acc.clear();
        }
        if (!state_ok) {
            S->poisoned = true;
            return -1;
        }

        // 2) Schedule transmitted spikes with per-edge delay (bounded ring cursor, zero signed overflow UB)
        for (int32_t src : S->last_spikes) {
            if (!S->keep[src]) continue;
            int32_t extra = 0;
            if (S->jmask[src]) {
                if (S->jitter_fixed >= 0) {
                    extra = S->jitter_fixed;
                } else if (S->jitter_D > 1) {
                    extra = (int32_t)(splitmix64(S->rng_jit) % (uint64_t)S->jitter_D);
                }
            }
            int64_t e0 = S->ip[src], e1 = S->ip[src + 1];
            for (int64_t e = e0; e < e1; e++) {
                int32_t slot = (int32_t)(((uint64_t)S->t_cursor + (uint64_t)(uint32_t)S->dly[e] + (uint64_t)(uint32_t)extra) % (uint64_t)rs_u);
                S->ring[slot].push_back(Event{S->ix[e], S->w[e]});
            }
        }

        // 3) `synapses`: deliver scheduled arrivals for tick t + external synaptic jumps with
        //    order-invariant Shewchuk summation so cancelling arrivals never lose residual jumps!
        S->g_acc.clear();
        S->bin_acc.clear();

        auto &arrivals = S->ring[cur_slot];
        for (const Event &ev : arrivals) {
            if (S->deleted[ev.dst]) {
                S->bin_acc.add(ev.dst, (double)ev.w);
            } else if (!exact_ref || S->C[ev.dst] == 0) {
                S->g_acc.add(ev.dst, (double)ev.w);
            }
        }
        arrivals.clear();

        if (n_ext_g > 0) {
            for (int32_t k = 0; k < n_ext_g; k++) {
                int32_t idx = ext_g_idx[k];
                double gv = ext_g_val_d ? ext_g_val_d[k] : (double)ext_g_val[k];
                if (S->deleted[idx]) {
                    S->bin_acc.add(idx, gv);
                } else if (!exact_ref || S->C[idx] == 0) {
                    S->g_acc.add(idx, gv);
                }
            }
        }

        // Include decayed existing S->G[idx] inside the Shewchuk expansion BEFORE rounding to double
        // so arrivals cancelling existing G never lose small residual currents!
        for (int32_t idx : S->g_acc.touched) {
            if (S->G[idx] != 0.0) S->g_acc.add(idx, S->G[idx]);
            S->G[idx] = S->g_acc.value(idx);
        }
        S->g_acc.clear();

        for (int32_t idx : S->bin_acc.touched) {
            S->bin_mark[idx] = 1;
            S->touched_bin.push_back(idx);
            S->bin_buf[idx] = S->bin_acc.value(idx);
        }
        S->bin_acc.clear();

        // 4) Decrement active refractory counters, apply `resets` for neurons that spiked at tick t,
        //    then validate float32 representability on the post-reset state that survives the tick!
        for (int32_t i = 0; i < n; i++) {
            if (!S->deleted[i] && S->C[i] > 0) S->C[i]--;
        }
        for (int32_t spk : S->last_spikes) {
            S->V[spk] = 0.0;
            if (exact_ref) S->G[spk] = 0.0;
            S->C[spk] = S->refr_steps[spk];
        }
        for (int32_t i = 0; i < n; i++) {
            if (!S->deleted[i]) {
                if (!std::isfinite(S->V[i]) || !std::isfinite((float)S->V[i]) ||
                    !std::isfinite(S->G[i]) || !std::isfinite((float)S->G[i])) {
                    state_ok = false;
                }
            }
        }
        for (int32_t idx : S->touched_bin) {
            if (!std::isfinite(S->bin_buf[idx]) || !std::isfinite((float)S->bin_buf[idx])) state_ok = false;
        }
        if (!state_ok) {
            S->poisoned = true;
            return -1;
        }

        // 5) Copy out current-tick boundary arrivals (read-only; supports duplicate queries cleanly)
        if (n_bin_query > 0) {
            for (int32_t k = 0; k < n_bin_query; k++) {
                int32_t idx = bin_query_idx[k];
                bin_query_out[k] = (idx >= 0 && idx < n) ? (float)S->bin_buf[idx] : 0.0f;
            }
        }

        S->t_cursor = (S->t_cursor + 1u) % rs_u;
        int32_t nspk = (int32_t)S->last_spikes.size();
        if (out_spikes && max_out > 0) {
            int32_t m = nspk < max_out ? nspk : max_out;
            std::memcpy(out_spikes, S->last_spikes.data(), sizeof(int32_t) * (size_t)m);
        }
        return nspk;
    } catch (...) {
        S->poisoned = true;
        return -1;
    }
}

int32_t sim_step(
    SimState *S,
    int32_t n_ext_g, const int32_t *ext_g_idx, const float *ext_g_val,
    int32_t n_ext_i, const int32_t *ext_i_idx, const float *ext_i_val,
    int32_t n_bin_query, const int32_t *bin_query_idx, float *bin_query_out,
    int32_t *out_spikes, int32_t max_out
) {
    if (!S) return -1;
    std::lock_guard<std::mutex> lock(S->mtx);
    return sim_step_unlocked(
        S, n_ext_g, ext_g_idx, ext_g_val,
        n_ext_i, ext_i_idx, ext_i_val,
        n_bin_query, bin_query_idx, bin_query_out,
        out_spikes, max_out
    );
}

// Fast batched pure-C++ rollout with exact Poisson drive and duplicate-safe recording.
// Writes `n_bins = (T + bin_steps - 1) / bin_steps` rows of `n_rec` spike counts.
// Returns 0 on success, -1 on invalid arguments (including Poisson mean > 1e9 or non-finite inputs) or allocation failure.
int32_t sim_run_binned(
    SimState *S,
    int32_t T,
    int32_t bin_steps,
    int32_t n_poi, const int32_t *poi_idx, const float *poi_hz, float w_poi,
    int32_t n_cur, const int32_t *cur_idx, const float *cur_mv,
    int32_t n_rec, const int32_t *rec_idx, int32_t *out_counts
) {
    if (!S) return -1;
    std::lock_guard<std::mutex> lock(S->mtx);
    if (S->poisoned || T <= 0 || bin_steps <= 0 || n_rec < 0) return -1;
    if (n_rec > 0 && (!rec_idx || !out_counts)) return -1;
    if (n_poi < 0 || (n_poi > 0 && (!poi_idx || !poi_hz))) return -1;
    if (n_cur < 0 || (n_cur > 0 && (!cur_idx || !cur_mv))) return -1;
    if (n_poi > 0 && !std::isfinite(w_poi)) return -1;
    const int64_t n_bins = ((int64_t)T + (int64_t)bin_steps - 1LL) / (int64_t)bin_steps;
    size_t out_elems = 0, out_bytes = 0, poi_elems = 0, poi_bytes = 0, cur_elems = 0, cur_bytes = 0;
    if (!checked_mul_size((size_t)n_bins, (size_t)n_rec, out_elems) ||
        !checked_mul_size(out_elems, sizeof(int32_t), out_bytes) ||
        !checked_mul_size((size_t)T, (size_t)n_poi, poi_elems) ||
        !checked_mul_size(poi_elems, sizeof(float), poi_bytes) ||
        !checked_mul_size((size_t)T, (size_t)n_cur, cur_elems) ||
        !checked_mul_size(cur_elems, sizeof(float), cur_bytes)) {
        return -1;
    }
    const double dt_sec = (double)S->dt * 1e-3;
    // Validate ALL index arrays, buffer non-overlap, and schedule entries BEFORE mutating state!
    if (spans_overlap(out_counts, out_bytes, poi_idx, (size_t)n_poi * sizeof(int32_t)) ||
        spans_overlap(out_counts, out_bytes, poi_hz, poi_bytes) ||
        spans_overlap(out_counts, out_bytes, cur_idx, (size_t)n_cur * sizeof(int32_t)) ||
        spans_overlap(out_counts, out_bytes, cur_mv, cur_bytes) ||
        spans_overlap(out_counts, out_bytes, rec_idx, (size_t)n_rec * sizeof(int32_t))) {
        return -1;
    }
    for (int32_t k = 0; k < n_poi; k++) {
        if (poi_idx[k] < 0 || poi_idx[k] >= S->n) return -1;
    }
    for (int32_t k = 0; k < n_cur; k++) {
        if (cur_idx[k] < 0 || cur_idx[k] >= S->n) return -1;
    }
    for (int32_t r = 0; r < n_rec; r++) {
        if (rec_idx[r] < 0 || rec_idx[r] >= S->n) return -1;
    }
    for (size_t k = 0; k < poi_elems; k++) {
        float r = poi_hz[k];
        if (!std::isfinite(r) || (double)r * dt_sec > 1.0e9) return -1;
    }
    for (size_t k = 0; k < cur_elems; k++) {
        if (!std::isfinite(cur_mv[k])) return -1;
    }
    try {
        if (out_bytes > 0) {
            std::memset(out_counts, 0, out_bytes);
        }

        std::vector<int32_t> rec_head((size_t)S->n, -1);
        std::vector<int32_t> rec_next(n_rec > 0 ? (size_t)n_rec : 0, -1);
        if (n_rec > 0 && rec_idx) {
            for (int32_t r = 0; r < n_rec; r++) {
                int32_t nid = rec_idx[r];
                if (nid >= 0 && nid < S->n) {
                    rec_next[r] = rec_head[nid];
                    rec_head[nid] = r;
                }
            }
        }

        std::vector<int32_t> ext_g_idx;
        std::vector<double> ext_g_val_d;
        if (n_poi > 0) {
            ext_g_idx.reserve((size_t)n_poi);
            ext_g_val_d.reserve((size_t)n_poi);
        }

        for (int32_t t = 0; t < T; t++) {
            ext_g_idx.clear();
            ext_g_val_d.clear();
            if (n_poi > 0) {
                const float *rh = poi_hz + (size_t)t * (size_t)n_poi;
                for (int32_t k = 0; k < n_poi; k++) {
                    float r = rh[k];
                    if (r > 0.0f) {
                        int32_t n_arr = poisson_sample((double)r * dt_sec, S->rng_poi);
                        if (n_arr > 0) {
                            // Carry aggregate in double through delivery so blocked refractory arrivals
                            // never overflow float32 or poison the simulator before eligibility checks!
                            double gv = (double)w_poi * (double)n_arr;
                            if (!std::isfinite(gv)) { S->poisoned = true; return -1; }
                            ext_g_idx.push_back(poi_idx[k]);
                            ext_g_val_d.push_back(gv);
                        }
                    }
                }
            }
            const float *cm = (n_cur > 0) ? (cur_mv + (size_t)t * (size_t)n_cur) : nullptr;
            int32_t rc = sim_step_unlocked(
                S,
                (int32_t)ext_g_idx.size(), ext_g_idx.data(), nullptr,
                n_cur, cur_idx, cm,
                0, nullptr, nullptr,
                nullptr, 0,
                ext_g_val_d.data()
            );
            if (rc < 0) return -1;
            if (n_rec > 0 && out_counts) {
                const int64_t b = (int64_t)t / (int64_t)bin_steps;
                int32_t *row = out_counts + (size_t)(b * (int64_t)n_rec);
                for (int32_t spk : S->last_spikes) {
                    for (int32_t r = rec_head[spk]; r >= 0; r = rec_next[r]) {
                        row[r]++;
                    }
                }
            }
        }
        return 0;
    } catch (...) {
        S->poisoned = true;
        return -1;
    }
}

void sim_get_state(SimState *S, float *V_out, float *G_out, int32_t *C_out) {
    if (!S) return;
    std::lock_guard<std::mutex> lock(S->mtx);
    if (V_out) {
        for (int32_t i = 0; i < S->n; i++) V_out[i] = (float)S->V[i];
    }
    if (G_out) {
        for (int32_t i = 0; i < S->n; i++) G_out[i] = (float)S->G[i];
    }
    if (C_out) std::memcpy(C_out, S->C.data(), sizeof(int32_t) * (size_t)S->n);
}

}  // extern "C"
