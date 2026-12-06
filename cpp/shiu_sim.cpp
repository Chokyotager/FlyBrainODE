// Event-driven heterogeneous-delay Shiu-LIF whole-brain simulator with live Swap-In / Relink hook.
// Exact analytical exponential integration of:
//   dv/dt = (-v + g + I_ext) / tau_m
//   dg/dt = -g / tau_s
// Shifted coordinates: v_rest = v_reset = 0.0 mV, v_thr = 7.0 mV (Shiu et al. 2024: -52 -> -45 mV).
// Supports:
//   - Per-neuron tau_m, v_thr, refr_steps
//   - Per-edge weight (float32) and integer delay_steps (>= 1)
//   - Transmission suppression (keep), count-preserving timing jitter / fixed delay
//   - Live closed-loop Swap-In / Relink: mark a subset S as `deleted[i] = 1`; the engine routes
//     incoming boundary synaptic arrivals for S into `boundary_in[i]` (cleared each step) and
//     accepts external boundary injections `inject_g` for live neurons outside S.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct Event {
    int32_t dst;
    float w;
};

struct SimState {
    int32_t n;
    int32_t max_delay;
    float dt;
    float tau_s;
    float alpha_s;

    // Graph in CSC (column j = presynaptic neuron j -> outgoing edges ip[j]..ip[j+1])
    std::vector<int64_t> ip;
    std::vector<int32_t> ix;
    std::vector<float> w;
    std::vector<int32_t> dly;

    // Per-neuron biophysical constants (precomputed exact matrix-exponential coefficients)
    std::vector<float> alpha_m;   // exp(-dt / tau_m)
    std::vector<float> c_mg;      // (tau_s / (tau_m - tau_s)) * (alpha_m - alpha_s)
    std::vector<float> c_mi;      // (1 - alpha_m)
    std::vector<float> v_thr;
    std::vector<int32_t> refr_steps;

    // Dynamic state
    std::vector<float> V;
    std::vector<float> G;
    std::vector<int32_t> C;
    std::vector<float> Iext;      // per-step continuous current scratch (cleared after use)
    std::vector<float> bin_buf;   // boundary incoming synaptic arrivals for deleted neurons
    std::vector<uint8_t> keep;    // 1 = transmits spikes, 0 = lesioned
    std::vector<uint8_t> deleted; // 1 = replaced by external Swap-In DSL module
    std::vector<uint8_t> jmask;   // 1 = jittered transmission
    int32_t jitter_D;
    int32_t jitter_fixed;
    uint64_t rng;
    int32_t t;

    // Circular event ring buffer of size ring_size = max_delay + max_jitter + 2
    int32_t ring_size;
    std::vector<std::vector<Event>> ring;
    std::vector<int32_t> last_spikes;
};

static inline uint64_t splitmix64(uint64_t &s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double uniform01(uint64_t &s) {
    return (splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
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
    SimState *S = new SimState();
    S->n = n;
    S->dt = dt;
    S->tau_s = tau_s;
    S->alpha_s = std::exp(-dt / tau_s);
    S->ip.assign(ip, ip + n + 1);
    S->ix.assign(ix, ix + nnz);
    S->w.assign(w, w + nnz);
    S->dly.assign(dly, dly + nnz);

    int32_t md = 1;
    for (int64_t k = 0; k < nnz; k++) {
        if (S->dly[k] > md) md = S->dly[k];
    }
    S->max_delay = md;
    S->ring_size = md + (max_jitter > 0 ? max_jitter : 0) + 4;
    S->ring.resize(S->ring_size);

    S->alpha_m.resize(n);
    S->c_mg.resize(n);
    S->c_mi.resize(n);
    S->v_thr.assign(v_thr, v_thr + n);
    S->refr_steps.assign(refr_steps, refr_steps + n);

    for (int32_t i = 0; i < n; i++) {
        float tm = tau_m[i];
        float am = std::exp(-dt / tm);
        S->alpha_m[i] = am;
        S->c_mi[i] = 1.0f - am;
        if (std::fabs(tm - tau_s) < 1e-4f) {
            S->c_mg[i] = (dt / tm) * am;
        } else {
            S->c_mg[i] = (tau_s / (tm - tau_s)) * (am - S->alpha_s);
        }
    }

    S->V.assign(n, 0.0f);
    S->G.assign(n, 0.0f);
    S->C.assign(n, 0);
    S->Iext.assign(n, 0.0f);
    S->bin_buf.assign(n, 0.0f);
    S->keep.assign(n, 1);
    S->deleted.assign(n, 0);
    S->jmask.assign(n, 0);
    S->jitter_D = 1;
    S->jitter_fixed = -1;
    S->rng = 123456789ULL;
    S->t = 0;
    S->last_spikes.reserve(n / 10 + 64);
    return S;
}

void sim_destroy(SimState *S) {
    delete S;
}

void sim_reset(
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
    if (V0) S->V.assign(V0, V0 + S->n);
    else std::fill(S->V.begin(), S->V.end(), 0.0f);

    if (G0) S->G.assign(G0, G0 + S->n);
    else std::fill(S->G.begin(), S->G.end(), 0.0f);

    std::fill(S->C.begin(), S->C.end(), 0);
    std::fill(S->Iext.begin(), S->Iext.end(), 0.0f);
    std::fill(S->bin_buf.begin(), S->bin_buf.end(), 0.0f);

    if (keep) S->keep.assign(keep, keep + S->n);
    else std::fill(S->keep.begin(), S->keep.end(), 1);

    if (deleted) S->deleted.assign(deleted, deleted + S->n);
    else std::fill(S->deleted.begin(), S->deleted.end(), 0);

    if (jmask) S->jmask.assign(jmask, jmask + S->n);
    else std::fill(S->jmask.begin(), S->jmask.end(), 0);

    S->jitter_D = jitter_D > 0 ? jitter_D : 1;
    S->jitter_fixed = jitter_fixed;
    S->rng = seed;
    S->t = 0;
    for (auto &slot : S->ring) slot.clear();
    S->last_spikes.clear();
}

// Advance one step dt:
// 1) Deliver scheduled synaptic events arriving at current step t into G[dst] (or bin_buf[dst] if deleted[dst]).
// 2) Add optional external synaptic increments (ext_g_idx, ext_g_val) into G, and continuous current (ext_i_idx, ext_i_val) into Iext.
// 3) Integrate non-deleted neurons and detect spikes; schedule outgoing spikes into future ring slots.
// Returns number of spikes emitted; writes spike indices into out_spikes (if non-null, up to max_out).
int32_t sim_step(
    SimState *S,
    int32_t n_ext_g, const int32_t *ext_g_idx, const float *ext_g_val,
    int32_t n_ext_i, const int32_t *ext_i_idx, const float *ext_i_val,
    int32_t n_bin_query, const int32_t *bin_query_idx, float *bin_query_out,
    int32_t *out_spikes, int32_t max_out
) {
    const int32_t n = S->n;
    const int32_t rs = S->ring_size;
    const int32_t cur_slot = S->t % rs;

    // 1) Deliver synaptic arrivals for step t
    auto &arrivals = S->ring[cur_slot];
    for (const Event &ev : arrivals) {
        if (S->deleted[ev.dst]) {
            S->bin_buf[ev.dst] += ev.w;
        } else {
            S->G[ev.dst] += ev.w;
        }
    }
    arrivals.clear();

    // 2) External synaptic jumps (e.g., Poisson input or Swap-In DSL output currents)
    for (int32_t k = 0; k < n_ext_g; k++) {
        int32_t idx = ext_g_idx[k];
        if (!S->deleted[idx]) S->G[idx] += ext_g_val[k];
    }

    // 3) Copy out boundary arrivals requested by Swap-In DSL module and clear them
    for (int32_t k = 0; k < n_bin_query; k++) {
        int32_t idx = bin_query_idx[k];
        bin_query_out[k] = S->bin_buf[idx];
        S->bin_buf[idx] = 0.0f;
    }

    // 4) External continuous currents
    for (int32_t k = 0; k < n_ext_i; k++) {
        S->Iext[ext_i_idx[k]] += ext_i_val[k];
    }

    // 5) Exact exponential step for live neurons
    S->last_spikes.clear();
    const float as = S->alpha_s;
    for (int32_t i = 0; i < n; i++) {
        if (S->deleted[i]) continue;
        float g = S->G[i];
        float ie = S->Iext[i];
        if (S->C[i] > 0) {
            S->C[i]--;
            S->V[i] = 0.0f;
        } else {
            float v = S->alpha_m[i] * S->V[i] + S->c_mg[i] * g + S->c_mi[i] * ie;
            if (v >= S->v_thr[i]) {
                S->V[i] = 0.0f;
                S->C[i] = S->refr_steps[i];
                S->last_spikes.push_back(i);
            } else {
                S->V[i] = v;
            }
        }
        S->G[i] = g * as;
    }

    // Clear touched Iext entries
    for (int32_t k = 0; k < n_ext_i; k++) {
        S->Iext[ext_i_idx[k]] = 0.0f;
    }

    // 6) Schedule transmitted spikes with per-edge delay (+ optional jitter)
    for (int32_t src : S->last_spikes) {
        if (!S->keep[src]) continue;
        int32_t extra = 0;
        if (S->jmask[src] && S->jitter_D > 1) {
            extra = (S->jitter_fixed >= 0)
                        ? S->jitter_fixed
                        : (int32_t)(splitmix64(S->rng) % (uint64_t)S->jitter_D);
        }
        int64_t e0 = S->ip[src], e1 = S->ip[src + 1];
        for (int64_t e = e0; e < e1; e++) {
            int32_t slot = (S->t + S->dly[e] + extra) % rs;
            S->ring[slot].push_back(Event{S->ix[e], S->w[e]});
        }
    }

    S->t++;
    int32_t nspk = (int32_t)S->last_spikes.size();
    if (out_spikes && max_out > 0) {
        int32_t m = nspk < max_out ? nspk : max_out;
        std::memcpy(out_spikes, S->last_spikes.data(), sizeof(int32_t) * m);
    }
    return nspk;
}

// Fast batched pure-C++ rollout (no Python per-step overhead) with:
//   - Poisson external drive on `n_poi` neurons: rate_hz[t * n_poi + k] (Hz), weight w_poi (mV) added to G
//   - Continuous current on `n_cur` neurons: cur_mv[t * n_cur + k] (mV) added to Iext
//   - Binned spike count recording on `n_rec` neurons into bins of `bin_steps` ticks:
//     out_counts[bin * n_rec + r]
void sim_run_binned(
    SimState *S,
    int32_t T,
    int32_t bin_steps,
    int32_t n_poi, const int32_t *poi_idx, const float *poi_hz, float w_poi,
    int32_t n_cur, const int32_t *cur_idx, const float *cur_mv,
    int32_t n_rec, const int32_t *rec_idx, int32_t *out_counts
) {
    int32_t n_bins = (T + bin_steps - 1) / bin_steps;
    std::memset(out_counts, 0, sizeof(int32_t) * (size_t)n_bins * n_rec);

    // Map neuron id -> recording slot (-1 if not recorded)
    std::vector<int32_t> rec_map(S->n, -1);
    for (int32_t r = 0; r < n_rec; r++) rec_map[rec_idx[r]] = r;

    std::vector<int32_t> ext_g_idx;
    std::vector<float> ext_g_val;
    ext_g_idx.reserve(n_poi);
    ext_g_val.reserve(n_poi);

    const double dt_sec = (double)S->dt * 1e-3;

    for (int32_t t = 0; t < T; t++) {
        ext_g_idx.clear();
        ext_g_val.clear();
        if (n_poi > 0) {
            const float *rh = poi_hz + (size_t)t * n_poi;
            for (int32_t k = 0; k < n_poi; k++) {
                float r = rh[k];
                if (r > 0.0f) {
                    double p = 1.0 - std::exp(-(double)r * dt_sec);
                    if (uniform01(S->rng) < p) {
                        ext_g_idx.push_back(poi_idx[k]);
                        ext_g_val.push_back(w_poi);
                    }
                }
            }
        }
        const float *cm = (n_cur > 0) ? (cur_mv + (size_t)t * n_cur) : nullptr;
        sim_step(
            S,
            (int32_t)ext_g_idx.size(), ext_g_idx.data(), ext_g_val.data(),
            n_cur, cur_idx, cm,
            0, nullptr, nullptr,
            nullptr, 0
        );
        int32_t b = t / bin_steps;
        int32_t *row = out_counts + (size_t)b * n_rec;
        for (int32_t spk : S->last_spikes) {
            int32_t r = rec_map[spk];
            if (r >= 0) row[r]++;
        }
    }
}

void sim_get_state(SimState *S, float *V_out, float *G_out, int32_t *C_out) {
    if (V_out) std::memcpy(V_out, S->V.data(), sizeof(float) * S->n);
    if (G_out) std::memcpy(G_out, S->G.data(), sizeof(float) * S->n);
    if (C_out) std::memcpy(C_out, S->C.data(), sizeof(int32_t) * S->n);
}

}  // extern "C"
