#pragma once
// engine/src/glimmer/glimmer_tree.hpp
// Cleanroom DFlash-2 probability-optimal 16-node draft tree builder & greedy verifier helpers.
//
// Host-only C++17 header: zero CUDA runtime dependencies so unit tests and CPU references
// can verify invariants identically across backends.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace strata::glimmer {

inline constexpr int kTreeMaxW = 16;
inline constexpr int kTreeMaxRows = 15;
inline constexpr int kTreeTopK = 16;

// Fixed-size POD carrying optional SuffixDrafter root & depth-1 branch grafts into Tree-16 selection.
// Kept <= 128 bytes so async H2D fits in a single pinned DMA alongside anchor upload.
struct TreeSuffixGrafts {
    int32_t root_len = 0;         // 0..4 root continuation tokens after anchor
    int32_t n_branches = 0;       // 0..2 depth-1 runner-up branch grafts from peek_branch_grafts
    int32_t max_grafts = 0;       // 0..3 max low-probability tail leaves eligible for grafting
    int32_t pad0 = 0;
    int32_t root_toks[4] = {};
    int32_t branch_packed[12] = {}; // 2 x {trigger_tok, cont_len(1..4), c0, c1, c2, c3}
};

// Fixed-size POD mapping compacted output positions 0..commit_n-1 to tree node indices.
// Passed by value into compaction CUDA kernels (zero H2D latency).
struct TreeCompactIndices {
    int8_t src[kTreeMaxW] = {};
    int32_t commit_n = 1;

    constexpr bool is_identity() const noexcept {
        for (int i = 0; i < commit_n; ++i) {
            if (src[i] != i) return false;
        }
        return true;
    }
};

struct DFlashTreePlan {
    int32_t token_ids[kTreeMaxW] = {};
    int32_t parent[kTreeMaxW] = {};
    int32_t depth[kTreeMaxW] = {};
    uint16_t attn_mask[kTreeMaxW] = {};
    float node_prob[kTreeMaxW] = {};
    int32_t cand_idx[kTreeMaxW] = {};
    int count = kTreeMaxW;
};

template <typename CandT>
inline void cpu_dflash_softmax_row(
    const float* raw_scores,
    const CandT* cands,
    int row_cnt,
    int vocab,
    float inv_tau,
    float* out_probs,
    bool* out_real) noexcept {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    float mx = neg_inf;
    int valid_n = 0;
    for (int c = 0; c < kTreeTopK; ++c) {
        const bool ok = (c < row_cnt) && cands[c].id >= 0 && cands[c].id < vocab &&
                        !std::isnan(cands[c].score) && !std::isnan(raw_scores[c]) &&
                        std::isfinite(raw_scores[c]);
        out_real[c] = ok;
        if (ok) {
            const float z = raw_scores[c] * inv_tau;
            if (valid_n == 0 || z > mx) mx = z;
            ++valid_n;
        }
    }
    if (valid_n == 0) {
        for (int c = 0; c < kTreeTopK; ++c) out_probs[c] = 0.0f;
        return;
    }
    float sum = 0.0f;
    for (int c = 0; c < kTreeTopK; ++c) {
        if (out_real[c]) {
            const float e = std::exp(raw_scores[c] * inv_tau - mx);
            out_probs[c] = e;
            sum += e;
        } else {
            out_probs[c] = 0.0f;
        }
    }
    const float inv_s = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int c = 0; c < kTreeTopK; ++c) {
        out_probs[c] *= inv_s;
    }
}

// CPU reference for Expected-Acceptance Bellman DP (or log-prob Viterbi) over 15x16 lattice.
// scores0[16] holds row 0 scores given anchor_id.
// scores_pair[14][16][16] holds row r (1..14) scores for (pred=p, succ=c).
template <typename CandT>
inline void cpu_dflash_bellman_from_scores(
    const CandT* cand,        // [15 * 16]
    const uint8_t* cand_cnt,  // [15] or nullptr
    const float* scores0,     // [16]
    const float* scores_pair, // [14 * 16 * 16]
    int32_t anchor_id,
    int vocab,
    float tau,
    bool viterbi_log,
    int32_t* out_ids,         // [16]
    float* out_cand_q,        // [15 * 16] or nullptr
    float* out_surv) noexcept // [16] or nullptr
{
    const float inv_tau = 1.0f / std::max(0.1f, std::min(10.0f, tau));
    const int32_t safe_anchor = (anchor_id >= 0 && anchor_id < vocab) ? anchor_id : 0;

    bool real[kTreeMaxRows][kTreeTopK] = {};
    float p0[kTreeTopK] = {};
    float prob[kTreeMaxRows - 1][kTreeTopK][kTreeTopK] = {};

    const int cnt0 = cand_cnt ? static_cast<int>(cand_cnt[0]) : kTreeTopK;
    cpu_dflash_softmax_row(scores0, cand, cnt0, vocab, inv_tau, p0, real[0]);

    for (int r = 1; r < kTreeMaxRows; ++r) {
        const int cnt_r = cand_cnt ? static_cast<int>(cand_cnt[r]) : kTreeTopK;
        for (int p = 0; p < kTreeTopK; ++p) {
            const float* row_sc = scores_pair + ((r - 1) * kTreeTopK + p) * kTreeTopK;
            bool dummy_real[kTreeTopK] = {};
            cpu_dflash_softmax_row(row_sc, cand + r * kTreeTopK, cnt_r, vocab, inv_tau,
                                   prob[r - 1][p], dummy_real);
        }
        for (int c = 0; c < kTreeTopK; ++c) {
            real[r][c] = (c < cnt_r) && cand[r * kTreeTopK + c].id >= 0 &&
                         cand[r * kTreeTopK + c].id < vocab &&
                         !std::isnan(cand[r * kTreeTopK + c].score);
        }
    }

    float V_cur[kTreeTopK] = {};
    float V_nxt[kTreeTopK] = {};
    int arg_c[kTreeMaxRows][kTreeTopK] = {};
    const float neg_inf = -std::numeric_limits<float>::infinity();

    for (int r = kTreeMaxRows - 1; r >= 1; --r) {
        for (int p = 0; p < kTreeTopK; ++p) {
            bool has_win = false;
            float best_v = neg_inf;
            int best_c = -1;
            int32_t best_id = 0;
            for (int c = 0; c < kTreeTopK; ++c) {
                if (!real[r][c]) continue;
                const float pr = prob[r - 1][p][c];
                const float val = viterbi_log
                    ? (std::log(std::max(pr, 1e-30f)) + V_cur[c])
                    : (pr * (1.0f + V_cur[c]));
                const int32_t cid = cand[r * kTreeTopK + c].id;
                if (!has_win || val > best_v || (val == best_v && cid < best_id)) {
                    has_win = true;
                    best_v = val;
                    best_c = c;
                    best_id = cid;
                }
            }
            if (!has_win) {
                V_nxt[p] = 0.0f;
                arg_c[r][p] = -1;
            } else {
                V_nxt[p] = best_v;
                arg_c[r][p] = best_c;
            }
        }
        for (int p = 0; p < kTreeTopK; ++p) V_cur[p] = V_nxt[p];
    }

    // Row 0
    bool has_w0 = false;
    float best_v0 = neg_inf;
    int c0 = -1;
    int32_t best_id0 = 0;
    for (int c = 0; c < kTreeTopK; ++c) {
        if (!real[0][c]) continue;
        const float pr = p0[c];
        const float val = viterbi_log
            ? (std::log(std::max(pr, 1e-30f)) + V_cur[c])
            : (pr * (1.0f + V_cur[c]));
        const int32_t cid = cand[c].id;
        if (!has_w0 || val > best_v0 || (val == best_v0 && cid < best_id0)) {
            has_w0 = true;
            best_v0 = val;
            c0 = c;
            best_id0 = cid;
        }
    }

    out_ids[0] = safe_anchor;
    if (out_surv) out_surv[0] = 1.0f;
    int prev_c = c0;
    float cum_p = 1.0f;
    for (int r = 0; r < kTreeMaxRows; ++r) {
        const int chosen_c = (r == 0) ? c0 : ((prev_c >= 0) ? arg_c[r][prev_c] : -1);
        const bool ok = (chosen_c >= 0 && real[r][chosen_c]);
        const int32_t tok = ok ? cand[r * kTreeTopK + chosen_c].id : 0;
        out_ids[r + 1] = (tok >= 0 && tok < vocab) ? tok : 0;
        if (out_cand_q) {
            for (int c = 0; c < kTreeTopK; ++c) {
                out_cand_q[r * kTreeTopK + c] = (ok && c == chosen_c) ? 1.0f : 0.0f;
            }
        }
        if (ok) {
            const float step_p = (r == 0) ? p0[chosen_c] : prob[r - 1][prev_c][chosen_c];
            cum_p *= step_p;
        } else {
            cum_p = 0.0f;
        }
        if (out_surv) out_surv[r + 1] = cum_p;
        prev_c = ok ? chosen_c : -1;
    }
}

// CPU reference for probability-optimal best-first 16-node draft tree expansion.
// Guarantees every prefix 0..W-1 is the optimal W-node tree maximizing E[accepted] = sum_{v!=0} P(v).
template <typename CandT>
inline DFlashTreePlan cpu_dflash_build_tree16_from_scores(
    const CandT* cand,        // [15 * 16]
    const uint8_t* cand_cnt,  // [15] or nullptr
    const float* scores0,     // [16]
    const float* scores_pair, // [14 * 16 * 16]
    int32_t anchor_id,
    int vocab,
    float tau,
    float gamma = 1.0f,
    const float* row_alpha = nullptr,
    float tau_ramp = 0.0f,
    float logz_power = 0.0f) noexcept {
    DFlashTreePlan plan{};
    const float base_tau = std::max(0.1f, std::min(10.0f, tau));
    const float tr_clamped = std::max(0.0f, std::min(1.0f, tau_ramp));
    const float lp_clamped = std::max(0.0f, std::min(2.0f, logz_power));
    const float g_clamped = std::max(0.1f, std::min(1.0f, gamma));
    const int32_t safe_anchor = (anchor_id >= 0 && anchor_id < vocab) ? anchor_id : 0;

    auto row_alpha_scale = [&](int r) -> float {
        if (!row_alpha || lp_clamped <= 0.0f) return 1.0f;
        const float a = std::max(1e-4f, std::min(1.0f, row_alpha[r]));
        if (lp_clamped == 1.0f) return a;
        if (lp_clamped == 0.5f) return std::sqrt(a);
        return std::pow(a, lp_clamped);
    };

    bool real[kTreeMaxRows][kTreeTopK] = {};
    float p0[kTreeTopK] = {};
    float prob[kTreeMaxRows - 1][kTreeTopK][kTreeTopK] = {};

    const int cnt0 = cand_cnt ? static_cast<int>(cand_cnt[0]) : kTreeTopK;
    const float inv_tau0 = 1.0f / std::max(0.1f, std::min(10.0f, base_tau));
    const float alpha0 = row_alpha_scale(0);
    cpu_dflash_softmax_row(scores0, cand, cnt0, vocab, inv_tau0, p0, real[0]);
    for (int c = 0; c < kTreeTopK; ++c) p0[c] *= alpha0;
    for (int r = 1; r < kTreeMaxRows; ++r) {
        const int cnt_r = cand_cnt ? static_cast<int>(cand_cnt[r]) : kTreeTopK;
        const float row_tau = std::max(0.1f, std::min(10.0f, base_tau + tr_clamped * static_cast<float>(r)));
        const float inv_taur = 1.0f / row_tau;
        const float alphar = row_alpha_scale(r);
        for (int p = 0; p < kTreeTopK; ++p) {
            const float* row_sc = scores_pair + ((r - 1) * kTreeTopK + p) * kTreeTopK;
            bool dummy_real[kTreeTopK] = {};
            cpu_dflash_softmax_row(row_sc, cand + r * kTreeTopK, cnt_r, vocab, inv_taur,
                                   prob[r - 1][p], dummy_real);
            for (int c = 0; c < kTreeTopK; ++c) prob[r - 1][p][c] *= alphar;
        }
        for (int c = 0; c < kTreeTopK; ++c) {
            real[r][c] = (c < cnt_r) && cand[r * kTreeTopK + c].id >= 0 &&
                         cand[r * kTreeTopK + c].id < vocab &&
                         !std::isnan(cand[r * kTreeTopK + c].score);
        }
    }

    uint16_t expanded[kTreeMaxW] = {};
    plan.token_ids[0] = safe_anchor;
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.attn_mask[0] = 1u;
    plan.node_prob[0] = 1.0f;
    plan.cand_idx[0] = -1;
    plan.count = 1;

    for (int step = 1; step < kTreeMaxW; ++step) {
        bool found = false;
        float best_score = -1.0f;
        int best_u = 0;
        int best_c = 0;
        int32_t best_id = 0;

        for (int u = 0; u < step; ++u) {
            const int d = plan.depth[u];
            if (d >= kTreeMaxRows) continue;
            const float np = plan.node_prob[u];
            const int pc = plan.cand_idx[u];
            for (int c = 0; c < kTreeTopK; ++c) {
                if (((expanded[u] >> c) & 1u) != 0u) continue;
                if (!real[d][c]) continue;
                const float trans = ((d == 0) ? p0[c] : prob[d - 1][pc][c]) * g_clamped;
                const float sc = np * trans;
                const int32_t cid = cand[d * kTreeTopK + c].id;
                // Deterministic tie-break: higher score, then shallower parent index, then lowest token ID.
                if (!found || sc > best_score ||
                    (sc == best_score && (u < best_u || (u == best_u && cid < best_id)))) {
                    found = true;
                    best_score = sc;
                    best_u = u;
                    best_c = c;
                    best_id = cid;
                }
            }
        }
        if (!found) break;

        const int d = plan.depth[best_u];
        plan.token_ids[step] = (best_id >= 0 && best_id < vocab) ? best_id : 0;
        plan.parent[step] = best_u;
        plan.depth[step] = d + 1;
        plan.attn_mask[step] = static_cast<uint16_t>(plan.attn_mask[best_u] | (uint16_t(1u) << step));
        plan.node_prob[step] = best_score;
        plan.cand_idx[step] = best_c;
        expanded[best_u] = static_cast<uint16_t>(expanded[best_u] | (uint16_t(1u) << best_c));
        expanded[step] = 0u;
        plan.count = step + 1;
    }

    // Pad unused slots with parent=-2 so they can NEVER falsely match in verify_tree_greedy.
    for (int s = plan.count; s < kTreeMaxW; ++s) {
        plan.token_ids[s] = 0;
        plan.parent[s] = -2;
        plan.depth[s] = 1;
        plan.attn_mask[s] = static_cast<uint16_t>(1u | (uint16_t(1u) << s));
        plan.node_prob[s] = 0.0f;
        plan.cand_idx[s] = -1;
    }
    return plan;
}

// Greedy exact tree verification: walks from node 0 following target's argmax token among children.
// Returns accepted draft token count (excluding root and final bonus token).
inline int verify_tree_greedy(
    const int32_t* tree_toks,
    const int32_t* tree_parent,
    const int32_t* target_argmax,
    int W,
    int32_t* out_verified_tokens, // [commit_n] where commit_n = accepted + 1
    TreeCompactIndices& out_idx) noexcept {
    int cur = 0;
    int accepted = 0;
    out_idx.src[0] = 0;
    out_verified_tokens[0] = target_argmax[0];
    while (true) {
        const int32_t want = target_argmax[cur];
        int match = -1;
        for (int v = cur + 1; v < W; ++v) {
            if (tree_parent[v] == cur && tree_toks[v] == want) {
                match = v;
                break;
            }
        }
        if (match < 0) break;
        ++accepted;
        out_idx.src[accepted] = static_cast<int8_t>(match);
        out_verified_tokens[accepted] = target_argmax[match];
        cur = match;
    }
    out_idx.commit_n = accepted + 1;
    return accepted;
}

// Compute per-node primary child slot (smallest v > u with parent[v] == u, or -1 for leaves).
// Because best-first tree construction inserts higher-probability children first, the smallest
// child index is always the argmax-first primary branch for one-hot Leviathan verification.
inline void compute_tree_primary_slots(
    const int32_t* tree_parent,
    int W,
    int32_t* out_primary_slot) noexcept {
    const int lim = std::min(W, kTreeMaxW);
    for (int u = 0; u < lim; ++u) {
        int32_t prim = -1;
        if (tree_parent[u] != -2) {
            for (int v = u + 1; v < lim; ++v) {
                if (tree_parent[v] == u) {
                    prim = v;
                    break;
                }
            }
        }
        out_primary_slot[u] = prim;
    }
}

// Graft optional SuffixDrafter root and depth-1 branch echoes into unused pad slots or low-prob
// tail leaves (< 0.35f) of a best-first 16-node DFlash tree. Strictly preserves topological order
// (parent[s] < s), ancestor bitmasks, depth <= 15, and unique sibling tokens per parent.
// Matches GPU dflash_apply_tree_suffix_grafts bit-for-bit.
inline void cpu_apply_tree_suffix_grafts(
    DFlashTreePlan& plan,
    int vocab,
    const TreeSuffixGrafts& g) noexcept {
    int budget = std::max(0, std::min(3, g.max_grafts));
    if (budget <= 0 || vocab <= 0) return;

    uint16_t protected_mask = 1u; // bit 0 = root
    auto try_chain = [&](int start_cur, const int32_t* toks, int len) {
        if (start_cur < 0 || start_cur >= kTreeMaxW || plan.parent[start_cur] == -2) return;
        int cur = start_cur;
        int idx = 0;
        while (idx < len) {
            const int32_t want = toks[idx];
            if (want < 0 || want >= vocab) return;
            int found = -1;
            for (int v = cur + 1; v < kTreeMaxW; ++v) {
                if (plan.parent[v] == cur && plan.token_ids[v] == want) {
                    found = v;
                    break;
                }
            }
            if (found < 0) break;
            protected_mask = static_cast<uint16_t>(protected_mask | (uint16_t(1u) << found));
            cur = found;
            ++idx;
        }
        int valid_rem = 0;
        while (idx + valid_rem < len && valid_rem < budget &&
               plan.depth[cur] + valid_rem < kTreeMaxRows) {
            const int32_t want = toks[idx + valid_rem];
            if (want < 0 || want >= vocab) break;
            ++valid_rem;
        }
        if (valid_rem <= 0) return;

        uint16_t chosen_mask = 0u;
        int picked = 0;
        for (int s = kTreeMaxW - 1; s > cur && picked < valid_rem; --s) {
            if (((protected_mask >> s) & 1u) != 0u) continue;
            bool ok = (plan.parent[s] == -2);
            if (!ok && plan.node_prob[s] < 0.35f) {
                bool has_live_child = false;
                for (int j = s + 1; j < kTreeMaxW; ++j) {
                    if (plan.parent[j] == s && (((chosen_mask >> j) & 1u) == 0u)) {
                        has_live_child = true;
                        break;
                    }
                }
                ok = !has_live_child;
            }
            if (ok) {
                chosen_mask = static_cast<uint16_t>(chosen_mask | (uint16_t(1u) << s));
                ++picked;
            }
        }
        if (picked <= 0) return;

        for (int s = cur + 1; s < kTreeMaxW && idx < len && budget > 0; ++s) {
            if (((chosen_mask >> s) & 1u) == 0u) continue;
            const int32_t want = toks[idx];
            plan.token_ids[s] = want;
            plan.parent[s] = cur;
            plan.depth[s] = plan.depth[cur] + 1;
            plan.attn_mask[s] = static_cast<uint16_t>(plan.attn_mask[cur] | (uint16_t(1u) << s));
            plan.node_prob[s] = 0.35f;
            plan.cand_idx[s] = -1;
            protected_mask = static_cast<uint16_t>(protected_mask | (uint16_t(1u) << s));
            if (s + 1 > plan.count) plan.count = s + 1;
            cur = s;
            ++idx;
            --budget;
        }
    };

    const int rlen = std::max(0, std::min(4, g.root_len));
    if (rlen > 0) {
        try_chain(0, g.root_toks, rlen);
    }
    const int nbr = std::max(0, std::min(2, g.n_branches));
    for (int b = 0; b < nbr && budget > 0; ++b) {
        const int32_t trig = g.branch_packed[b * 6 + 0];
        const int clen = std::max(0, std::min(4, g.branch_packed[b * 6 + 1]));
        if (trig < 0 || trig >= vocab || clen <= 0) continue;
        int d1 = -1;
        for (int v = 1; v < kTreeMaxW; ++v) {
            if (plan.parent[v] == 0 && plan.token_ids[v] == trig) {
                d1 = v;
                break;
            }
        }
        if (d1 > 0) {
            protected_mask = static_cast<uint16_t>(protected_mask | (uint16_t(1u) << d1));
            try_chain(d1, &g.branch_packed[b * 6 + 2], clen);
        }
    }
}

struct TreeLeviathanWalkResult {
    int accepted = 0;
    int fork_rescued = 0;      // 1 if walk rescued at least once via a non-primary sibling branch
    int fork_bonus_tokens = 0; // accepted draft tokens gained at/after the first fork rescue
    TreeCompactIndices compact{};
};

// Lossless multi-branch Leviathan tree walk consuming per-node outputs of `k_verify_leviathan`
// in one-hot primary-child mode (`q(tree_toks[primary_slot[u]]) = 1.0`).
// At node `cur`:
//   - Emits `y = node_verified_ids[cur]` (exact target marginal distribution `p_cur`).
//   - If `node_primary_accept[cur]` is non-zero and `primary_slot[cur]` is in `[cur+1, W)`,
//     advances along the primary child (exact probability `p_cur(tok_primary)`).
//   - Otherwise (`y` was drawn from exact residual `p_cur(t)/(1 - p_cur(tok_primary))` for `t != tok_primary`,
//     or directly from `p_cur` at leaves), scans sibling children `v > cur` with `parent[v] == cur`
//     and `tree_toks[v] == y`: if matched, rescues losslessly into subtree `v` (exact probability
//     `(1 - p_cur(tok_primary)) * p_cur(y)/(1 - p_cur(tok_primary)) = p_cur(y)`).
//   - Total acceptance probability at every node `cur` equals the exact theoretical upper bound
//     `sum_{v child of cur} p_cur(tree_toks[v])` with zero distribution distortion.
inline TreeLeviathanWalkResult verify_tree_leviathan_walk(
    const int32_t* tree_toks,
    const int32_t* tree_parent,
    const int32_t* tree_primary_slot,
    const int32_t* node_verified_ids,
    const int32_t* node_primary_accept,
    int W,
    int32_t* out_verified_tokens) noexcept {
    TreeLeviathanWalkResult res{};
    int cur = 0;
    bool rescued_any = false;
    res.compact.src[0] = 0;
    out_verified_tokens[0] = node_verified_ids[0];
    while (true) {
        const int32_t y = node_verified_ids[cur];
        int match = -1;
        bool is_fork = false;
        const int32_t prim = tree_primary_slot ? tree_primary_slot[cur] : -1;
        if (node_primary_accept && node_primary_accept[cur] != 0 &&
            prim > cur && prim < W && tree_parent[prim] == cur && tree_toks[prim] == y) {
            match = prim;
        } else {
            for (int v = cur + 1; v < W; ++v) {
                if (tree_parent[v] == cur && tree_toks[v] == y) {
                    match = v;
                    is_fork = (prim >= 0 && v != prim);
                    break;
                }
            }
        }
        if (match < 0) break;
        if (is_fork) rescued_any = true;
        ++res.accepted;
        if (rescued_any) ++res.fork_bonus_tokens;
        res.compact.src[res.accepted] = static_cast<int8_t>(match);
        out_verified_tokens[res.accepted] = node_verified_ids[match];
        cur = match;
    }
    res.fork_rescued = rescued_any ? 1 : 0;
    res.compact.commit_n = res.accepted + 1;
    return res;
}

// Opt-in zero-hot-path-overhead speculative metrics (`GLIMMER_SPEC_STATS=1`).
struct SpecTreeRunMetrics {
    int64_t rounds = 0;
    int64_t linear_rounds = 0;
    int64_t tree_rounds = 0;
    int64_t cond_loop_rounds = 0;
    int64_t suffix_rounds = 0;
    int64_t drafts_offered = 0;
    int64_t accepted_total = 0;
    int64_t accepted_dflash = 0;
    int64_t accepted_suffix = 0;
    int64_t fork_rescue_rounds = 0;
    int64_t fork_rescue_tokens = 0;
    int max_accept_streak = 0;
    double ttft_ms = 0.0;
    double tok_per_s = 0.0;
    int generated_tokens = 0;

    inline std::string to_json(const char* mode_label) const {
        const double mean_acc = (rounds > 0)
                                    ? (static_cast<double>(accepted_total) / static_cast<double>(rounds))
                                    : 0.0;
        const double acc_rate = (drafts_offered > 0)
                                    ? (static_cast<double>(accepted_total) / static_cast<double>(drafts_offered))
                                    : 0.0;
        char buf[640];
        std::snprintf(
            buf, sizeof(buf),
            "{\"mode\":\"%s\",\"generated\":%d,\"rounds\":%lld,\"linear_rounds\":%lld,"
            "\"tree_rounds\":%lld,\"cond_loop_rounds\":%lld,\"suffix_rounds\":%lld,"
            "\"drafts_offered\":%lld,\"accepted_total\":%lld,\"accepted_dflash\":%lld,"
            "\"accepted_suffix\":%lld,\"fork_rescue_rounds\":%lld,\"fork_rescue_tokens\":%lld,"
            "\"max_accept_streak\":%d,\"mean_accept_per_round\":%.3f,\"accept_rate\":%.4f,"
            "\"ttft_ms\":%.2f,\"tok_per_s\":%.2f}",
            mode_label ? mode_label : "unknown",
            generated_tokens,
            static_cast<long long>(rounds),
            static_cast<long long>(linear_rounds),
            static_cast<long long>(tree_rounds),
            static_cast<long long>(cond_loop_rounds),
            static_cast<long long>(suffix_rounds),
            static_cast<long long>(drafts_offered),
            static_cast<long long>(accepted_total),
            static_cast<long long>(accepted_dflash),
            static_cast<long long>(accepted_suffix),
            static_cast<long long>(fork_rescue_rounds),
            static_cast<long long>(fork_rescue_tokens),
            max_accept_streak,
            mean_acc,
            acc_rate,
            ttft_ms,
            tok_per_s);
        return std::string(buf);
    }
};

} // namespace strata::glimmer
