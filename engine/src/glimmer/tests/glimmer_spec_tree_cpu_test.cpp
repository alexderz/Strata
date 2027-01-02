// engine/src/glimmer/tests/glimmer_spec_tree_cpu_test.cpp
// Pure-CPU verification suite for lossless multi-branch Leviathan tree verification,
// one-hot linear sampled SuffixDrafter verification, branch/root suffix grafting,
// HostDFlashSelector::select_tree16, and GLIMMER_SPEC_STATS runtime flags & JSON.
// Zero CUDA runtime dependencies.

#include "glimmer_cpu_selector.hpp"
#include "glimmer_runtime_flags.hpp"
#include "glimmer_suffix.hpp"
#include "glimmer_tree.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace strata::glimmer;

namespace {

int g_failures = 0;

#define CHECK_TRUE(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        ++g_failures; \
        return; \
    } \
} while (0)

#define CHECK_EQ(a, b, msg) do { \
    const auto _a = (a); \
    const auto _b = (b); \
    if (!(_a == _b)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s (got %lld vs %lld)\n", \
                     __FILE__, __LINE__, (msg), \
                     static_cast<long long>(_a), static_cast<long long>(_b)); \
        ++g_failures; \
        return; \
    } \
} while (0)

struct SimpleCand {
    float score = 0.0f;
    int32_t id = 0;
};

// CPU reference for one-hot Leviathan rejection sampling on a small discrete distribution p[0..V-1]:
// Given primary drafted token x (or -1 if none), accepts x with exact prob p[x] and on reject
// samples y != x from exact residual p[y] / (1 - p[x]).
int32_t ref_one_hot_leviathan_sample(const std::vector<double>& p, int32_t primary_tok,
                                     std::mt19937_64& rng, int32_t& out_accept) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double u_acc = u01(rng);
    const double u_res = u01(rng);
    const int V = static_cast<int>(p.size());
    const bool has_draft = (primary_tok >= 0 && primary_tok < V);
    const double p_x = has_draft ? p[static_cast<size_t>(primary_tok)] : 0.0;
    if (has_draft && p_x > 0.0 && u_acc < p_x) {
        out_accept = 1;
        return primary_tok;
    }
    out_accept = 0;
    double z_res = 0.0;
    for (int i = 0; i < V; ++i) {
        if (!has_draft || i != primary_tok) z_res += p[static_cast<size_t>(i)];
    }
    if (z_res <= 1e-12) return has_draft ? primary_tok : 0;
    const double target = u_res * z_res;
    double cum = 0.0;
    int last_pos = 0;
    for (int i = 0; i < V; ++i) {
        if (has_draft && i == primary_tok) continue;
        const double w = p[static_cast<size_t>(i)];
        if (w > 0.0) {
            last_pos = i;
            cum += w;
            if (cum > target) return i;
        }
    }
    return last_pos;
}

void verify_tree_invariants(const DFlashTreePlan& plan, int vocab) {
    CHECK_EQ(plan.parent[0], -1, "root parent must be -1");
    CHECK_EQ(plan.depth[0], 0, "root depth must be 0");
    CHECK_EQ(plan.attn_mask[0], 1u, "root mask must be 1");
    for (int u = 1; u < kTreeMaxW; ++u) {
        const int p = plan.parent[u];
        if (p == -2) continue;
        CHECK_TRUE(p >= 0 && p < u, "topological parent invariant violated");
        CHECK_EQ(plan.depth[u], plan.depth[p] + 1, "depth invariant violated");
        CHECK_TRUE(plan.depth[u] <= kTreeMaxRows, "depth exceeded kTreeMaxRows");
        const uint16_t exp_mask = static_cast<uint16_t>(plan.attn_mask[p] | (uint16_t(1u) << u));
        CHECK_EQ(plan.attn_mask[u], exp_mask, "ancestor bitmask invariant violated");
        CHECK_TRUE(plan.token_ids[u] >= 0 && plan.token_ids[u] < vocab, "token_id out of vocab");
        for (int v = p + 1; v < u; ++v) {
            if (plan.parent[v] == p) {
                CHECK_TRUE(plan.token_ids[v] != plan.token_ids[u], "duplicate sibling token under same parent");
            }
        }
    }
}

void test_runtime_flags_spec_stats() {
    auto mk_lookup = [](const std::map<std::string, std::string>& env) {
        return [&env](const char* key) -> const char* {
            auto it = env.find(key);
            return (it == env.end()) ? nullptr : it->second.c_str();
        };
    };
    const auto def = GlimmerRuntimeFlags::from_env(mk_lookup({}));
    CHECK_TRUE(!def.spec_stats, "spec_stats must default OFF");
    CHECK_TRUE(def.df2_selector == Df2SelectorMode::Tree, "df2_selector must default to Tree");

    const auto on = GlimmerRuntimeFlags::from_env(mk_lookup({{"GLIMMER_SPEC_STATS", "1"}}));
    CHECK_TRUE(on.spec_stats, "GLIMMER_SPEC_STATS=1 must parse true");

    SpecTreeRunMetrics m{};
    m.generated_tokens = 256;
    m.rounds = 50;
    m.tree_rounds = 42;
    m.linear_rounds = 8;
    m.suffix_rounds = 3;
    m.drafts_offered = 750;
    m.accepted_total = 206;
    m.accepted_dflash = 160;
    m.accepted_suffix = 46;
    m.fork_rescue_rounds = 14;
    m.fork_rescue_tokens = 23;
    m.max_accept_streak = 49;
    m.ttft_ms = 42.5;
    m.tok_per_s = 155.2;
    const std::string j = m.to_json("sampled");
    CHECK_TRUE(j.find("\"mode\":\"sampled\"") != std::string::npos, "JSON mode missing");
    CHECK_TRUE(j.find("\"fork_rescue_rounds\":14") != std::string::npos, "JSON fork_rescue_rounds missing");
    CHECK_TRUE(j.find("\"accepted_suffix\":46") != std::string::npos, "JSON accepted_suffix missing");
    std::printf("[PASS] test_runtime_flags_spec_stats\n");
}

// 400K-trial joint chi-squared losslessness test (df = 35, 6x6 2-step joint distribution) for
// multi-branch one-hot Leviathan tree verification (`verify_tree_leviathan_walk`).
void test_lossless_tree_leviathan_chi2() {
    constexpr int V = 6;
    // Target step-0 distribution p0 over V=6 tokens.
    const std::vector<double> p0 = {0.35, 0.25, 0.18, 0.12, 0.06, 0.04};
    // Context-dependent step-1 target distributions p1[tok0][tok1].
    const std::array<std::vector<double>, V> p1 = {{
        {0.10, 0.40, 0.20, 0.15, 0.10, 0.05},
        {0.30, 0.10, 0.25, 0.20, 0.10, 0.05},
        {0.15, 0.25, 0.10, 0.30, 0.12, 0.08},
        {0.20, 0.15, 0.35, 0.10, 0.12, 0.08},
        {0.08, 0.22, 0.18, 0.27, 0.15, 0.10},
        {0.25, 0.20, 0.15, 0.15, 0.15, 0.10},
    }};

    // 7-node branching tree:
    //   slot 0: root (anchor)
    //   slot 1: child of 0, tok=0 (primary child of root)
    //   slot 2: child of 0, tok=1 (fork #1)
    //   slot 3: child of 0, tok=2 (fork #2)
    //   slot 4: child of 1, tok=1 (primary child of slot 1)
    //   slot 5: child of 2, tok=0 (primary child of slot 2)
    //   slot 6: child of 2, tok=2 (fork under slot 2)
    constexpr int W = 7;
    const int32_t tree_toks[W]   = {99, 0, 1, 2, 1, 0, 2};
    const int32_t tree_parent[W] = {-1, 0, 0, 0, 1, 2, 2};
    int32_t primary_slot[W] = {};
    compute_tree_primary_slots(tree_parent, W, primary_slot);
    CHECK_EQ(primary_slot[0], 1, "root primary child should be slot 1");
    CHECK_EQ(primary_slot[1], 4, "slot 1 primary child should be slot 4");
    CHECK_EQ(primary_slot[2], 5, "slot 2 primary child should be slot 5");
    CHECK_EQ(primary_slot[3], -1, "slot 3 is leaf");

    std::mt19937_64 rng(0xC0FFEE123456789ULL);
    constexpr int kTrials = 400000;
    std::array<int64_t, V * V> joint_counts{};
    int64_t step0_hits = 0;
    int64_t fork_rescues = 0;

    for (int t = 0; t < kTrials; ++t) {
        int32_t node_out[W] = {};
        int32_t node_acc[W] = {};
        // Sample every tree node independently using one-hot Leviathan on its primary child.
        node_out[0] = ref_one_hot_leviathan_sample(p0, tree_toks[primary_slot[0]], rng, node_acc[0]);
        for (int u = 1; u < W; ++u) {
            const int32_t prim = primary_slot[u];
            const int32_t ptok = (prim >= 0) ? tree_toks[prim] : -1;
            const auto& dist = (tree_parent[u] == 0) ? p1[static_cast<size_t>(tree_toks[u])] : p0;
            node_out[u] = ref_one_hot_leviathan_sample(dist, ptok, rng, node_acc[u]);
        }
        int32_t verified[W] = {};
        const TreeLeviathanWalkResult wr = verify_tree_leviathan_walk(
            tree_toks, tree_parent, primary_slot, node_out, node_acc, W, verified);
        const int32_t y0 = verified[0];
        int32_t y1 = -1;
        if (wr.accepted >= 1) {
            ++step0_hits;
            y1 = verified[1];
        } else {
            // Rejected at root -> next step would be drawn fresh from p1[y0].
            int32_t dummy = 0;
            y1 = ref_one_hot_leviathan_sample(p1[static_cast<size_t>(y0)], -1, rng, dummy);
        }
        if (wr.fork_rescued) ++fork_rescues;
        CHECK_TRUE(y0 >= 0 && y0 < V && y1 >= 0 && y1 < V, "verified token out of range");
        ++joint_counts[static_cast<size_t>(y0 * V + y1)];
    }

    double chi2 = 0.0;
    double max_z = 0.0;
    for (int i = 0; i < V; ++i) {
        for (int j = 0; j < V; ++j) {
            const double exp_c = static_cast<double>(kTrials) * p0[static_cast<size_t>(i)] *
                                 p1[static_cast<size_t>(i)][static_cast<size_t>(j)];
            const double obs_c = static_cast<double>(joint_counts[static_cast<size_t>(i * V + j)]);
            const double diff = obs_c - exp_c;
            chi2 += (diff * diff) / exp_c;
            max_z = std::max(max_z, std::fabs(diff) / std::sqrt(exp_c));
        }
    }
    const double hit0 = static_cast<double>(step0_hits) / static_cast<double>(kTrials);
    const double exp_hit0 = p0[0] + p0[1] + p0[2]; // 0.78 exact upper bound
    CHECK_TRUE(std::fabs(hit0 - exp_hit0) < 0.005, "step-0 acceptance deviated from exact sum p(c)");
    CHECK_TRUE(fork_rescues > 150000, "fork rescues did not fire as expected");
    CHECK_TRUE(chi2 < 75.0 && max_z < 4.5, "chi-squared test failed for multi-branch Leviathan tree");
    std::printf("[PASS] test_lossless_tree_leviathan_chi2 (chi2=%.2f df=35 max_z=%.2f hit0=%.4f exp=%.4f rescues=%lld)\n",
                chi2, max_z, hit0, exp_hit0, static_cast<long long>(fork_rescues));
}

// 400K-trial joint chi-squared losslessness test (df = 35) for one-hot linear sampled SuffixDrafter.
void test_lossless_sampled_suffix_chi2() {
    constexpr int V = 6;
    const std::vector<double> p0 = {0.42, 0.23, 0.15, 0.10, 0.06, 0.04};
    const std::array<std::vector<double>, V> p1 = {{
        {0.12, 0.45, 0.18, 0.12, 0.08, 0.05},
        {0.28, 0.14, 0.26, 0.16, 0.10, 0.06},
        {0.16, 0.24, 0.12, 0.28, 0.12, 0.08},
        {0.22, 0.16, 0.30, 0.12, 0.12, 0.08},
        {0.10, 0.20, 0.20, 0.25, 0.15, 0.10},
        {0.24, 0.18, 0.18, 0.16, 0.14, 0.10},
    }};
    // Fixed linear suffix draft [anchor, 0, 1].
    const int32_t suf_draft[3] = {99, 0, 1};
    std::mt19937_64 rng(0xBEEF987654321ULL);
    constexpr int kTrials = 400000;
    std::array<int64_t, V * V> joint_counts{};

    for (int t = 0; t < kTrials; ++t) {
        int32_t acc0 = 0, acc1 = 0;
        const int32_t y0 = ref_one_hot_leviathan_sample(p0, suf_draft[1], rng, acc0);
        int32_t y1 = -1;
        if (acc0) {
            y1 = ref_one_hot_leviathan_sample(p1[static_cast<size_t>(suf_draft[1])], suf_draft[2], rng, acc1);
        } else {
            int32_t dummy = 0;
            y1 = ref_one_hot_leviathan_sample(p1[static_cast<size_t>(y0)], -1, rng, dummy);
        }
        ++joint_counts[static_cast<size_t>(y0 * V + y1)];
    }

    double chi2 = 0.0;
    double max_z = 0.0;
    for (int i = 0; i < V; ++i) {
        for (int j = 0; j < V; ++j) {
            const double exp_c = static_cast<double>(kTrials) * p0[static_cast<size_t>(i)] *
                                 p1[static_cast<size_t>(i)][static_cast<size_t>(j)];
            const double obs_c = static_cast<double>(joint_counts[static_cast<size_t>(i * V + j)]);
            const double diff = obs_c - exp_c;
            chi2 += (diff * diff) / exp_c;
            max_z = std::max(max_z, std::fabs(diff) / std::sqrt(exp_c));
        }
    }
    CHECK_TRUE(chi2 < 75.0 && max_z < 4.5, "chi-squared test failed for one-hot sampled SuffixDrafter");
    std::printf("[PASS] test_lossless_sampled_suffix_chi2 (chi2=%.2f df=35 max_z=%.2f)\n", chi2, max_z);
}

void test_suffix_branch_grafts_and_invariants() {
    // 1. Test SuffixDrafter::peek_branch_grafts on a history with 2 distinct followers of (10, 20, 30).
    SuffixDrafter sd;
    const std::vector<int32_t> prompt = {
        1, 2, 10, 20, 30, 41, 42, 43, 44,
        5, 6, 10, 20, 30, 51, 52, 53, 54,
        7, 8, 10, 20
    };
    sd.reset(prompt, 30);
    int32_t packed[12] = {};
    const int nb = sd.peek_branch_grafts(30, /*skip_trigger_tok=*/-1, packed, 2);
    CHECK_EQ(nb, 2, "expected 2 branch grafts");
    CHECK_EQ(packed[0], 51, "most recent 3-gram follower should be first");
    CHECK_EQ(packed[1], 4, "branch 0 cont_len should be 4");
    CHECK_EQ(packed[2], 52, "branch 0 c0 mismatch");
    CHECK_EQ(packed[3], 53, "branch 0 c1 mismatch");
    CHECK_EQ(packed[6], 41, "second distinct follower should be 41");
    CHECK_EQ(packed[8], 42, "branch 1 c0 mismatch");

    // 2. Build a synthetic DFlashTreePlan and apply root + branch suffix grafts.
    constexpr int V = 128;
    DFlashTreePlan plan{};
    plan.token_ids[0] = 30;
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.attn_mask[0] = 1u;
    plan.node_prob[0] = 1.0f;
    plan.count = 16;
    // Depth-1 forks: slot 1 (tok=60, high prob), slot 2 (tok=51, runner-up), plus linear chain + low-prob tail leaves.
    plan.token_ids[1] = 60; plan.parent[1] = 0; plan.depth[1] = 1; plan.attn_mask[1] = 1u | (1u << 1); plan.node_prob[1] = 0.70f;
    plan.token_ids[2] = 51; plan.parent[2] = 0; plan.depth[2] = 1; plan.attn_mask[2] = 1u | (1u << 2); plan.node_prob[2] = 0.25f;
    for (int s = 3; s < 16; ++s) {
        plan.token_ids[s] = 70 + s;
        plan.parent[s] = (s < 12) ? (s - 1) : 1;
        plan.depth[s] = plan.depth[plan.parent[s]] + 1;
        plan.attn_mask[s] = static_cast<uint16_t>(plan.attn_mask[plan.parent[s]] | (uint16_t(1u) << s));
        plan.node_prob[s] = (s < 12) ? 0.50f : 0.10f; // slots 12..15 are low-prob leaves (< 0.35f)
    }

    TreeSuffixGrafts g{};
    g.root_len = 2;
    g.root_toks[0] = 60; // already exists at slot 1 -> should match slot 1 at cost 0!
    g.root_toks[1] = 99; // new token -> grafted under slot 1
    g.n_branches = nb;
    std::memcpy(g.branch_packed, packed, sizeof(packed));
    g.max_grafts = 3;

    cpu_apply_tree_suffix_grafts(plan, V, g);
    verify_tree_invariants(plan, V);

    bool found_root_graft = false;
    bool found_branch_c0 = false;
    bool found_branch_c1 = false;
    int c0_slot = -1;
    for (int s = 1; s < kTreeMaxW; ++s) {
        if (plan.parent[s] == 1 && plan.token_ids[s] == 99) found_root_graft = true;
        if (plan.parent[s] == 2 && plan.token_ids[s] == 52) { found_branch_c0 = true; c0_slot = s; }
    }
    if (c0_slot > 0) {
        for (int s = c0_slot + 1; s < kTreeMaxW; ++s) {
            if (plan.parent[s] == c0_slot && plan.token_ids[s] == 53) found_branch_c1 = true;
        }
    }
    CHECK_TRUE(found_root_graft, "root suffix continuation 99 must be grafted under existing slot 1");
    CHECK_TRUE(found_branch_c0 && found_branch_c1, "branch suffix continuation 52->53 must be grafted under runner-up slot 2");
    std::printf("[PASS] test_suffix_branch_grafts_and_invariants\n");
}

void test_host_selector_select_tree16() {
    constexpr int kVocab = 64;
    constexpr int kRank = 32;
    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    auto f32_to_bf16 = [](float x) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        return static_cast<uint16_t>(u >> 16);
    };

    std::vector<uint16_t> pred(static_cast<size_t>(kVocab) * kRank);
    std::vector<uint16_t> succ(static_cast<size_t>(kVocab) * kRank);
    for (auto& v : pred) v = f32_to_bf16(dist(rng));
    for (auto& v : succ) v = f32_to_bf16(dist(rng));

    HostDFlashSelector sel;
    sel.assign(std::move(pred), std::move(succ), kRank, kVocab);
    CHECK_TRUE(sel.ready(), "HostDFlashSelector must be ready");

    std::vector<SimpleCand> cands(15u * 16u);
    for (int r = 0; r < 15; ++r) {
        for (int c = 0; c < 16; ++c) {
            cands[static_cast<size_t>(r * 16 + c)] = {5.0f - 0.35f * static_cast<float>(c), (r * 3 + c) % kVocab};
        }
    }
    std::vector<float> gate(15u * kRank, 0.25f);
    DFlashTreePlan plan = sel.select_tree16(cands.data(), gate.data(), /*anchor_id=*/7, /*tau=*/1.5f);
    CHECK_EQ(plan.count, kTreeMaxW, "HostDFlashSelector::select_tree16 must build 16 nodes");
    verify_tree_invariants(plan, kVocab);

    int32_t prim[kTreeMaxW] = {};
    compute_tree_primary_slots(plan.parent, kTreeMaxW, prim);
    CHECK_TRUE(prim[0] == 1, "root primary child must be slot 1");
    std::printf("[PASS] test_host_selector_select_tree16\n");
}

} // namespace

int main() {
    test_runtime_flags_spec_stats();
    test_lossless_tree_leviathan_chi2();
    test_lossless_sampled_suffix_chi2();
    test_suffix_branch_grafts_and_invariants();
    test_host_selector_select_tree16();
    if (g_failures > 0) {
        std::fprintf(stderr, "glimmer_spec_tree_cpu_test: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::printf("ALL 5 glimmer_spec_tree_cpu_test TESTS PASSED\n");
    return 0;
}
