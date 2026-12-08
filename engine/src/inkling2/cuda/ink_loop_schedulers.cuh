// engine/src/inkling2/cuda/ink_loop_schedulers.cuh - Training-Free Loop Speculation Schedulers for Inkling-2-Mini
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Implements four training-free looped-LM speculative decoding schedulers over InkLoopSpecEngine:
//   - WaveFront (Alg. 1, W=3, T_d=1)
//   - LoopSpec  (Sec. 4 + App. H, d1=1, d2=2, gated residual fallback)
//   - LoopSkim  (Sec. 3 + App. A.2, Lambda={1,2,3}, host 2..4-gram chain)
//   - LoopFill  (Sec. 3, unified draft tree + local suffix matcher + path-score Top-N pruning)
#pragma once

#include "ink_loop_spec.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <unordered_map>
#include <vector>

namespace strata::ink {

struct LoopBenchResult {
    std::vector<int32_t> tokens;
    int steps = 0;          // total core sweeps (run_mixed_core_step calls)
    int readout_calls = 0;  // total batched readout calls
    int total_core_rows = 0;
    int accept_d1 = 0;      // accepted primary drafts (or admitted tokens)
    int accept_d2 = 0;      // LoopSpec fallback hits / LoopSkim pass-2 early replaces
    int suffix_hits = 0;    // LoopFill / LoopSkim context-copied tokens committed
    double wall_ms = 0.0;
};

static inline double loop_now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

// ============================================================================
// Helper: Host 2..4-gram last-occurrence lookup (LoopSkim Sec. 3.3)
// ============================================================================
static inline std::vector<int32_t> ngram_lookup_chain(const std::vector<int32_t>& seq, int max_G) {
    std::vector<int32_t> out;
    if (max_G <= 0 || seq.size() < 2) return out;
    const int L = (int)seq.size();
    for (int n = 4; n >= 2; --n) {
        if (L <= n) continue;
        for (int pos = L - n - 1; pos >= 0; --pos) {
            bool eq = true;
            for (int k = 0; k < n; ++k) {
                if (seq[pos + k] != seq[L - n + k]) { eq = false; break; }
            }
            if (eq) {
                int avail = std::min(max_G, L - (pos + n));
                for (int k = 0; k < avail; ++k) out.push_back(seq[pos + n + k]);
                return out;
            }
        }
    }
    return out;
}

// ============================================================================
// Helper: Local suffix matcher (LoopFill Sec. 3, checks suffixes up to 32 toks)
// Returns linear continuation chain + per-step frequency weights w(v) = min(1, q(v))
// ============================================================================
static inline void suffix_lookup_best(const std::vector<int32_t>& hist, const std::vector<int32_t>& query_suffix,
                                      int Q, std::vector<int32_t>& out_toks, std::vector<float>& out_w) {
    out_toks.clear();
    out_w.clear();
    if (Q <= 0 || hist.size() < 2 || query_suffix.empty()) return;
    const int H = (int)hist.size();
    const int max_p = std::min<int>({32, (int)query_suffix.size(), H - 1});

    float best_score = 0.0f;
    for (int p = max_p; p >= 1; --p) {
        // Find all occurrences of query_suffix[end-p .. end-1] in hist[0 .. H-2]
        const int q_off = (int)query_suffix.size() - p;
        std::vector<int> match_ends;
        for (int i = 0; i <= H - p - 1; ++i) {
            bool eq = true;
            for (int k = 0; k < p; ++k) {
                if (hist[i + k] != query_suffix[q_off + k]) { eq = false; break; }
            }
            if (eq) match_ends.push_back(i + p);
        }
        if (match_ends.empty()) continue;

        // Greedily build highest-frequency continuation chain up to min(Q, p) tokens
        const int max_len = std::min(Q, p);
        std::vector<int32_t> cand_t;
        std::vector<float> cand_w;
        std::vector<int> cur_pos = match_ends;
        float path_p = 1.0f;
        float sum_score = 0.0f;
        for (int step = 0; step < max_len && !cur_pos.empty(); ++step) {
            std::unordered_map<int32_t, int> cnt;
            int total = 0;
            for (int mp : cur_pos) {
                if (mp < H) { cnt[hist[mp]]++; total++; }
            }
            if (total == 0) break;
            int32_t best_tok = 0;
            int best_c = 0;
            for (auto& kv : cnt) {
                if (kv.second > best_c) { best_c = kv.second; best_tok = kv.first; }
            }
            float qv = (float)best_c / (float)total;
            path_p *= qv;
            sum_score += path_p;
            cand_t.push_back(best_tok);
            cand_w.push_back(qv);
            std::vector<int> next_pos;
            for (int mp : cur_pos) {
                if (mp < H && hist[mp] == best_tok) next_pos.push_back(mp + 1);
            }
            cur_pos.swap(next_pos);
        }
        if (sum_score > best_score) {
            best_score = sum_score;
            out_toks = std::move(cand_t);
            out_w = std::move(cand_w);
        }
    }
}

// ============================================================================
// 1. WaveFront Decoding (Algorithm 1, W=3, T_d=1)
// ============================================================================
static inline LoopBenchResult run_wavefront(InkLoopSpecEngine& E, int P, int32_t first_tok, int gen_n) {
    LoopBenchResult res;
    res.tokens.reserve(gen_n);
    res.tokens.push_back(first_tok);
    E.reset(P);

    std::vector<int32_t> wf; // active wavefront nids, oldest -> newest
    int32_t pending_tok = first_tok;
    int next_pos = P;

    double t0 = loop_now_ms();
    while ((int)res.tokens.size() < gen_n) {
        // Block P: admit awaiting token into wavefront
        if (pending_tok >= 0 && (int)wf.size() < 3) {
            int32_t parent = wf.empty() ? -1 : wf.back();
            int32_t nid = E.alloc_node(pending_tok, next_pos, parent);
            E.run_prelude_nodes(&nid, 1);
            wf.push_back(nid);
            next_pos++;
            pending_tok = -1;
        }

        // Block R: advance entire wavefront by 1 core pass in ONE batched call
        E.run_mixed_core_step(wf.data(), (int)wf.size());
        res.steps++;
        res.total_core_rows += (int)wf.size();

        // Collect A_C: nodes at draft point (pass_done == 1) and commit point (pass_done == 3)
        int32_t ac_nids[kMaxLoopNodes];
        bool ac_stage[kMaxLoopNodes];
        int n_ac = 0;
        for (int i = 0; i < (int)wf.size(); ++i) {
            int pd = E.nodes[wf[i]].pass_done;
            if (pd == 3 || pd == 1) {
                ac_nids[n_ac] = wf[i];
                ac_stage[n_ac] = (pd == 3);
                n_ac++;
            }
        }
        if (n_ac == 0) continue;

        // Block C: ONE batched coda + LM head readout for commit + draft!
        int32_t preds[kMaxLoopNodes];
        E.readout_nodes_mixed(ac_nids, n_ac, ac_stage, preds);
        res.readout_calls++;

        bool rejected = false;
        int32_t draft_tok = -1;
        for (int k = 0; k < n_ac; ++k) {
            int32_t nid = ac_nids[k];
            if (E.nodes[nid].pass_done == 3) {
                int32_t out_tok = preds[k];
                E.commit_node(nid);
                wf.erase(wf.begin()); // nid was wf[0]
                res.tokens.push_back(out_tok);
                if ((int)res.tokens.size() >= gen_n) break;

                if (!wf.empty() && E.nodes[wf[0]].tok == out_tok) {
                    res.accept_d1++;
                } else {
                    // Reject: flush every in-flight node behind it
                    for (int32_t fn : wf) E.free_node(fn);
                    wf.clear();
                    pending_tok = out_tok;
                    next_pos = E.committed_pos;
                    rejected = true;
                    break;
                }
            } else if (!rejected && E.nodes[nid].pass_done == 1) {
                draft_tok = preds[k];
            }
        }
        if (!rejected && draft_tok >= 0 && (int)wf.size() < 3) {
            pending_tok = draft_tok;
        }
    }
    INK_CK(cudaStreamSynchronize(E.R->st));
    res.wall_ms = loop_now_ms() - t0;
    for (int32_t fn : wf) E.free_node(fn);
    return res;
}

// ============================================================================
// 2. LoopSpec (Section 4 + Appendix H, d1=1, d2=2, gated fallback branch)
// ============================================================================
static inline LoopBenchResult run_loopspec(InkLoopSpecEngine& E, int P, int32_t first_tok, int gen_n) {
    LoopBenchResult res;
    res.tokens.reserve(gen_n);
    res.tokens.push_back(first_tok);
    E.reset(P);

    struct BranchMeta {
        int32_t d1_tok = -1;
        int32_t c1_nid = -1;
        int32_t d2_tok = -1;
        int32_t c2_nid = -1;
    };
    BranchMeta meta[kMaxLoopNodes];
    std::vector<int32_t> active;  // topological order (parents before children)
    std::vector<int32_t> to_pre;  // newly spawned nids awaiting prelude

    auto spawn = [&](int32_t tok, int32_t pos, int32_t parent) -> int32_t {
        int32_t nid = E.alloc_node(tok, pos, parent);
        if (nid < 0) return -1;
        meta[nid] = BranchMeta{};
        to_pre.push_back(nid);
        return nid;
    };

    auto is_descendant_of = [&](int32_t nid, int32_t anc) -> bool {
        int cur = nid, guard = 0;
        while (cur >= 0 && guard++ < kMaxLoopNodes) {
            if (cur == anc) return true;
            cur = E.nodes[cur].parent;
        }
        return false;
    };

    spawn(first_tok, P, -1);

    double t0 = loop_now_ms();
    while ((int)res.tokens.size() < gen_n) {
        if (!to_pre.empty()) {
            E.run_prelude_nodes(to_pre.data(), (int)to_pre.size());
            for (int32_t nid : to_pre) active.push_back(nid);
            to_pre.clear();
        }

        // Advance all active branches by 1 core pass
        E.run_mixed_core_step(active.data(), (int)active.size());
        res.steps++;
        res.total_core_rows += (int)active.size();

        // Collect all branches at pass_done in {1, 2, 3} for ONE batched readout
        int32_t ac_nids[kMaxLoopNodes];
        bool ac_stage[kMaxLoopNodes];
        int n_ac = 0;
        for (int32_t nid : active) {
            int pd = E.nodes[nid].pass_done;
            if (pd == 1 || pd == 2 || pd == 3) {
                ac_nids[n_ac] = nid;
                ac_stage[n_ac] = (pd == 3);
                n_ac++;
            }
        }
        int32_t preds[kMaxLoopNodes];
        E.readout_nodes_mixed(ac_nids, n_ac, ac_stage, preds);
        res.readout_calls++;

        // Map nid -> pred
        int32_t pred_of[kMaxLoopNodes];
        for (int i = 0; i < kMaxLoopNodes; ++i) pred_of[i] = -1;
        for (int k = 0; k < n_ac; ++k) pred_of[ac_nids[k]] = preds[k];

        // First handle root verification if active[0] reached pass_done == 3
        if (!active.empty() && E.nodes[active[0]].pass_done == 3) {
            int32_t root = active[0];
            int32_t out_tok = pred_of[root];
            BranchMeta rm = meta[root];
            E.commit_node(root);
            res.tokens.push_back(out_tok);
            if ((int)res.tokens.size() >= gen_n) break;

            int32_t keep_root = -1;
            if (rm.c1_nid >= 0 && E.nodes[rm.c1_nid].active && out_tok == rm.d1_tok) {
                keep_root = rm.c1_nid;
                res.accept_d1++;
            } else if (rm.c2_nid >= 0 && E.nodes[rm.c2_nid].active && out_tok == rm.d2_tok) {
                keep_root = rm.c2_nid;
                res.accept_d2++;
            }

            std::vector<int32_t> next_active;
            for (int i = 1; i < (int)active.size(); ++i) {
                int32_t nid = active[i];
                if (keep_root >= 0 && is_descendant_of(nid, keep_root)) {
                    next_active.push_back(nid);
                } else {
                    E.free_node(nid);
                }
            }
            active.swap(next_active);
            if (keep_root < 0) {
                spawn(out_tok, E.committed_pos, -1);
                continue;
            }
        }

        // Now handle pass_done == 1 (first proposal) and pass_done == 2 (gated second proposal)
        // on surviving active branches (respecting kMaxLoopNodes budget)
        int cur_total = (int)active.size() + (int)to_pre.size();
        for (int32_t nid : active) {
            int pd = E.nodes[nid].pass_done;
            int32_t pred = pred_of[nid];
            if (pred < 0) continue;
            if (pd == 1 && meta[nid].c1_nid < 0 && cur_total < kMaxLoopNodes) {
                meta[nid].d1_tok = pred;
                meta[nid].c1_nid = spawn(pred, E.nodes[nid].pos + 1, nid);
                if (meta[nid].c1_nid >= 0) cur_total++;
            } else if (pd == 2 && meta[nid].c2_nid < 0 && pred != meta[nid].d1_tok && cur_total < kMaxLoopNodes) {
                // Gating mechanism (Eq. 6, greedy): open only when pass-2 disagrees with pass-1!
                meta[nid].d2_tok = pred;
                meta[nid].c2_nid = spawn(pred, E.nodes[nid].pos + 1, nid);
                if (meta[nid].c2_nid >= 0) cur_total++;
            }
        }
    }
    INK_CK(cudaStreamSynchronize(E.R->st));
    res.wall_ms = loop_now_ms() - t0;
    for (int32_t nid : active) E.free_node(nid);
    for (int32_t nid : to_pre) E.free_node(nid);
    return res;
}

// ============================================================================
// 3. LoopSkim (Section 3 + Appendix A.2, Lambda={1,2,3}, host 2..4-gram G=3)
// ============================================================================
static inline LoopBenchResult run_loopskim(InkLoopSpecEngine& E, const std::vector<int32_t>& prompt,
                                           int32_t first_tok, int gen_n, int G = 3) {
    LoopBenchResult res;
    res.tokens.reserve(gen_n);
    res.tokens.push_back(first_tok);
    const int P0 = (int)prompt.size();
    E.reset(P0);

    // Active groups B: each group is a contiguous run of node IDs at the same pass_done (oldest group first)
    std::vector<std::vector<int32_t>> groups;
    int32_t x_P = first_tok;
    int pos_P = P0;

    auto build_prefix_seq = [&]() -> std::vector<int32_t> {
        std::vector<int32_t> seq = prompt;
        for (int32_t t : res.tokens) seq.push_back(t);
        // Active groups contain tokens starting from E.committed_pos; res.tokens already has up to E.committed_pos!
        // Specifically res.tokens[k] is the token AT position P0 + k.
        // Wait: committed_pos starts at P0, and res.tokens[0] = first_tok is at position P0 (not yet committed!).
        // Keep seq exact: prompt[0..P0-1] + committed[P0..committed_pos-1] + active_groups + x_P.
        seq.resize(P0);
        for (int i = 0; i < E.committed_pos - P0; ++i) seq.push_back(res.tokens[i]);
        for (const auto& g : groups) {
            for (int32_t nid : g) seq.push_back(E.nodes[nid].tok);
        }
        seq.push_back(x_P);
        return seq;
    };

    double t0 = loop_now_ms();
    while ((int)res.tokens.size() < gen_n) {
        int active_cnt = 0;
        for (const auto& g : groups) active_cnt += (int)g.size();
        int max_g = std::min(G, std::max(0, kMaxLoopNodes - active_cnt - 1));

        // 1. Host 2..4-gram lookup for draft chain u_{1:g}
        std::vector<int32_t> seq = build_prefix_seq();
        std::vector<int32_t> u = ngram_lookup_chain(seq, max_g);

        // 2. Allocate & run Prelude on (x_P, u_1, ..., u_g)
        std::vector<int32_t> g_new;
        int32_t prev_nid = groups.empty() ? -1 : groups.back().back();
        int32_t n_xp = E.alloc_node(x_P, pos_P, prev_nid);
        g_new.push_back(n_xp);
        prev_nid = n_xp;
        for (int i = 0; i < (int)u.size(); ++i) {
            int32_t nu = E.alloc_node(u[i], pos_P + 1 + i, prev_nid);
            g_new.push_back(nu);
            prev_nid = nu;
        }
        E.run_prelude_nodes(g_new.data(), (int)g_new.size());

        // 3. ONE batched mixed-depth core step across all active groups + g_new
        std::vector<int32_t> all_nids;
        for (const auto& g : groups) for (int32_t nid : g) all_nids.push_back(nid);
        for (int32_t nid : g_new) all_nids.push_back(nid);
        E.run_mixed_core_step(all_nids.data(), (int)all_nids.size());
        res.steps++;
        res.total_core_rows += (int)all_nids.size();

        // 4. ONE batched readout across all groups at Lambda = {1, 2, 3}
        bool stage_coda[kMaxLoopNodes];
        for (int i = 0; i < (int)all_nids.size(); ++i) {
            stage_coda[i] = (E.nodes[all_nids[i]].pass_done == 3);
        }
        int32_t preds[kMaxLoopNodes];
        E.readout_nodes_mixed(all_nids.data(), (int)all_nids.size(), stage_coda, preds);
        res.readout_calls++;

        int32_t pred_of[kMaxLoopNodes];
        for (int i = 0; i < (int)all_nids.size(); ++i) pred_of[all_nids[i]] = preds[i];

        // Helper: find the token currently sitting at position `target_pos` in (groups + g_new)
        auto tok_at_pos = [&](int target_pos) -> int32_t {
            for (const auto& g : groups)
                for (int32_t nid : g)
                    if (E.nodes[nid].pos == target_pos) return E.nodes[nid].tok;
            for (int32_t nid : g_new)
                if (E.nodes[nid].pos == target_pos) return E.nodes[nid].tok;
            return -1;
        };

        // 5. Deepest-first Check & Replace (Alg. 1 lines 7..17): ell = 3, then ell = 2
        bool replaced = false;
        // 5a. Commit depth ell = 3 (groups[0] if pass_done == 3)
        if (!groups.empty() && E.nodes[groups[0][0]].pass_done == 3) {
            auto g3 = groups[0];
            groups.erase(groups.begin());
            bool mismatch = false;
            for (int j = 0; j < (int)g3.size(); ++j) {
                int32_t nid = g3[j];
                int32_t ptok = pred_of[nid];
                int next_p = E.nodes[nid].pos + 1;
                E.commit_node(nid);
                res.tokens.push_back(ptok);
                if ((int)res.tokens.size() >= gen_n) { mismatch = true; break; }

                int32_t expected_next = (j + 1 < (int)g3.size()) ? E.nodes[g3[j + 1]].tok : tok_at_pos(next_p);
                if (expected_next == ptok) {
                    res.accept_d1++;
                } else {
                    // Free remaining nodes in g3, all later groups, and g_new
                    for (int r = j + 1; r < (int)g3.size(); ++r) E.free_node(g3[r]);
                    for (const auto& gg : groups) for (int32_t fn : gg) E.free_node(fn);
                    groups.clear();
                    for (int32_t fn : g_new) E.free_node(fn);
                    g_new.clear();
                    x_P = ptok;
                    pos_P = E.committed_pos;
                    mismatch = true;
                    break;
                }
            }
            if ((int)res.tokens.size() >= gen_n) break;
            if (mismatch) { replaced = true; continue; }
        }

        // 5b. Intermediate check depth ell = 2 (earliest remaining group if pass_done == 2)
        if (!replaced && !groups.empty() && E.nodes[groups[0][0]].pass_done == 2) {
            auto& g2 = groups[0];
            int mismatch_j = -1;
            int32_t corr_tok = -1;
            int corr_pos = -1;
            for (int j = 0; j < (int)g2.size(); ++j) {
                int32_t nid = g2[j];
                int32_t ptok = pred_of[nid];
                int next_p = E.nodes[nid].pos + 1;
                int32_t expected_next = tok_at_pos(next_p);
                if (expected_next != ptok) {
                    mismatch_j = j;
                    corr_tok = ptok;
                    corr_pos = next_p;
                    break;
                }
            }
            if (mismatch_j >= 0) {
                res.accept_d2++;
                // Drop all positions >= corr_pos from g2, later groups, and g_new
                while ((int)g2.size() > mismatch_j + 1) {
                    E.free_node(g2.back());
                    g2.pop_back();
                }
                for (int gi = 1; gi < (int)groups.size(); ++gi) {
                    for (int32_t fn : groups[gi]) E.free_node(fn);
                }
                groups.resize(1);
                for (int32_t fn : g_new) E.free_node(fn);
                g_new.clear();
                x_P = corr_tok;
                pos_P = corr_pos;
                continue;
            }
        }

        // 6. Admit at ell = 1 (Alg. 1 lines 19..22)
        int a = 0;
        for (int j = 0; j < (int)u.size(); ++j) {
            if (u[j] == pred_of[g_new[j]]) a++;
            else break;
        }
        res.suffix_hits += a;
        // Keep g_new[0..a] as new group; discard g_new[a+1..end]
        for (int j = a + 1; j < (int)g_new.size(); ++j) E.free_node(g_new[j]);
        g_new.resize(a + 1);
        int32_t next_xP = pred_of[g_new[a]];
        int next_posP = E.nodes[g_new[a]].pos + 1;
        groups.push_back(std::move(g_new));
        x_P = next_xP;
        pos_P = next_posP;
    }
    INK_CK(cudaStreamSynchronize(E.R->st));
    res.wall_ms = loop_now_ms() - t0;
    for (const auto& g : groups) for (int32_t fn : g) E.free_node(fn);
    return res;
}

// ============================================================================
// 4. LoopFill (Section 3: Unified Draft Tree + Path-Score Pruning, N=6, Q=4)
// ============================================================================
static inline LoopBenchResult run_loopfill(InkLoopSpecEngine& E, const std::vector<int32_t>& prompt,
                                           int32_t first_tok, int gen_n, int N_budget = 6, int Q = 4) {
    LoopBenchResult res;
    res.tokens.reserve(gen_n);
    res.tokens.push_back(first_tok);
    const int P0 = (int)prompt.size();
    E.reset(P0);

    struct TreeNodeMeta {
        float edge_w = 1.0f;
        float path_score = 1.0f;
        bool shallow_done = false;
        bool pre_done = false;
        bool from_suffix = false;
    };
    TreeNodeMeta tmeta[kMaxLoopNodes];
    std::vector<int32_t> tree; // topological order, tree[0] is always root!
    std::vector<int32_t> local_hist = prompt;

    auto find_child = [&](int32_t parent_nid, int32_t tok) -> int32_t {
        for (int32_t nid : tree) {
            if (E.nodes[nid].parent == parent_nid && E.nodes[nid].tok == tok) return nid;
        }
        return -1;
    };

    auto add_child = [&](int32_t parent_nid, int32_t tok, float w, bool from_suf) -> int32_t {
        int32_t ex = find_child(parent_nid, tok);
        if (ex >= 0) {
            if (!from_suf) tmeta[ex].edge_w = w; // shallow overrides weight; suffix leaves existing
            return ex;
        }
        if ((int)tree.size() >= kMaxLoopNodes) return -1;
        int32_t nid = E.alloc_node(tok, E.nodes[parent_nid].pos + 1, parent_nid);
        if (nid < 0) return -1;
        tmeta[nid] = TreeNodeMeta{w, 0.0f, false, false, from_suf};
        tree.push_back(nid);
        return nid;
    };

    // Build suffix query ending at node `nid`
    auto get_node_suffix_query = [&](int32_t nid) -> std::vector<int32_t> {
        std::vector<int32_t> path;
        int cur = nid, guard = 0;
        while (cur >= 0 && guard++ < kMaxLoopNodes) { path.push_back(E.nodes[cur].tok); cur = E.nodes[cur].parent; }
        std::reverse(path.begin(), path.end());
        std::vector<int32_t> q;
        int keep_h = std::min<int>((int)local_hist.size(), 32);
        for (int i = (int)local_hist.size() - keep_h; i < (int)local_hist.size(); ++i) q.push_back(local_hist[i]);
        for (int32_t t : path) q.push_back(t);
        return q;
    };

    auto attach_suffix_below = [&](int32_t base_nid) {
        std::vector<int32_t> q = get_node_suffix_query(base_nid);
        std::vector<int32_t> stoks;
        std::vector<float> sw;
        suffix_lookup_best(local_hist, q, Q, stoks, sw);
        int32_t cur = base_nid;
        for (int i = 0; i < (int)stoks.size(); ++i) {
            cur = add_child(cur, stoks[i], sw[i], true);
            if (cur < 0) break;
        }
    };

    auto recompute_and_prune = [&]() {
        if (tree.empty()) return;
        // Recompute path_score top-down (tree is in topological order)
        tmeta[tree[0]].path_score = 1.0f;
        for (int i = 1; i < (int)tree.size(); ++i) {
            int32_t nid = tree[i];
            int32_t par = E.nodes[nid].parent;
            tmeta[nid].path_score = (par >= 0 ? tmeta[par].path_score : 1.0f) * tmeta[nid].edge_w;
        }
        if ((int)tree.size() <= N_budget + 1) return;
        // Keep root + Top N_budget non-root nodes by path_score (parent always >= child)
        std::vector<int32_t> non_root(tree.begin() + 1, tree.end());
        std::stable_sort(non_root.begin(), non_root.end(), [&](int32_t a, int32_t b) {
            return tmeta[a].path_score > tmeta[b].path_score;
        });
        bool keep[kMaxLoopNodes] = {};
        keep[tree[0]] = true;
        for (int i = 0; i < std::min(N_budget, (int)non_root.size()); ++i) keep[non_root[i]] = true;
        // Preserve topological order and free pruned nodes
        std::vector<int32_t> next_tree;
        for (int32_t nid : tree) {
            if (keep[nid]) next_tree.push_back(nid);
            else E.free_node(nid);
        }
        tree.swap(next_tree);
    };

    auto is_descendant_of = [&](int32_t nid, int32_t anc) -> bool {
        int cur = nid, guard = 0;
        while (cur >= 0 && guard++ < kMaxLoopNodes) {
            if (cur == anc) return true;
            cur = E.nodes[cur].parent;
        }
        return false;
    };

    // Initialize root
    int32_t r0 = E.alloc_node(first_tok, P0, -1);
    tmeta[r0] = TreeNodeMeta{1.0f, 1.0f, false, false, false};
    tree.push_back(r0);
    attach_suffix_below(r0);
    recompute_and_prune();

    double t0 = loop_now_ms();
    while ((int)res.tokens.size() < gen_n) {
        // 1. Run Prelude on all newly added nodes (topological order)
        std::vector<int32_t> need_pre;
        for (int32_t nid : tree) if (!tmeta[nid].pre_done) need_pre.push_back(nid);
        if (!need_pre.empty()) {
            E.run_prelude_nodes(need_pre.data(), (int)need_pre.size());
            for (int32_t nid : need_pre) tmeta[nid].pre_done = true;
        }

        // 2. ONE batched mixed-depth core step on all active tree nodes
        E.run_mixed_core_step(tree.data(), (int)tree.size());
        res.steps++;
        res.total_core_rows += (int)tree.size();

        // 3. Collect A_C: nodes at pass_done == 3 (commit) OR pass_done == 1 (shallow top-2 draft)
        int32_t ac_nids[kMaxLoopNodes];
        bool ac_stage[kMaxLoopNodes];
        int n_ac = 0;
        for (int32_t nid : tree) {
            int pd = E.nodes[nid].pass_done;
            if (pd == 3 || (pd == 1 && !tmeta[nid].shallow_done)) {
                ac_nids[n_ac] = nid;
                ac_stage[n_ac] = (pd == 3);
                n_ac++;
            }
        }
        if (n_ac == 0) continue;

        int32_t top1[kMaxLoopNodes];
        int32_t top2_ids[kMaxLoopNodes * 2];
        float   top2_probs[kMaxLoopNodes * 2];
        E.readout_nodes_mixed(ac_nids, n_ac, ac_stage, top1, top2_ids, top2_probs);
        res.readout_calls++;

        int32_t pred_top1[kMaxLoopNodes];
        int32_t pred_t2[kMaxLoopNodes][2];
        float   pred_p2[kMaxLoopNodes][2];
        for (int i = 0; i < kMaxLoopNodes; ++i) pred_top1[i] = -1;
        for (int k = 0; k < n_ac; ++k) {
            int32_t nid = ac_nids[k];
            pred_top1[nid] = top1[k];
            pred_t2[nid][0] = top2_ids[k * 2 + 0];
            pred_t2[nid][1] = top2_ids[k * 2 + 1];
            pred_p2[nid][0] = top2_probs[k * 2 + 0];
            pred_p2[nid][1] = top2_probs[k * 2 + 1];
        }

        // 4. Process shallow top-2 updates + immediate suffix requery
        std::vector<int32_t> shallow_nodes;
        for (int k = 0; k < n_ac; ++k) {
            int32_t nid = ac_nids[k];
            if (E.nodes[nid].pass_done == 1 && !tmeta[nid].shallow_done) {
                tmeta[nid].shallow_done = true;
                shallow_nodes.push_back(nid);
            }
        }
        for (int32_t u : shallow_nodes) {
            int32_t t0_id = pred_t2[u][0], t1_id = pred_t2[u][1];
            float   p0_pr = pred_p2[u][0], p1_pr = pred_p2[u][1];
            // Zero out non-top-2 existing children
            for (int32_t c : tree) {
                if (E.nodes[c].parent == u) {
                    if (E.nodes[c].tok == t0_id)      tmeta[c].edge_w = p0_pr;
                    else if (E.nodes[c].tok == t1_id) tmeta[c].edge_w = p1_pr;
                    else                              tmeta[c].edge_w = 0.0f;
                }
            }
            int32_t c0 = add_child(u, t0_id, p0_pr, false);
            int32_t c1 = add_child(u, t1_id, p1_pr, false);
            recompute_and_prune();
            // Requery suffix tree below kept shallow draft c0!
            if (c0 >= 0 && E.nodes[c0].active) attach_suffix_below(c0);
            if (c1 >= 0 && E.nodes[c1].active && p1_pr > 0.15f) attach_suffix_below(c1);
            recompute_and_prune();
        }

        // 5. Commit root if pass_done == 3 (loop for multi-token commit if promoted child already at pass_done == 3!)
        bool root_changed = false;
        while (!tree.empty() && E.nodes[tree[0]].pass_done == 3 && (int)res.tokens.size() < gen_n) {
            int32_t root = tree[0];
            int32_t out_tok = pred_top1[root];
            if (out_tok < 0) {
                // Promoted child was already at pass_done==3 from earlier, read it out now
                bool stg = true;
                E.readout_nodes_mixed(&root, 1, &stg, &out_tok);
                res.readout_calls++;
            }
            local_hist.push_back(E.nodes[root].tok);
            E.commit_node(root);
            res.tokens.push_back(out_tok);
            root_changed = true;
            if ((int)res.tokens.size() >= gen_n) break;

            int32_t match_child = -1;
            for (int i = 1; i < (int)tree.size(); ++i) {
                int32_t c = tree[i];
                if (E.nodes[c].parent == -1 && E.nodes[c].tok == out_tok) {
                    match_child = c;
                    break;
                }
            }
            if (match_child >= 0) {
                res.accept_d1++;
                if (tmeta[match_child].from_suffix) res.suffix_hits++;
                std::vector<int32_t> next_tree;
                for (int i = 1; i < (int)tree.size(); ++i) {
                    int32_t nid = tree[i];
                    if (is_descendant_of(nid, match_child)) next_tree.push_back(nid);
                    else E.free_node(nid);
                }
                tree.swap(next_tree);
            } else {
                for (int i = 1; i < (int)tree.size(); ++i) E.free_node(tree[i]);
                tree.clear();
                int32_t nr = E.alloc_node(out_tok, E.committed_pos, -1);
                tmeta[nr] = TreeNodeMeta{1.0f, 1.0f, false, false, false};
                tree.push_back(nr);
            }
        }
        if (root_changed && !tree.empty() && (int)res.tokens.size() < gen_n) {
            attach_suffix_below(tree[0]);
            recompute_and_prune();
        }
    }
    INK_CK(cudaStreamSynchronize(E.R->st));
    res.wall_ms = loop_now_ms() - t0;
    for (int32_t nid : tree) E.free_node(nid);
    return res;
}

} // namespace strata::ink
