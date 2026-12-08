// engine/src/inkling2/cuda/ink_loop_spec_bench.cu - Opt-in Benchmark & Parity Harness for Training-Free Loop Speculation
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Compares stock 3-pass AR against WaveFront, LoopSpec, LoopSkim, LoopFill, and Strata's built-in drafters
// (DFlash 2 / DSpark) on Inkling-2-Mini, plus canonical-KV early-exit readout probes.
//
// Usage:
//   strata-inkling-loop-spec-bench --model Inkling-2-Mini-SQ-10.strata --tokens prompt.ids
//                                  [--gen 128] [--ctx 4096]
//                                  [--method all|wavefront|loopspec|loopskim|loopfill|probe|native-draft]
//                                  [--no-screen] [--no-graph] [--reserve-mb 0]
#include "ink_cuda.cuh"
#include "ink_dspark.cuh"
#include "ink_loop_schedulers.cuh"
#include "ink_loop_spec.cuh"
#include "ink_runner.cuh"
#include "ink_spec.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace strata::ink;

static std::vector<int32_t> load_ids(const std::string& arg) {
    std::string s = arg;
    if (!s.empty() && s[0] != '@' && std::fopen(s.c_str(), "rb") != nullptr) {
        FILE* f = std::fopen(s.c_str(), "rb");
        s.clear();
        char buf[65536];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, n);
        std::fclose(f);
    } else if (!s.empty() && s[0] == '@') {
        FILE* f = std::fopen(s.c_str() + 1, "rb");
        if (!f) { std::fprintf(stderr, "Cannot open %s\n", s.c_str() + 1); std::exit(1); }
        s.clear();
        char buf[65536];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, n);
        std::fclose(f);
    }
    std::vector<int32_t> ids;
    const char* p = s.c_str();
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\n' || *p == '\r') ++p;
        if (!*p) break;
        char* e = nullptr;
        long v = std::strtol(p, &e, 10);
        if (e == p) break;
        ids.push_back((int32_t)v);
        p = e;
    }
    return ids;
}

static int count_prefix_match(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const int n = std::min((int)a.size(), (int)b.size());
    int m = 0;
    for (int i = 0; i < n; ++i) {
        if (a[i] == b[i]) ++m;
    }
    return m;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    std::string model_path;
    std::string tokens_arg;
    std::string method = "all";
    int gen_n = 128;
    int max_ctx = 4096;
    int reserve_mb = 0;
    bool want_screen = true;
    bool use_graph = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_s = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : ""; };
        if (a == "--model") model_path = next_s();
        else if (a == "--tokens") tokens_arg = next_s();
        else if (a == "--method") method = next_s();
        else if (a == "--gen") gen_n = std::atoi(next_s().c_str());
        else if (a == "--ctx") max_ctx = std::atoi(next_s().c_str());
        else if (a == "--reserve-mb") reserve_mb = std::atoi(next_s().c_str());
        else if (a == "--no-screen") want_screen = false;
        else if (a == "--no-graph") use_graph = false;
    }
    if (model_path.empty() || tokens_arg.empty()) {
        std::fprintf(stderr,
                     "Usage: %s --model FILE.strata --tokens FILE.ids [--gen 128] [--ctx 4096]\n"
                     "          [--method all|wavefront|loopspec|loopskim|loopfill|probe|native-draft]\n"
                     "          [--no-screen] [--no-graph] [--reserve-mb 0]\n",
                     argv[0]);
        return 1;
    }

    auto prompt = load_ids(tokens_arg);
    const int P = (int)prompt.size();
    if (P <= 0) {
        std::fprintf(stderr, "No prompt tokens parsed from %s\n", tokens_arg.c_str());
        return 1;
    }

    InkCudaModel model;
    std::string err;
    if (!model.load(model_path, 0, want_screen, err, (size_t)reserve_mb << 20)) {
        std::fprintf(stderr, "Load failed: %s\n", err.c_str());
        return 1;
    }
    if (want_screen) ensure_unembed_screen(model);

    InkCudaRunner runner(model);
    runner.use_cuda_graph = use_graph;
    runner.init(1, max_ctx, 512, InkKvDtype::FP16);

    InkLoopSpecEngine engine;
    engine.init(runner);
    engine.use_graphs = use_graph;

    auto prefill_prompt = [&]() -> int32_t {
        runner.reset_slot(0);
        for (int off = 0; off < P; off += 512) {
            int n = std::min(512, P - off);
            runner.forward_seq(prompt.data() + off, off, n, 0, false);
        }
        int32_t first_tok = 0;
        runner.head_argmax_exact(1, &first_tok);
        INK_CK(cudaStreamSynchronize(runner.st));
        return first_tok;
    };

    // Baseline: warmed-up stock 3-pass AR
    {
        int32_t ft_w = prefill_prompt();
        int32_t cur = ft_w;
        for (int k = 1; k < std::min(16, gen_n); ++k) {
            runner.forward_seq(&cur, P + k - 1, 1, 0, false);
            runner.head_argmax_exact(1, &cur);
        }
        INK_CK(cudaStreamSynchronize(runner.st));
    }
    int32_t ft0 = prefill_prompt();
    std::vector<int32_t> ref(gen_n);
    ref[0] = ft0;
    double t0 = loop_now_ms();
    for (int k = 1; k < gen_n; ++k) {
        int32_t cur = ref[k - 1];
        runner.forward_seq(&cur, P + k - 1, 1, 0, false);
        runner.head_argmax_exact(1, &ref[k]);
    }
    INK_CK(cudaStreamSynchronize(runner.st));
    const double ar_ms = loop_now_ms() - t0;
    const double ar_tps = (gen_n - 1) * 1000.0 / ar_ms;
    std::printf("%-10s | match=%3d/%3d | steps=%3d | tau=%4.2f | avgW=%4.2f | %6.2f ms/tok | %5.1f tok/s | 1.00x\n",
                "AR(ref)", gen_n, gen_n, (gen_n - 1) * 3, 1.0 / 3.0, 1.0, ar_ms / (gen_n - 1), ar_tps);

    if (method == "probe") {
        // Canonical-KV early-exit agreement probe: direct norm+unembed vs scratch coda at Pass 1 and Pass 2
        int32_t cur_tok = prefill_prompt();
        engine.reset(P);
        int match_serial = (cur_tok == ref[0]) ? 1 : 0;
        int p1_dir = 0, p1_coda = 0, p2_dir = 0, p2_coda = 0;
        for (int k = 1; k < gen_n; ++k) {
            int32_t nid = engine.alloc_node(cur_tok, P + k - 1, -1);
            engine.run_prelude_nodes(&nid, 1);
            engine.run_mixed_core_step(&nid, 1);
            int32_t pred = 0;
            engine.readout_nodes(&nid, 1, false, false, &pred);
            if (pred == ref[k]) ++p1_dir;
            engine.readout_nodes(&nid, 1, true, false, &pred);
            if (pred == ref[k]) ++p1_coda;

            engine.run_mixed_core_step(&nid, 1);
            engine.readout_nodes(&nid, 1, false, false, &pred);
            if (pred == ref[k]) ++p2_dir;
            engine.readout_nodes(&nid, 1, true, false, &pred);
            if (pred == ref[k]) ++p2_coda;

            engine.run_mixed_core_step(&nid, 1);
            int32_t out_tok = 0;
            engine.readout_nodes(&nid, 1, true, true, &out_tok);
            engine.commit_node(nid);
            if (out_tok == ref[k]) ++match_serial;
            cur_tok = out_tok;
        }
        const int n_eval = gen_n - 1;
        std::printf("[PROBE] serial_parity=%d/%d | p1_direct=%.1f%% p1_coda=%.1f%% | p2_direct=%.1f%% p2_coda=%.1f%%\n",
                    match_serial, gen_n,
                    100.0 * p1_dir / n_eval, 100.0 * p1_coda / n_eval,
                    100.0 * p2_dir / n_eval, 100.0 * p2_coda / n_eval);
        return (match_serial == gen_n) ? 0 : 1;
    }

    if (method == "native-draft") {
        if (!model.man.has_dspark) {
            std::fprintf(stderr, "Model has no native drafter metadata\n");
            return 1;
        }
        InkDSpark dspark(runner);
        dspark.init(runner.max_ctx, 512);
        if (!dspark.ready) return 0;
        const char* dname = dspark.df2 ? "DFlash2" : "DSpark";
        auto run_df = [&](int n_draft, int target_n, InkSpecStats& st, std::vector<int32_t>& out_toks) -> double {
            runner.reset_slot(0);
            for (int off = 0; off < P; off += 512) {
                int n = std::min(512, P - off);
                runner.forward_seq(prompt.data() + off, off, n, 0, true);
                dspark.ingest_taps(off, n);
            }
            int32_t ft = 0;
            runner.head_argmax_exact(1, &ft);
            INK_CK(cudaStreamSynchronize(runner.st));
            out_toks.clear();
            out_toks.push_back(ft);
            int32_t cur = ft;
            int pos = P;
            int32_t emit[16];
            double ts = loop_now_ms();
            while ((int)out_toks.size() < target_n) {
                int ne = ink_spec_step_block8(runner, dspark, cur, pos, n_draft, emit, st);
                for (int i = 0; i < ne && (int)out_toks.size() < target_n; ++i) out_toks.push_back(emit[i]);
            }
            INK_CK(cudaStreamSynchronize(runner.st));
            return loop_now_ms() - ts;
        };
        { InkSpecStats wst{}; std::vector<int32_t> wt; (void)run_df(7, std::min(24, gen_n), wst, wt); }
        InkSpecStats st{};
        std::vector<int32_t> dt;
        double ms = run_df(7, gen_n, st, dt);
        int n_dec = (int)dt.size() - 1;
        int m = count_prefix_match(ref, dt);
        double tps = n_dec * 1000.0 / ms;
        double tau = (double)n_dec / std::max(1L, st.iters);
        std::printf("%-10s | match=%3d/%3d | iters=%3ld | tau=%4.2f | avgW=8.00 | %6.2f ms/tok | %5.1f tok/s | %.2fx | draft=%.2fms ver=%.2fms\n",
                    dname, m, gen_n, st.iters, tau, ms / std::max(1, n_dec), tps, tps / ar_tps,
                    st.t_draft_ms / std::max(1L, st.iters), st.t_verify_ms / std::max(1L, st.iters));
        return 0;
    }

    auto report = [&](const char* name, const LoopBenchResult& r) {
        int n_dec = (int)r.tokens.size() - 1;
        int m = count_prefix_match(ref, r.tokens);
        double tps = n_dec * 1000.0 / r.wall_ms;
        double tau = (double)n_dec / std::max(1, r.steps);
        double avgW = (double)r.total_core_rows / std::max(1, r.steps);
        std::printf("%-10s | match=%3d/%3d | steps=%3d | tau=%4.2f | avgW=%4.2f | %6.2f ms/tok | %5.1f tok/s | %.2fx | d1=%d d2=%d suf=%d (graphs=%zu)\n",
                    name, m, gen_n, r.steps, tau, avgW, r.wall_ms / std::max(1, n_dec), tps, tps / ar_tps,
                    r.accept_d1, r.accept_d2, r.suffix_hits, engine.graph_cache.size());
    };

    const int warm_n = std::min(24, gen_n);
    if (method == "all" || method == "wavefront") {
        (void)run_wavefront(engine, P, prefill_prompt(), warm_n);
        report("WaveFront", run_wavefront(engine, P, prefill_prompt(), gen_n));
    }
    if (method == "all" || method == "loopspec") {
        (void)run_loopspec(engine, P, prefill_prompt(), warm_n);
        report("LoopSpec", run_loopspec(engine, P, prefill_prompt(), gen_n));
    }
    if (method == "all" || method == "loopskim") {
        (void)run_loopskim(engine, prompt, prefill_prompt(), warm_n, 3);
        report("LoopSkim", run_loopskim(engine, prompt, prefill_prompt(), gen_n, 3));
    }
    if (method == "all" || method == "loopfill") {
        (void)run_loopfill(engine, prompt, prefill_prompt(), warm_n, 6, 4);
        report("LoopFill", run_loopfill(engine, prompt, prefill_prompt(), gen_n, 6, 4));
    }
    return 0;
}
