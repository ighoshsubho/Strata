// engine/src/inkling2/cuda/ink_loop_spec.cuh - Opt-in Mixed-Depth Loop Speculation Engine for Inkling-2-Mini (CUDA)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Shared pause/resume + mixed-depth core execution primitive for Inkling-2-Mini (6 prelude + 12x3 core + 6 coda).
// Powers training-free loop speculation schedulers (WaveFront, LoopSpec, LoopSkim, LoopFill) without modifying
// the default InkCudaRunner decode path.
#pragma once

#include "ink_runner.cuh"
#include "ink_spec.cuh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::ink {

static constexpr int kMaxLoopNodes = 16;

// Build Q8 unembed screen on 12 GB cards (COMPACT trunk leaves ~1.74 GiB free; screen only needs ~440 MiB).
// Must be called AFTER model.load(...) and BEFORE runner.init(...) so runner allocates screen scratch!
static inline bool ensure_unembed_screen(InkCudaModel& model) {
    if (model.unembed_screen.ready) return true;
    const auto& ui = model.man.get("model.llm.unembed.weight");
    if (ui.fmt != FMT_BF16 && ui.fmt != FMT_S6_K) return false;
    size_t vfree = 0, vtot = 0;
    INK_CK(ink_cuda_mem_info(&vfree, &vtot));
    const size_t need = (size_t)model.man.c.vocab_unpadded * (kInkHidden + 8) + (256ull << 20);
    if (vfree < need) return false;
    model.unembed_screen.V   = model.man.c.vocab_unpadded;
    model.unembed_screen.q8  = dalloc<int8_t>((size_t)model.unembed_screen.V * kInkHidden);
    model.unembed_screen.sc  = dalloc<float>(model.unembed_screen.V);
    model.unembed_screen.eps = dalloc<float>(model.unembed_screen.V);
    if (ui.fmt == FMT_BF16) {
        k_ink_build_unembed_screen_bf16<<<(model.unembed_screen.V + 7) / 8, 256>>>(
            reinterpret_cast<const uint16_t*>(model.d_trunk + ui.off),
            model.unembed_screen.q8, model.unembed_screen.sc, model.unembed_screen.eps, model.unembed_screen.V);
    } else {
        k_ink_build_unembed_screen_s6k<<<(model.unembed_screen.V + 7) / 8, 256>>>(
            model.d_trunk + ui.off,
            model.unembed_screen.q8, model.unembed_screen.sc, model.unembed_screen.eps, model.unembed_screen.V);
    }
    INK_CK(cudaDeviceSynchronize());
    model.unembed_screen.ready = true;
    std::fprintf(stderr, "[LoopSpec] Built Q8 unembed screen (V=%d, ~%.0f MiB, %.0f MiB free left)\n",
                 model.unembed_screen.V, (double)model.unembed_screen.V * (kInkHidden + 8) / (1024.0 * 1024.0),
                 (double)(vfree - (size_t)model.unembed_screen.V * (kInkHidden + 8)) / (1024.0 * 1024.0));
    return true;
}

// Per-row descriptor uploaded in ONE small H2D per layer
struct LoopRowDesc {
    int32_t nid;
    int32_t visit;
    int32_t pos;
    int32_t lag_id[3];      // >=0: batch row index (if lag_in_batch[k]) or staged nid; <0: canonical hist[3+lag]
    uint8_t lag_in_batch[3];
    uint8_t stage_coda;     // 1 if this coda row should also mirror into canonical d_node_k/v/sconv
    uint8_t anc[16];        // anc[kp - committed_pos] = staged node id
};

// ============================================================================
// 1. Batched Staged ShortConv4 (ONE launch for all M rows!)
// ============================================================================
__global__ void __launch_bounds__(256) k_loop_sconv4_staged_batch(
    const float* __restrict__ x,               // [M, C]
    const float* __restrict__ static_w,        // [C, 4]
    float* const* __restrict__ sconv_pools,    // [48] canonical d_sconv_pool[v]
    float* __restrict__ stage_sconv_all,       // [48 or 6, kMaxLoopNodes, kInkSconvCh]
    int scratch_coda_layer,                    // >=0: index into 6-layer scratch; <0: use desc.visit
    const LoopRowDesc* __restrict__ descs,     // [M]
    float* __restrict__ out,                   // [M, C]
    int ch_off,
    int max_slots,
    int M,
    int C,
    bool add_to_out) {
    const int m = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (m >= M || c >= C) return;
    const LoopRowDesc d = descs[m];
    const int sv_idx = (scratch_coda_layer >= 0) ? scratch_coda_layer : d.visit;
    float* stage_v = stage_sconv_all + (size_t)sv_idx * kMaxLoopNodes * kInkSconvCh;
    const float* hist = sconv_pools[d.visit] + (size_t)ch_off * 3 * max_slots;

    auto fetch = [&](int k) -> float {
        int id = d.lag_id[k];
        if (d.lag_in_batch[k]) return x[(size_t)id * C + c];
        if (id >= 0) return stage_v[(size_t)id * kInkSconvCh + ch_off + c];
        return hist[(size_t)(3 + id) * C + c];
    };
    const float h2 = fetch(0);
    const float h1 = fetch(1);
    const float h0 = fetch(2);
    const float cur = x[(size_t)m * C + c];
    stage_v[(size_t)d.nid * kInkSconvCh + ch_off + c] = cur;

    const float4 sw = reinterpret_cast<const float4*>(static_w)[c];
    constexpr float scale = 0.44721359549995793f;
    const size_t oi = (size_t)m * C + c;
    out[oi] = ink_sconv_step(h0, h1, h2, cur, sw, false, make_float4(0, 0, 0, 0), scale, add_to_out ? out[oi] : 0.0f, add_to_out);
}

// ============================================================================
// 2. Batched Staged Post-QKV (ONE launch for all M mixed-depth rows!)
// ============================================================================
__global__ void __launch_bounds__(128) k_loop_post_qkv_staged_batch(
    float* __restrict__ q,                     // [M, 24, 128]
    const float* __restrict__ q_scale, int q_scale_elems,
    const float* __restrict__ k_raw,           // [M, 8, 128]
    const float* __restrict__ v_raw,           // [M, 8, 128]
    const float* __restrict__ sw_k,            // [1024, 4]
    const float* __restrict__ sw_v,            // [1024, 4]
    const float* __restrict__ k_dyn,           // [M, 8, 4] or nullptr
    const float* __restrict__ v_dyn,           // [M, 8, 4] or nullptr
    float* const* __restrict__ sconv_pools,    // [48]
    const InkKvVisitDesc* __restrict__ kv_descs, // [48]
    float* __restrict__ r,                     // [M, 24, 16]
    const float* __restrict__ r_scale, int r_scale_elems,
    float* __restrict__ stage_k_all,           // [48 or 6, kMaxLoopNodes, 1024]
    float* __restrict__ stage_v_all,           // [48 or 6, kMaxLoopNodes, 1024]
    float* __restrict__ stage_sconv_all,       // [48 or 6, kMaxLoopNodes, kInkSconvCh]
    int scratch_coda_layer,
    const LoopRowDesc* __restrict__ descs,     // [M]
    int max_slots,
    bool is_global,
    int M) {
    const int m = blockIdx.y;
    const int blk = blockIdx.x;  // 0..63
    const int tid = threadIdx.x; // 0..127
    if (m >= M) return;

    const LoopRowDesc d = descs[m];
    float tau = 1.0f;
    if (is_global) {
        const float ratio = (float)(d.pos + 1) * (1.0f / (float)kInkLogFloor);
        tau = 1.0f + kInkLogAlpha * logf(fmaxf(1.0f, ratio));
    }

    __shared__ float sh[8];
    if (blk < 24) {
        const int h = blk;
        float* qp = q + ((size_t)m * kInkHeads + h) * kInkHeadDim;
        float val = qp[tid];
        if (q_scale) {
            const int si = (q_scale_elems == kInkHeadDim) ? tid : (h * kInkHeadDim + tid);
            val *= q_scale[si];
        }
        float ss = block_sum(val * val, sh);
        const float factor = fminf(1.0f, kInkQkClip / (sqrtf(ss) + 1e-6f)) * tau;
        qp[tid] = val * factor;
    } else if (blk < 40) {
        const bool is_k = (blk < 32);
        const int kh = is_k ? (blk - 24) : (blk - 32);
        const int c  = kh * kInkHeadDim + tid;
        const float* raw = is_k ? k_raw : v_raw;
        const float* swp = is_k ? sw_k : sw_v;
        const float* dyn = is_k ? k_dyn : v_dyn;
        const int ch_off = is_k ? 0 : kInkKVDim;
        const int sv_idx = (scratch_coda_layer >= 0) ? scratch_coda_layer : d.visit;
        float* stage_sc = stage_sconv_all + (size_t)sv_idx * kMaxLoopNodes * kInkSconvCh;
        const float* hist = sconv_pools[d.visit] + (size_t)(is_k ? 0 : kInkKVDim) * 3 * max_slots;

        const float cur = raw[(size_t)m * kInkKVDim + c];
        auto fetch = [&](int k) -> float {
            int id = d.lag_id[k];
            if (d.lag_in_batch[k]) return raw[(size_t)id * kInkKVDim + c];
            if (id >= 0) return stage_sc[(size_t)id * kInkSconvCh + ch_off + c];
            return hist[(size_t)(3 + id) * kInkKVDim + c];
        };
        const float h2 = fetch(0);
        const float h1 = fetch(1);
        const float h0 = fetch(2);
        stage_sc[(size_t)d.nid * kInkSconvCh + ch_off + c] = cur;

        const float4 sw = reinterpret_cast<const float4*>(swp)[c];
        float acc = h0 * sw.x + h1 * sw.y + h2 * sw.z + cur * sw.w;
        const float sc_conv = dyn ? (1.0f / 3.0f) : 0.44721359549995793f;
        if (dyn) {
            const float4 dt = reinterpret_cast<const float4*>(dyn + ((size_t)m * kInkKVHeads + kh) * 4)[0];
            acc += cur * dt.x + h2 * dt.y + h1 * dt.z + h0 * dt.w;
        }
        float val = (cur + acc) * sc_conv;

        float ss = block_sum(val * val, sh);
        if (is_k) val *= fminf(1.0f, kInkQkClip / (sqrtf(ss) + 1e-6f));
        else      val *= rsqrtf(ss * (1.0f / (float)kInkHeadDim) + kInkRmsEps);

        const int kv_fmt = kv_descs[d.visit].kv_fmt;
        const float kv_val = (kv_fmt != 0) ? val : __half2float(__float2half_rn(fminf(fmaxf(val, -65504.0f), 65504.0f)));
        float* skv = (is_k ? stage_k_all : stage_v_all) + (size_t)sv_idx * kMaxLoopNodes * kInkKVDim;
        skv[(size_t)d.nid * kInkKVDim + c] = kv_val;
    } else if (blk < 64) {
        if (tid < kInkDRel) {
            const int h = blk - 40;
            float* rp = r + ((size_t)m * kInkHeads + h) * kInkDRel;
            float val = rp[tid];
            if (r_scale) {
                const int si = (r_scale_elems == kInkDRel) ? tid : (h * kInkDRel + tid);
                val *= r_scale[si];
            }
            float ss = val * val;
#pragma unroll
            for (int o = 8; o >= 1; o >>= 1) ss += __shfl_xor_sync(0x0000FFFFu, ss, o);
            const float factor = fminf(1.0f, kInkRelClip / (sqrtf(ss) + 1e-6f)) * tau;
            rp[tid] = val * factor;
        }
    }
}

// ============================================================================
// 3. Batched Mixed-Depth Flash-GQA Split-K (ONE launch for all M rows!)
// ============================================================================
__global__ void __launch_bounds__(128) k_loop_flash_gqa_splitk_batch(
    const float* __restrict__ q,                 // [M, 24, 128]
    const float* __restrict__ rel_table,         // [M, 24, 1025]
    const float* __restrict__ sinks,             // [M, 24]
    const InkKvVisitDesc* __restrict__ kv_descs, // [48]
    const float* __restrict__ stage_k_all,       // [48 or 6, kMaxLoopNodes, 1024]
    const float* __restrict__ stage_v_all,       // [48 or 6, kMaxLoopNodes, 1024]
    int scratch_coda_layer,
    const LoopRowDesc* __restrict__ descs,       // [M]
    const int32_t* __restrict__ d_tp0,           // [1] canonical committed_pos
    float* __restrict__ part_m,                  // [M, 24, n_splits]
    float* __restrict__ part_l,                  // [M, 24, n_splits]
    float* __restrict__ part_o,                  // [M, 24, n_splits, 128]
    int M,
    int n_splits) {
    const int kh = blockIdx.x;
    const int sp = blockIdx.y;
    const int m  = blockIdx.z;
    if (kh >= kInkKVHeads || sp >= n_splits || m >= M) return;

    const int tp0 = *d_tp0;

    const LoopRowDesc d = descs[m];
    const InkKvVisitDesc kv = kv_descs[d.visit];
    const int sv_idx = (scratch_coda_layer >= 0) ? scratch_coda_layer : d.visit;
    const float* stage_k = stage_k_all + (size_t)sv_idx * kMaxLoopNodes * kInkKVDim;
    const float* stage_v = stage_v_all + (size_t)sv_idx * kMaxLoopNodes * kInkKVDim;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp   = d.pos;
    const float scale = 0.08838834764831845f;

    const int h0 = 3 * kh;
    const float4 qv0 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 0) * kInkHeadDim + lane * 4);
    const float4 qv1 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 1) * kInkHeadDim + lane * 4);
    const float4 qv2 = *(const float4*)(q + ((size_t)m * kInkHeads + h0 + 2) * kInkHeadDim + lane * 4);
    const float* rt0 = rel_table + ((size_t)m * kInkHeads + h0 + 0) * (kInkRelExtent + 1);
    const float* rt1 = rel_table + ((size_t)m * kInkHeads + h0 + 1) * (kInkRelExtent + 1);
    const float* rt2 = rel_table + ((size_t)m * kInkHeads + h0 + 2) * (kInkRelExtent + 1);

    const int k_start = kv.is_swa ? max(0, qp - kInkSwaWin + 1) : 0;
    const int k_end   = qp + 1;
    const int k_len   = max(0, k_end - k_start);
    const int per_sp  = (k_len + n_splits - 1) / n_splits;
    const int s_beg   = k_start + sp * per_sp;
    const int s_end   = min(k_end, s_beg + per_sp);

    float mw[3] = {
        (sp == 0 && warp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 0] : -1e30f,
        (sp == 0 && warp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 1] : -1e30f,
        (sp == 0 && warp == 0) ? sinks[(size_t)m * kInkHeads + h0 + 2] : -1e30f
    };
    float lw[3] = {
        (sp == 0 && warp == 0) ? 1.0f : 0.0f,
        (sp == 0 && warp == 0) ? 1.0f : 0.0f,
        (sp == 0 && warp == 0) ? 1.0f : 0.0f
    };
    float a[3][4] = {};

    auto attend3 = [&](float4 kv4, float4 vv4, int k_pos) {
        const int dist = min(max(qp - k_pos, 0), kInkRelExtent);
        float d0 = warp_sum(qv0.x * kv4.x + qv0.y * kv4.y + qv0.z * kv4.z + qv0.w * kv4.w) * scale + rt0[dist];
        float d1 = warp_sum(qv1.x * kv4.x + qv1.y * kv4.y + qv1.z * kv4.z + qv1.w * kv4.w) * scale + rt1[dist];
        float d2 = warp_sum(qv2.x * kv4.x + qv2.y * kv4.y + qv2.z * kv4.z + qv2.w * kv4.w) * scale + rt2[dist];
        const float sc[3] = {d0, d1, d2};
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float mn = fmaxf(mw[r], sc[r]);
            const float al = __expf(mw[r] - mn);
            const float p  = __expf(sc[r] - mn);
            lw[r] = lw[r] * al + p;
            a[r][0] = a[r][0] * al + p * vv4.x;
            a[r][1] = a[r][1] * al + p * vv4.y;
            a[r][2] = a[r][2] * al + p * vv4.z;
            a[r][3] = a[r][3] * al + p * vv4.w;
            mw[r] = mn;
        }
    };

    for (int kp = s_beg + warp; kp < s_end; kp += 4) {
        float4 kv4, vv4;
        if (kp >= tp0) {
            const int anc_node = (int)d.anc[kp - tp0];
            const size_t tbase = ((size_t)anc_node * kInkKVHeads + kh) * kInkHeadDim + lane * 4;
            kv4 = *(const float4*)(stage_k + tbase);
            vv4 = *(const float4*)(stage_v + tbase);
        } else {
            if (!kv.is_swa && (kp < 0 || kp >= kv.cap_pos)) continue;
            const int p_idx = kv.is_swa ? (kp % kv.cap_pos) : kp;
            ink_kv_load4(kv, 0, p_idx, kh, lane, kv4, vv4);
        }
        attend3(kv4, vv4, kp);
    }

    __shared__ float sm_m[4], sm_l[4], sm_a[4][kInkHeadDim];
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (lane == 0) { sm_m[warp] = mw[r]; sm_l[warp] = lw[r]; }
        sm_a[warp][lane * 4 + 0] = a[r][0];
        sm_a[warp][lane * 4 + 1] = a[r][1];
        sm_a[warp][lane * 4 + 2] = a[r][2];
        sm_a[warp][lane * 4 + 3] = a[r][3];
        __syncthreads();
        if (warp == 0) {
            float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
            float w0 = sm_l[0] > 0.0f ? __expf(sm_m[0] - mg) : 0.0f;
            float w1 = sm_l[1] > 0.0f ? __expf(sm_m[1] - mg) : 0.0f;
            float w2 = sm_l[2] > 0.0f ? __expf(sm_m[2] - mg) : 0.0f;
            float w3 = sm_l[3] > 0.0f ? __expf(sm_m[3] - mg) : 0.0f;
            const float lt = sm_l[0] * w0 + sm_l[1] * w1 + sm_l[2] * w2 + sm_l[3] * w3;
            const size_t idx_sp = ((size_t)m * kInkHeads + h0 + r) * n_splits + sp;
            if (lane == 0) { part_m[idx_sp] = mg; part_l[idx_sp] = lt; }
            *(float4*)(part_o + idx_sp * kInkHeadDim + lane * 4) = make_float4(
                sm_a[0][lane * 4 + 0] * w0 + sm_a[1][lane * 4 + 0] * w1 + sm_a[2][lane * 4 + 0] * w2 + sm_a[3][lane * 4 + 0] * w3,
                sm_a[0][lane * 4 + 1] * w0 + sm_a[1][lane * 4 + 1] * w1 + sm_a[2][lane * 4 + 1] * w2 + sm_a[3][lane * 4 + 1] * w3,
                sm_a[0][lane * 4 + 2] * w0 + sm_a[1][lane * 4 + 2] * w1 + sm_a[2][lane * 4 + 2] * w2 + sm_a[3][lane * 4 + 2] * w3,
                sm_a[0][lane * 4 + 3] * w0 + sm_a[1][lane * 4 + 3] * w1 + sm_a[2][lane * 4 + 3] * w2 + sm_a[3][lane * 4 + 3] * w3);
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. Batched State Gather/Scatter & Mirror Kernels (eliminates per-row memcpys)
// ============================================================================
__global__ void __launch_bounds__(256) k_loop_mirror_coda_stage(
    const float* __restrict__ sc_k,
    const float* __restrict__ sc_v,
    const float* __restrict__ sc_sconv,
    float* __restrict__ dst_k,
    float* __restrict__ dst_v,
    float* __restrict__ dst_sconv,
    const LoopRowDesc* __restrict__ descs,
    int M) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (m >= M || !descs[m].stage_coda) return;
    const int nid = descs[m].nid;
    if (i < kInkKVDim) {
        dst_k[(size_t)nid * kInkKVDim + i] = sc_k[(size_t)nid * kInkKVDim + i];
        dst_v[(size_t)nid * kInkKVDim + i] = sc_v[(size_t)nid * kInkKVDim + i];
    }
    if (i < kInkSconvCh) {
        dst_sconv[(size_t)nid * kInkSconvCh + i] = sc_sconv[(size_t)nid * kInkSconvCh + i];
    }
}

__global__ void __launch_bounds__(256) k_loop_gather_state(
    const float* __restrict__ node_cur,
    const float* __restrict__ node_blks,
    float* __restrict__ row_cur,
    float* __restrict__ row_blks,
    const int32_t* __restrict__ nids,
    int M, int n_blks) {
    const int m = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (m >= M || c >= kInkHidden) return;
    const int nid = nids[m];
    row_cur[(size_t)m * kInkHidden + c] = node_cur[(size_t)nid * kInkHidden + c];
    for (int b = 0; b < n_blks; ++b) {
        row_blks[((size_t)b * M + m) * kInkHidden + c] = node_blks[((size_t)nid * 8 + b) * kInkHidden + c];
    }
}

__global__ void __launch_bounds__(256) k_loop_scatter_state(
    const float* __restrict__ row_cur,
    const float* __restrict__ row_blks,
    float* __restrict__ node_cur,
    float* __restrict__ node_blks,
    float* __restrict__ node_cur2,
    float* __restrict__ node_blks2,
    const int32_t* __restrict__ nids,
    int M, int n_blks) {
    const int m = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (m >= M || c >= kInkHidden) return;
    const int nid = nids[m];
    const float v = row_cur[(size_t)m * kInkHidden + c];
    node_cur[(size_t)nid * kInkHidden + c] = v;
    if (node_cur2) node_cur2[(size_t)nid * kInkHidden + c] = v;
    for (int b = 0; b < n_blks; ++b) {
        const float bv = row_blks[((size_t)b * M + m) * kInkHidden + c];
        node_blks[((size_t)nid * 8 + b) * kInkHidden + c] = bv;
        if (node_blks2) node_blks2[((size_t)nid * 8 + b) * kInkHidden + c] = bv;
    }
}

__global__ void __launch_bounds__(256) k_loop_prep_core(
    const float* __restrict__ pre_cur,
    const float* __restrict__ pre_blks,
    const float* __restrict__ cur_state,
    const float* __restrict__ cur_blks,
    float* __restrict__ row_bank_blks,  // [8, M, D] (row-indexed for CUDA Graph!)
    float* __restrict__ row_bank_out,   // [M, D]
    float* __restrict__ row_cur,
    float* __restrict__ row_blks,
    const int32_t* __restrict__ nids,
    const int32_t* __restrict__ pass_arr,
    int M, int n_pre, int n_bank) {
    const int m = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (m >= M || c >= kInkHidden) return;
    const int nid = nids[m];
    if (pass_arr[m] > 0) {
        for (int b = 0; b < n_bank; ++b) {
            row_bank_blks[((size_t)b * M + m) * kInkHidden + c] =
                cur_blks[((size_t)nid * 8 + (n_pre + 1 + b)) * kInkHidden + c];
        }
        row_bank_out[(size_t)m * kInkHidden + c] = cur_state[(size_t)nid * kInkHidden + c];
    }
    row_cur[(size_t)m * kInkHidden + c] = pre_cur[(size_t)nid * kInkHidden + c];
    for (int b = 0; b < n_pre; ++b) {
        row_blks[((size_t)b * M + m) * kInkHidden + c] = pre_blks[((size_t)nid * 8 + b) * kInkHidden + c];
    }
}

__global__ void __launch_bounds__(256) k_loop_top2_softmax(
    const float* __restrict__ logits,
    int V,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)m * V;

    float v1 = -1e30f, v2 = -1e30f;
    int32_t i1 = 0, i2 = 1;
    for (int j = tid; j < V; j += 256) {
        float v = row[j];
        if (v > v1) { v2 = v1; i2 = i1; v1 = v; i1 = j; }
        else if (v > v2) { v2 = v; i2 = j; }
    }
    __shared__ float sv1[256], sv2[256];
    __shared__ int32_t si1[256], si2[256];
    sv1[tid] = v1; sv2[tid] = v2; si1[tid] = i1; si2[tid] = i2;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            float a1 = sv1[tid], a2 = sv2[tid], b1 = sv1[tid + s], b2 = sv2[tid + s];
            int32_t ai1 = si1[tid], ai2 = si2[tid], bi1 = si1[tid + s], bi2 = si2[tid + s];
            float c1, c2; int32_t ci1, ci2;
            if (a1 >= b1) {
                c1 = a1; ci1 = ai1;
                if (a2 >= b1) { c2 = a2; ci2 = ai2; } else { c2 = b1; ci2 = bi1; }
            } else {
                c1 = b1; ci1 = bi1;
                if (b2 >= a1) { c2 = b2; ci2 = bi2; } else { c2 = a1; ci2 = ai1; }
            }
            sv1[tid] = c1; sv2[tid] = c2; si1[tid] = ci1; si2[tid] = ci2;
        }
        __syncthreads();
    }
    const float maxv = sv1[0];
    float sum = 0.0f;
    for (int j = tid; j < V; j += 256) sum += __expf(row[j] - maxv);
    sv1[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sv1[tid] += sv1[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        const float inv = 1.0f / fmaxf(sv1[0], 1e-20f);
        out_ids[m * 2 + 0] = si1[0];
        out_ids[m * 2 + 1] = si2[0];
        out_probs[m * 2 + 0] = inv;
        out_probs[m * 2 + 1] = __expf(sv2[0] - maxv) * inv;
    }
}

struct LoopNode {
    bool active = false;
    int32_t tok = 0;
    int32_t pos = 0;
    int32_t parent = -1;
    int32_t pass_done = 0;
    int32_t n_pre_blk = 0;
    int32_t n_cur_blk = 0;
    int32_t n_bank = 0;
};

struct InkLoopSpecEngine {
    InkCudaRunner* R = nullptr;
    int committed_pos = 0;
    LoopNode nodes[kMaxLoopNodes]{};

    float* d_pre_cur    = nullptr;
    float* d_pre_blks   = nullptr;
    float* d_cur_state  = nullptr;
    float* d_cur_blks   = nullptr;
    float* d_bank_blks  = nullptr;
    float* d_bank_out   = nullptr;

    float* d_node_k     = nullptr;
    float* d_node_v     = nullptr;
    float* d_node_sconv = nullptr;

    float* d_sc_k       = nullptr;
    float* d_sc_v       = nullptr;
    float* d_sc_sconv   = nullptr;

    float* d_row_msgs   = nullptr;
    float* d_row_cur    = nullptr;
    float* d_row_blks   = nullptr; // [8, kMaxLoopNodes, D]

    LoopRowDesc* d_descs = nullptr;     // [12 * kMaxLoopNodes] (per-layer descs uploaded before graph launch)
    int32_t*     d_nids  = nullptr;
    int32_t*     d_pass  = nullptr;
    int32_t*     d_tp0   = nullptr;     // [1] canonical committed_pos on device
    int32_t*     d_commit_id = nullptr;
    bool         use_graphs = true;
    std::unordered_map<uint64_t, cudaGraphExec_t> graph_cache;

    void init(InkCudaRunner& runner) {
        R = &runner;
        auto alloc_f = [&](float*& p, size_t n) { INK_CK(cudaMalloc(&p, n * sizeof(float))); };
        alloc_f(d_pre_cur,    (size_t)kMaxLoopNodes * kInkHidden);
        alloc_f(d_pre_blks,   (size_t)kMaxLoopNodes * 8 * kInkHidden);
        alloc_f(d_cur_state,  (size_t)kMaxLoopNodes * kInkHidden);
        alloc_f(d_cur_blks,   (size_t)kMaxLoopNodes * 8 * kInkHidden);
        alloc_f(d_bank_blks,  (size_t)8 * kMaxLoopNodes * kInkHidden);
        alloc_f(d_bank_out,   (size_t)kMaxLoopNodes * kInkHidden);
        alloc_f(d_node_k,     (size_t)kInkVisits * kMaxLoopNodes * kInkKVDim);
        alloc_f(d_node_v,     (size_t)kInkVisits * kMaxLoopNodes * kInkKVDim);
        alloc_f(d_node_sconv, (size_t)kInkVisits * kMaxLoopNodes * kInkSconvCh);
        alloc_f(d_sc_k,       (size_t)6 * kMaxLoopNodes * kInkKVDim);
        alloc_f(d_sc_v,       (size_t)6 * kMaxLoopNodes * kInkKVDim);
        alloc_f(d_sc_sconv,   (size_t)6 * kMaxLoopNodes * kInkSconvCh);
        alloc_f(d_row_msgs,   (size_t)kMaxLoopNodes * 4 * kInkHidden);
        alloc_f(d_row_cur,    (size_t)kMaxLoopNodes * kInkHidden);
        alloc_f(d_row_blks,   (size_t)8 * kMaxLoopNodes * kInkHidden);
        INK_CK(cudaMalloc(&d_descs, 12 * kMaxLoopNodes * sizeof(LoopRowDesc)));
        INK_CK(cudaMalloc(&d_nids, kMaxLoopNodes * sizeof(int32_t)));
        INK_CK(cudaMalloc(&d_pass, kMaxLoopNodes * sizeof(int32_t)));
        INK_CK(cudaMalloc(&d_tp0, sizeof(int32_t)));
        INK_CK(cudaMalloc(&d_commit_id, sizeof(int32_t)));
    }

    void free_all() {
        for (auto& kv : graph_cache) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        graph_cache.clear();
        auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fr(d_pre_cur); fr(d_pre_blks); fr(d_cur_state); fr(d_cur_blks);
        fr(d_bank_blks); fr(d_bank_out);
        fr(d_node_k); fr(d_node_v); fr(d_node_sconv);
        fr(d_sc_k); fr(d_sc_v); fr(d_sc_sconv);
        fr(d_row_msgs); fr(d_row_cur); fr(d_row_blks);
        fr(d_descs); fr(d_nids); fr(d_pass); fr(d_tp0); fr(d_commit_id);
    }
    ~InkLoopSpecEngine() { free_all(); }

    void reset(int start_committed_pos) {
        committed_pos = start_committed_pos;
        for (int i = 0; i < kMaxLoopNodes; ++i) nodes[i] = LoopNode{};
    }

    int32_t alloc_node(int32_t tok, int32_t pos, int32_t parent) {
        for (int i = 0; i < kMaxLoopNodes; ++i) {
            if (!nodes[i].active) {
                nodes[i] = LoopNode{};
                nodes[i].active = true;
                nodes[i].tok = tok;
                nodes[i].pos = pos;
                nodes[i].parent = parent;
                return i;
            }
        }
        return -1;
    }

    void free_node(int32_t nid) {
        if (nid >= 0 && nid < kMaxLoopNodes) nodes[nid].active = false;
    }

    static float* blk_ptr_node(float* base, int nid, int b) {
        return base + ((size_t)nid * 8 + b) * kInkHidden;
    }
    static float* hid_ptr(float* base, int nid) {
        return base + (size_t)nid * kInkHidden;
    }

    void build_batch_descs(const int32_t* nids, const int* visits, const bool* row_stage_coda, int M, LoopRowDesc* h_descs) const {
        for (int r = 0; r < M; ++r) {
            LoopRowDesc& d = h_descs[r];
            std::memset(&d, 0, sizeof(d));
            const int32_t nid = nids[r];
            d.nid = nid;
            d.visit = visits[r];
            d.pos = nodes[nid].pos;
            d.stage_coda = (row_stage_coda && row_stage_coda[r]) ? 1 : 0;

            int32_t chain[16];
            int len = 0;
            int cur = nid;
            while (cur >= 0 && len < 16) {
                chain[len++] = cur;
                cur = nodes[cur].parent;
            }
            for (int i = 0; i < len; ++i) {
                int off = nodes[chain[i]].pos - committed_pos;
                if (off >= 0 && off < 16) d.anc[off] = (uint8_t)chain[i];
            }
            int raw_lags[3] = {
                (len > 1) ? chain[1] : -1,
                (len > 2) ? chain[2] : (len == 2 ? -1 : -2),
                (len > 3) ? chain[3] : (len == 3 ? -1 : (len == 2 ? -2 : -3))
            };
            for (int k = 0; k < 3; ++k) {
                int lid = raw_lags[k];
                d.lag_id[k] = lid;
                d.lag_in_batch[k] = 0;
                if (lid >= 0) {
                    for (int j = 0; j < M; ++j) {
                        if (nids[j] == lid && visits[j] == visits[r]) {
                            d.lag_id[k] = j;
                            d.lag_in_batch[k] = 1;
                            break;
                        }
                    }
                }
            }
        }
    }

    void run_batched_qkv_gemms(int ip, const float* in_q, const float* in_k, const float* in_v, int M,
                               float*& k_dyn_ptr, float*& v_dyn_ptr) {
        const std::string p = "model.llm.layers." + std::to_string(ip);
        const bool is_swa = R->m.man.c.is_swa[ip] != 0;
        k_dyn_ptr = is_swa ? nullptr : R->d_k_dyn;
        v_dyn_ptr = is_swa ? nullptr : R->d_v_dyn;
        const bool share_qkv = (in_q == in_k && in_q == in_v);
        const bool q8f_dense = (R->m.tinfo(p + ".attn.wq_du.weight").fmt == FMT_Q8_0F);

        if (R->fp8_sm.ready && M <= 16) {
            constexpr int D = kInkHidden;
            const auto* tr = R->fp8_sm.tr;
            const float* w_sink = (const float*)R->m.trunk_ptr(p + ".attn.attn_sink_proj.weight");
            const float* w_kd   = is_swa ? nullptr : (const float*)R->m.trunk_ptr(p + ".attn.k_sconv.weight_proj");
            const float* w_vd   = is_swa ? nullptr : (const float*)R->m.trunk_ptr(p + ".attn.v_sconv.weight_proj");
            const int sink_rows = is_swa ? kInkHeads : (kInkHeads + 2 * kInkKVHeads * 4);
            const size_t n_pairs = (size_t)M * (D / 2);
            opt5060::k_f32_to_h2<<<(n_pairs + 255) / 256, 256, 0, R->st>>>(in_q, R->fp8_sm.d_x_h2, n_pairs);
            if (!share_qkv) {
                opt5060::k_f32_to_h2<<<(n_pairs + 255) / 256, 256, 0, R->st>>>(in_k, R->fp8_sm.d_x_h2 + n_pairs, n_pairs);
                opt5060::k_f32_to_h2<<<(n_pairs + 255) / 256, 256, 0, R->st>>>(in_v, R->fp8_sm.d_x_h2 + 2 * n_pairs, n_pairs);
            }
            opt5060::InkMultiProjFp8 mp{};
            mp.count = 5; mp.cumN[0] = 0;
            static constexpr int kNs[5] = { kInkQDim, kInkHeads * kInkDRel, kInkQDim, kInkKVDim, kInkKVDim };
            float* ys[5] = { R->d_q, R->d_r, R->d_gate_attn, R->d_k_raw, R->d_v_raw };
            for (int i = 0; i < 5; ++i) {
                mp.W[i] = tr->w_attn[ip][i]; mp.sc[i] = tr->sc_attn[ip][i]; mp.Y[i] = ys[i];
                mp.N[i] = kNs[i]; mp.cumN[i + 1] = mp.cumN[i] + kNs[i];
            }
            const __half2* xh_k = share_qkv ? nullptr : (R->fp8_sm.d_x_h2 + n_pairs);
            const __half2* xh_v = share_qkv ? nullptr : (R->fp8_sm.d_x_h2 + 2 * n_pairs);
            const int g8 = (mp.cumN[5] + 7) / 8;
            if (M == 1) {
                opt5060::k_gemv_multi_fp8_m1_l1<<<g8, 256, 0, R->st>>>(mp, R->fp8_sm.d_x_h2, xh_k, xh_v, D);
                opt5060::k_f32_sink_sconv_fused<1><<<dim3(sink_rows, 1), 256, 0, R->st>>>(w_sink, w_kd, w_vd, in_q, in_k, in_v, R->d_sinks, k_dyn_ptr, v_dyn_ptr, 1);
            } else {
                if (M <= 4)      opt5060::k_gemv_multi_fp8_smallM_l1<4><<<g8, 256, 0, R->st>>>(mp, R->fp8_sm.d_x_h2, xh_k, xh_v, M, D);
                else if (M <= 8) opt5060::k_gemv_multi_fp8_smallM_l1<8><<<g8, 256, 0, R->st>>>(mp, R->fp8_sm.d_x_h2, xh_k, xh_v, M, D);
                else             opt5060::k_gemv_multi_fp8_smallM_l1<16><<<g8, 256, 0, R->st>>>(mp, R->fp8_sm.d_x_h2, xh_k, xh_v, M, D);
                opt5060::k_f32_sink_sconv_fused<4><<<dim3(sink_rows, (M + 3) / 4), 256, 0, R->st>>>(w_sink, w_kd, w_vd, in_q, in_k, in_v, R->d_sinks, k_dyn_ptr, v_dyn_ptr, M);
            }
            return;
        }
        if (R->fp8_eng.cache_ready && !q8f_dense && R->fp8_eng.w_attn[ip][0] != nullptr && M <= 16) {
            constexpr int kRDim = kInkHeads * kInkDRel;
            rtx5090::InkMultiProjFp8 mp{};
            const int ns[5] = {kInkQDim, kRDim, kInkQDim, kInkKVDim, kInkKVDim};
            const float* xs[5] = {in_q, in_q, in_q, in_k, in_v};
            float* ys[5] = {R->d_q, R->d_r, R->d_gate_attn, R->d_k_raw, R->d_v_raw};
            mp.count = 5; mp.cumN[0] = 0;
            for (int i = 0; i < 5; ++i) {
                mp.W[i] = R->fp8_eng.w_attn[ip][i]; mp.sc[i] = R->fp8_eng.sc_attn[ip][i];
                mp.X[i] = xs[i]; mp.Y[i] = ys[i]; mp.N[i] = ns[i]; mp.cumN[i + 1] = mp.cumN[i] + ns[i];
            }
            const size_t n2 = (size_t)M * (kInkHidden / 2);
            __half2* xh0 = reinterpret_cast<__half2*>(R->d_x_bf16);
            __half2* xhk = share_qkv ? xh0 : (xh0 + n2);
            __half2* xhv = share_qkv ? xh0 : (xh0 + 2 * n2);
            rtx5090::k_ink_f32_to_h2<<<(n2 + 255) / 256, 256, 0, R->st>>>(in_q, xh0, n2);
            if (!share_qkv) {
                rtx5090::k_ink_f32_to_h2<<<(n2 + 255) / 256, 256, 0, R->st>>>(in_k, xhk, n2);
                rtx5090::k_ink_f32_to_h2<<<(n2 + 255) / 256, 256, 0, R->st>>>(in_v, xhv, n2);
            }
            const int g8 = (mp.cumN[5] + 7) / 8;
            if (M == 1)      rtx5090::k_ink_gemv_multi_fp8_m1_l1<<<g8, 256, 0, R->st>>>(mp, xh0, xhk, xhv, kInkHidden);
            else if (M <= 4) rtx5090::k_ink_gemv_multi_fp8_smallM_l1<4><<<g8, 256, 0, R->st>>>(mp, xh0, xhk, xhv, M, kInkHidden);
            else if (M <= 8) rtx5090::k_ink_gemv_multi_fp8_smallM_l1<8><<<g8, 256, 0, R->st>>>(mp, xh0, xhk, xhv, M, kInkHidden);
            else             rtx5090::k_ink_gemv_multi_fp8_smallM_l1<16><<<g8, 256, 0, R->st>>>(mp, xh0, xhk, xhv, M, kInkHidden);
        } else {
            R->linear(p + ".attn.wq_du.weight", in_q, R->d_q, M, 0, false, true);
            R->linear(p + ".attn.wr_du.weight", in_q, R->d_r, M, 0, false, true);
            R->linear(p + ".attn.gate_attn.weight", in_q, R->d_gate_attn, M, 0, false, true);
            R->linear(p + ".attn.wk_dv.weight", in_k, R->d_k_raw, M, 0, false, true);
            R->linear(p + ".attn.wv_dv.weight", in_v, R->d_v_raw, M, 0, false, true);
        }
        R->linear(p + ".attn.attn_sink_proj.weight", in_q, R->d_sinks, M, 0, false, true);
        if (!is_swa) {
            R->linear(p + ".attn.k_sconv.weight_proj", in_k, R->d_k_dyn, M, 0, false, true);
            R->linear(p + ".attn.v_sconv.weight_proj", in_v, R->d_v_dyn, M, 0, false, true);
        }
    }

    void run_batched_wo_gemm(int ip, int M) {
        const std::string p = "model.llm.layers." + std::to_string(ip);
        if (R->fp8_sm.ready && M <= 16) {
            const auto* tr = R->fp8_sm.tr;
            const size_t n_pairs = (size_t)M * (kInkQDim / 2);
            opt5060::k_f32_to_h2<<<(n_pairs + 255) / 256, 256, 0, R->st>>>(R->d_attn_out, R->fp8_sm.d_x_h2, n_pairs);
            opt5060::InkMultiProjFp8 mp{};
            mp.count = 1; mp.cumN[0] = 0; mp.cumN[1] = kInkHidden;
            mp.W[0] = tr->w_attn[ip][5]; mp.sc[0] = tr->sc_attn[ip][5]; mp.Y[0] = R->d_wo_raw; mp.N[0] = kInkHidden;
            const int g8 = (kInkHidden + 7) / 8;
            if (M == 1)      opt5060::k_gemv_multi_fp8_m1_l1<<<g8, 256, 0, R->st>>>(mp, R->fp8_sm.d_x_h2, nullptr, nullptr, kInkQDim);
            else if (M <= 4) opt5060::k_gemv_multi_fp8_smallM_l1<4><<<g8, 256, 0, R->st>>>(mp, R->fp8_sm.d_x_h2, nullptr, nullptr, M, kInkQDim);
            else if (M <= 8) opt5060::k_gemv_multi_fp8_smallM_l1<8><<<g8, 256, 0, R->st>>>(mp, R->fp8_sm.d_x_h2, nullptr, nullptr, M, kInkQDim);
            else             opt5060::k_gemv_multi_fp8_smallM_l1<16><<<g8, 256, 0, R->st>>>(mp, R->fp8_sm.d_x_h2, nullptr, nullptr, M, kInkQDim);
            return;
        }
        if (R->fp8_eng.cache_ready && R->fp8_eng.w_attn[ip][5] != nullptr && M <= 16) {
            rtx5090::InkMultiProjFp8 mp{};
            mp.count = 1; mp.cumN[0] = 0; mp.cumN[1] = kInkHidden;
            mp.W[0] = R->fp8_eng.w_attn[ip][5]; mp.sc[0] = R->fp8_eng.sc_attn[ip][5];
            mp.X[0] = R->d_attn_out; mp.Y[0] = R->d_wo_raw; mp.N[0] = kInkHidden;
            const size_t n2 = (size_t)M * (kInkQDim / 2);
            __half2* xh0 = reinterpret_cast<__half2*>(R->d_x_bf16);
            rtx5090::k_ink_f32_to_h2<<<(n2 + 255) / 256, 256, 0, R->st>>>(R->d_attn_out, xh0, n2);
            const int g8 = (kInkHidden + 7) / 8;
            if (M == 1)      rtx5090::k_ink_gemv_multi_fp8_m1_l1<<<g8, 256, 0, R->st>>>(mp, xh0, nullptr, nullptr, kInkQDim);
            else if (M <= 4) rtx5090::k_ink_gemv_multi_fp8_smallM_l1<4><<<g8, 256, 0, R->st>>>(mp, xh0, nullptr, nullptr, M, kInkQDim);
            else if (M <= 8) rtx5090::k_ink_gemv_multi_fp8_smallM_l1<8><<<g8, 256, 0, R->st>>>(mp, xh0, nullptr, nullptr, M, kInkQDim);
            else             rtx5090::k_ink_gemv_multi_fp8_smallM_l1<16><<<g8, 256, 0, R->st>>>(mp, xh0, nullptr, nullptr, M, kInkQDim);
            return;
        }
        R->linear(p + ".attn.wo_ud.weight", R->d_attn_out, R->d_wo_raw, M, 0, false, true);
    }

    void run_batched_moe(int ip, int M) {
        const std::string p = "model.llm.layers." + std::to_string(ip);
        const float* w_gate = (const float*)R->m.trunk_ptr(p + ".mlp.gate.weight");
        const float* b_gate = (const float*)R->m.trunk_ptr(p + ".mlp.gate.bias");
        if (R->m.layer_has_host[ip] && R->m.hybrid.active) {
            launch_ink_moe_hybrid(
                R->st, R->cublas, R->m.d_sec4, R->m.d_experts[ip], R->m.moe_info[ip], ip, R->m.hybrid,
                w_gate, b_gate, R->d_moe_in, R->d_moe_raw, M, *R->cur_moe_ws, R->m.man.c.route_scale, true);
        } else if (R->m.all_sf4_vram && R->fp8_sm.ready && M <= 3) {
            launch_ink_moe_router(R->st, R->cublas, w_gate, b_gate, R->d_moe_in, M, *R->cur_moe_ws, R->m.man.c.route_scale, true);
            const size_t x_pairs = (size_t)M * (kInkHidden / 2);
            opt5060::k_f32_to_h2<<<(x_pairs + 255) / 256, 256, 0, R->st>>>(R->d_moe_in, R->fp8_sm.d_x_h2, x_pairs);
            if (M == 1) {
                opt5060::k_moe_gu_m1_l1<<<dim3(kInkInter / 16, kInkTopK), 256, 0, R->st>>>(
                    R->m.d_sec4, R->m.d_experts[ip], R->cur_moe_ws->topk_idx, R->fp8_sm.d_x_h2, R->fp8_sm.d_h_h2);
                opt5060::k_moe_dn_m1_l1<<<dim3((kInkHidden / 2) / 16, kInkTopK), 256, 0, R->st>>>(
                    R->m.d_sec4, R->m.d_experts[ip], R->cur_moe_ws->topk_idx, R->cur_moe_ws->topk_w, R->fp8_sm.d_h_h2, R->cur_moe_ws->y_pair);
            } else {
                k_ink_moe_bin<<<1, 128, 0, R->st>>>(R->m.d_experts[ip], R->cur_moe_ws->topk_idx, M, 8, R->cur_moe_ws->tb);
                const int max_act = std::min(kInkExperts, M * kInkTopK);
                opt5060::k_moe_sf4_grouped_reg_gu<<<dim3(kInkInter / 16, max_act), 256, 0, R->st>>>(
                    R->m.d_sec4, R->m.d_experts[ip], R->cur_moe_ws->tb, R->fp8_sm.d_x_h2, R->fp8_sm.d_h_h2);
                opt5060::k_moe_sf4_grouped_reg_dn<<<dim3((kInkHidden / 2) / 16, max_act), 256, 0, R->st>>>(
                    R->m.d_sec4, R->m.d_experts[ip], R->cur_moe_ws->tb, R->fp8_sm.d_h_h2, R->cur_moe_ws->topk_w, R->cur_moe_ws->y_pair);
            }
            k_ink_moe_reduce8<<<dim3((kInkHidden + 255) / 256, M), 256, 0, R->st>>>(R->cur_moe_ws->y_pair, R->d_moe_raw, M);
        } else if (rtx5090::moe_opt_on()) {
            rtx5090::launch_ink_moe_rtx5090(
                R->st, R->cublas, R->m.d_sec4, R->m.d_experts[ip], R->m.moe_info[ip],
                w_gate, b_gate, R->d_moe_in, R->d_moe_raw, M, *R->cur_moe_ws,
                R->d_ctrl_gain, reinterpret_cast<__half2*>(R->d_x_bf16),
                R->m.man.c.route_scale, true, true, false,
                R->fp8_eng.cache_ready ? R->fp8_eng.w_router_h2[ip] : nullptr, (R->max_slots == 1));
        } else {
            launch_ink_moe(
                R->st, R->cublas, R->m.d_sec4, R->m.d_experts[ip], R->m.moe_info[ip],
                w_gate, b_gate, R->d_moe_in, R->d_moe_raw, M, *R->cur_moe_ws, R->m.man.c.route_scale, true, true);
        }
    }

    // Pure GPU-only physical layer emit (100% CUDA-Graph capturable — zero host pointers or H2D!)
    void emit_physical_layer(
        int ip, const LoopRowDesc* d_layer_descs, uint32_t msg_mask, int M,
        int& n_blocks, int n_bank, int scratch_coda_layer = -1, bool any_stage_coda = false) {
        const std::string p = "model.llm.layers." + std::to_string(ip);
        const bool is_swa = R->m.man.c.is_swa[ip] != 0;
        const float* nw_q = (const float*)R->m.trunk_ptr(is_swa ? (p + ".attn_norm.weight") : (p + ".q_input_norm.weight"));
        const float* nw_k = (const float*)R->m.trunk_ptr(is_swa ? (p + ".attn_norm.weight") : (p + ".k_input_norm.weight"));
        const float* nw_v = (const float*)R->m.trunk_ptr(is_swa ? (p + ".attn_norm.weight") : (p + ".v_input_norm.weight"));

        const bool any_msg = (msg_mask != 0u);
        const size_t n_hid = (size_t)M * kInkHidden;

        const float* in_q = R->d_inp0;
        const float* in_k = R->d_inp0;
        const float* in_v = R->d_inp0;

        if (ip == 0) {
            k_ink_rms_norm<<<M, 256, 0, R->st>>>(d_row_cur, nw_q, R->d_inp0, nullptr, M, kInkHidden);
            in_q = in_k = in_v = R->d_inp0;
        } else if (!any_msg) {
            DepthStatePtrs stp{};
            for (int b = 0; b < n_blocks; ++b) stp.p[b] = d_row_blks + (size_t)b * n_hid;
            stp.p[n_blocks] = d_row_cur;
            stp.count = n_blocks + 1;
            const float* q_res = (const float*)R->m.trunk_ptr("model.llm.attn_res.attn_queries." + std::to_string(ip - 1));
            const int nq = is_swa ? 1 : 3;
            k_ink_attn_res_mix<<<M, 256, 0, R->st>>>(stp, q_res, R->d_mixed, nq, M, kInkHidden, nw_q, is_swa ? nullptr : nw_k, is_swa ? nullptr : nw_v);
            in_q = R->d_mixed;
            in_k = is_swa ? R->d_mixed : (R->d_mixed + n_hid);
            in_v = is_swa ? R->d_mixed : (R->d_mixed + 2 * n_hid);
        } else {
            const float* q_res = (const float*)R->m.trunk_ptr("model.llm.attn_res.attn_queries." + std::to_string(ip - 1));
            const int ci = ip - R->m.man.c.core_start;
            const bool ctrl_q8 = (R->m.tinfo(p + ".controllers.attn.down_weight").fmt == FMT_Q8ROW);
            const uint8_t* wd0_u = R->m.trunk_ptr(p + ".controllers.attn.down_weight");
            const uint8_t* wg0_u = R->m.trunk_ptr(p + ".controllers.attn.gain_weight");
            const uint8_t* wf0_u = R->m.trunk_ptr(p + ".controllers.attn.forget_weight");
            const uint8_t* wd1_u = R->m.trunk_ptr(p + ".controllers.k.down_weight");
            const uint8_t* wg1_u = R->m.trunk_ptr(p + ".controllers.k.gain_weight");
            const uint8_t* wf1_u = R->m.trunk_ptr(p + ".controllers.k.forget_weight");
            const uint8_t* wd2_u = R->m.trunk_ptr(p + ".controllers.v.down_weight");
            const uint8_t* wg2_u = R->m.trunk_ptr(p + ".controllers.v.gain_weight");
            const uint8_t* wf2_u = R->m.trunk_ptr(p + ".controllers.v.forget_weight");
            constexpr int D = kInkHidden, D2 = 2 * kInkHidden;

            for (int r = 0; r < M; ++r) {
                DepthStatePtrs stp{};
                for (int b = 0; b < n_blocks; ++b) stp.p[b] = d_row_blks + ((size_t)b * M + r) * D;
                stp.p[n_blocks] = d_row_cur + (size_t)r * D;
                stp.count = n_blocks + 1;
                float* out_q = R->d_inp0 + (size_t)r * D;
                float* out_k = R->d_inp1 + (size_t)r * D;
                float* out_v = R->d_inp2 + (size_t)r * D;
                if (((msg_mask >> r) & 1u) == 0u) {
                    const int nq = is_swa ? 1 : 3;
                    k_ink_attn_res_mix<<<1, 256, 0, R->st>>>(stp, q_res, R->d_mixed, nq, 1, D, nw_q, is_swa ? nullptr : nw_k, is_swa ? nullptr : nw_v);
                    INK_CK(cudaMemcpyAsync(out_q, R->d_mixed, D * 4, cudaMemcpyDeviceToDevice, R->st));
                    INK_CK(cudaMemcpyAsync(out_k, is_swa ? R->d_mixed : (R->d_mixed + D), D * 4, cudaMemcpyDeviceToDevice, R->st));
                    INK_CK(cudaMemcpyAsync(out_v, is_swa ? R->d_mixed : (R->d_mixed + 2 * D), D * 4, cudaMemcpyDeviceToDevice, R->st));
                } else {
                    DepthStatePtrs bst{};
                    for (int b = 0; b < n_bank; ++b) bst.p[b] = d_bank_blks + ((size_t)b * M + r) * D;
                    bst.p[n_bank] = d_bank_out + (size_t)r * D;
                    bst.count = n_bank + 1;
                    float* msgs_r = d_row_msgs + (size_t)r * 4 * D;
                    k_ink_attn_res_3x_cat_rms<<<dim3(1, 4), 256, 0, R->st>>>(
                        stp, q_res, is_swa, bst, R->m.d_msg_queries[ci], R->d_mixed, msgs_r, R->d_ctrl_cat, 1, D);
                    if (ctrl_q8) {
                        k_ink_ctrl_3x_down_q8_smallM<1><<<dim3(kInkGateRank, 3), 256, 0, R->st>>>(R->d_ctrl_cat, wd0_u, wd1_u, wd2_u, R->d_ctrl_gate, 1, D2);
                        k_ink_ctrl_3x_apply_q8_smallM<1><<<dim3(D / 16, 3), 256, 0, R->st>>>(
                            R->d_mixed, R->d_mixed + D, R->d_mixed + 2 * D, msgs_r, R->d_ctrl_gate,
                            wg0_u, wg1_u, wg2_u, wf0_u, wf1_u, wf2_u, out_q, out_k, out_v, 1, D);
                    } else {
                        k_ink_ctrl_3x_down_smallM<1><<<dim3(kInkGateRank, 3), 256, 0, R->st>>>(
                            R->d_ctrl_cat, (const float*)wd0_u, (const float*)wd1_u, (const float*)wd2_u, R->d_ctrl_gate, 1, D2);
                        k_ink_ctrl_3x_apply_smallM<1><<<dim3(D / 16, 3), 256, 0, R->st>>>(
                            R->d_mixed, R->d_mixed + D, R->d_mixed + 2 * D, msgs_r, R->d_ctrl_gate,
                            (const float*)wg0_u, (const float*)wg1_u, (const float*)wg2_u,
                            (const float*)wf0_u, (const float*)wf1_u, (const float*)wf2_u, out_q, out_k, out_v, 1, D);
                    }
                    k_ink_rms_norm_3x<<<dim3(1, 3), 256, 0, R->st>>>(out_q, out_k, out_v, nw_q, nw_k, nw_v, 1, D);
                }
            }
            in_q = R->d_inp0; in_k = R->d_inp1; in_v = R->d_inp2;
        }

        float* k_dyn_ptr = nullptr;
        float* v_dyn_ptr = nullptr;
        run_batched_qkv_gemms(ip, in_q, in_k, in_v, M, k_dyn_ptr, v_dyn_ptr);

        const auto& ti_qc = R->m.tinfo(p + ".attn.q_l2_clip.scale");
        const auto& ti_rc = R->m.tinfo(p + ".attn.rel_l2_clip.scale");
        const float* p_qc = (const float*)R->m.trunk_ptr(p + ".attn.q_l2_clip.scale");
        const float* p_rc = (const float*)R->m.trunk_ptr(p + ".attn.rel_l2_clip.scale");
        const float* rel_proj = (const float*)R->m.trunk_ptr(p + ".attn.rel_logits_proj.proj");

        float* sk_all = (scratch_coda_layer >= 0) ? d_sc_k : d_node_k;
        float* sv_all = (scratch_coda_layer >= 0) ? d_sc_v : d_node_v;
        float* ss_all = (scratch_coda_layer >= 0) ? d_sc_sconv : d_node_sconv;

        k_loop_post_qkv_staged_batch<<<dim3(64, M), 128, 0, R->st>>>(
            R->d_q, p_qc, (int)(ti_qc.bytes / 4),
            R->d_k_raw, R->d_v_raw, R->m.d_sconv_k[ip], R->m.d_sconv_v[ip],
            k_dyn_ptr, v_dyn_ptr, R->d_sconv_pool_arr, R->d_kv_desc_arr,
            R->d_r, p_rc, (int)(ti_rc.bytes / 4),
            sk_all, sv_all, ss_all, scratch_coda_layer, d_layer_descs, R->max_slots, !is_swa, M);

        k_ink_rel_table<<<dim3(kInkHeads, M), 256, 0, R->st>>>(R->d_r, rel_proj, R->d_rel_table, M);
        const int n_sp = is_swa ? 16 : kInkAttnMaxSplits;
        k_loop_flash_gqa_splitk_batch<<<dim3(kInkKVHeads, n_sp, M), 128, 0, R->st>>>(
            R->d_q, R->d_rel_table, R->d_sinks, R->d_kv_desc_arr,
            sk_all, sv_all, scratch_coda_layer, d_layer_descs, d_tp0,
            R->d_attn_pm, R->d_attn_pl, R->d_attn_po, M, n_sp);
        k_ink_flash_gqa_merge<<<dim3(kInkHeads, M), 128, 0, R->st>>>(
            R->d_attn_pm, R->d_attn_pl, R->d_attn_po, R->d_gate_attn, R->d_attn_out, M, n_sp);

        run_batched_wo_gemm(ip, M);

        const bool is_blk_bnd = (ip % R->m.man.c.block_size == 0);
        if (is_blk_bnd) {
            INK_CK(cudaMemcpyAsync(d_row_blks + (size_t)n_blocks * n_hid, d_row_cur, n_hid * 4, cudaMemcpyDeviceToDevice, R->st));
            n_blocks++;
        }
        k_loop_sconv4_staged_batch<<<dim3((kInkHidden + 255) / 256, M), 256, 0, R->st>>>(
            R->d_wo_raw, R->m.d_sconv_attn[ip], R->d_sconv_pool_arr, ss_all, scratch_coda_layer,
            d_layer_descs, d_row_cur, 2 * kInkKVDim, R->max_slots, M, kInkHidden, !is_blk_bnd);

        const float* mlp_nw = (const float*)R->m.trunk_ptr(p + ".mlp_norm.weight");
        const float* q_mlp  = (const float*)R->m.trunk_ptr("model.llm.attn_res.mlp_queries." + std::to_string(ip));
        if (!any_msg) {
            DepthStatePtrs stp{};
            for (int b = 0; b < n_blocks; ++b) stp.p[b] = d_row_blks + (size_t)b * n_hid;
            stp.p[n_blocks] = d_row_cur;
            stp.count = n_blocks + 1;
            k_ink_attn_res_mix<<<M, 256, 0, R->st>>>(stp, q_mlp, R->d_moe_in, 1, M, kInkHidden, mlp_nw);
        } else {
            constexpr int D = kInkHidden;
            const bool mlp_q8 = (R->m.tinfo(p + ".controllers.mlp.down_weight").fmt == FMT_Q8ROW);
            for (int r = 0; r < M; ++r) {
                DepthStatePtrs stp{};
                for (int b = 0; b < n_blocks; ++b) stp.p[b] = d_row_blks + ((size_t)b * M + r) * D;
                stp.p[n_blocks] = d_row_cur + (size_t)r * D;
                stp.count = n_blocks + 1;
                float* moe_in_r = R->d_moe_in + (size_t)r * D;
                if (((msg_mask >> r) & 1u) == 0u) {
                    k_ink_attn_res_mix<<<1, 256, 0, R->st>>>(stp, q_mlp, moe_in_r, 1, 1, D, mlp_nw);
                } else {
                    const float* msg3_r = d_row_msgs + ((size_t)r * 4 + 3) * D;
                    k_ink_mlp_res_cat_rms<<<1, 256, 0, R->st>>>(stp, q_mlp, msg3_r, moe_in_r, R->d_ctrl_cat, 1, D);
                    if (mlp_q8) {
                        R->run_loop_control_q8_norm(
                            moe_in_r, msg3_r,
                            R->m.trunk_ptr(p + ".controllers.mlp.down_weight"),
                            R->m.trunk_ptr(p + ".controllers.mlp.gain_weight"),
                            R->m.trunk_ptr(p + ".controllers.mlp.forget_weight"),
                            mlp_nw, moe_in_r, 1, true);
                    } else {
                        R->run_loop_control_norm(
                            moe_in_r, msg3_r,
                            (const float*)R->m.trunk_ptr(p + ".controllers.mlp.down_weight"),
                            (const float*)R->m.trunk_ptr(p + ".controllers.mlp.gain_weight"),
                            (const float*)R->m.trunk_ptr(p + ".controllers.mlp.forget_weight"),
                            mlp_nw, moe_in_r, 1, true, true);
                    }
                }
            }
        }

        run_batched_moe(ip, M);

        constexpr int mlp_off = 2 * kInkKVDim + kInkHidden;
        k_loop_sconv4_staged_batch<<<dim3((kInkHidden + 255) / 256, M), 256, 0, R->st>>>(
            R->d_moe_raw, R->m.d_sconv_mlp[ip], R->d_sconv_pool_arr, ss_all, scratch_coda_layer,
            d_layer_descs, d_row_cur, mlp_off, R->max_slots, M, kInkHidden, true);

        if (scratch_coda_layer >= 0 && any_stage_coda) {
            const int v = 42 + scratch_coda_layer;
            k_loop_mirror_coda_stage<<<dim3((kInkSconvCh + 255) / 256, M), 256, 0, R->st>>>(
                d_sc_k + (size_t)scratch_coda_layer * kMaxLoopNodes * kInkKVDim,
                d_sc_v + (size_t)scratch_coda_layer * kMaxLoopNodes * kInkKVDim,
                d_sc_sconv + (size_t)scratch_coda_layer * kMaxLoopNodes * kInkSconvCh,
                d_node_k + (size_t)v * kMaxLoopNodes * kInkKVDim,
                d_node_v + (size_t)v * kMaxLoopNodes * kInkKVDim,
                d_node_sconv + (size_t)v * kMaxLoopNodes * kInkSconvCh,
                d_layer_descs, M);
        }
    }

    template <typename EmitFn>
    void launch_or_capture(uint64_t key, EmitFn&& emit_fn) {
        if (!use_graphs || R->m.n_host_experts > 0) {
            emit_fn();
            return;
        }
        auto it = graph_cache.find(key);
        if (it != graph_cache.end()) {
            INK_CK(cudaGraphLaunch(it->second, R->st));
            return;
        }
        if (graph_cache.size() >= 32) {
            emit_fn();
            return;
        }
        cudaGraph_t gr = nullptr;
        cudaError_t ge = cudaStreamBeginCapture(R->st, cudaStreamCaptureModeThreadLocal);
        if (ge == cudaSuccess) {
            emit_fn();
            ge = cudaStreamEndCapture(R->st, &gr);
        }
        cudaGraphExec_t exec = nullptr;
        if (ge == cudaSuccess && gr) {
            ge = cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
            cudaGraphDestroy(gr);
        } else if (gr) {
            cudaGraphDestroy(gr);
        }
        if (ge == cudaSuccess && exec) {
            graph_cache[key] = exec;
            INK_CK(cudaGraphLaunch(exec, R->st));
        } else {
            (void)cudaGetLastError();
            use_graphs = false;
            emit_fn();
        }
    }

    void run_prelude_nodes(const int32_t* nids, int M) {
        const int n_pre_layers = R->m.man.c.core_start;
        int32_t h_toks[kMaxLoopNodes];
        for (int r = 0; r < M; ++r) h_toks[r] = nodes[nids[r]].tok;
        LoopRowDesc h_descs_all[6 * kMaxLoopNodes];
        int visits[kMaxLoopNodes];
        for (int ip = 0; ip < n_pre_layers; ++ip) {
            for (int r = 0; r < M; ++r) visits[r] = ip;
            build_batch_descs(nids, visits, nullptr, M, h_descs_all + ip * kMaxLoopNodes);
        }
        INK_CK(cudaMemcpyAsync(R->d_tok_ids, h_toks, (size_t)M * 4, cudaMemcpyHostToDevice, R->st));
        INK_CK(cudaMemcpyAsync(d_nids, nids, (size_t)M * 4, cudaMemcpyHostToDevice, R->st));
        INK_CK(cudaMemcpyAsync(d_tp0, &committed_pos, sizeof(int32_t), cudaMemcpyHostToDevice, R->st));
        INK_CK(cudaMemcpyAsync(d_descs, h_descs_all, (size_t)n_pre_layers * kMaxLoopNodes * sizeof(LoopRowDesc), cudaMemcpyHostToDevice, R->st));

        int n_blocks_out = 0;
        for (int ip = 0; ip < n_pre_layers; ++ip) if (ip % R->m.man.c.block_size == 0) n_blocks_out++;

        uint64_t gkey = (1ull << 56) | (uint64_t)M;
        launch_or_capture(gkey, [&]() {
            const auto& ei = R->m.tinfo("model.llm.embed.weight");
            k_ink_embed_norm<<<M, 256, 0, R->st>>>(
                R->m.embed_ptr(), ei.fmt,
                (const float*)R->m.trunk_ptr("model.llm.embed_norm.weight"),
                R->d_tok_ids, nullptr, nullptr, d_row_cur, M, kInkHidden);
            int n_blocks = 0;
            for (int ip = 0; ip < n_pre_layers; ++ip) {
                emit_physical_layer(ip, d_descs + ip * kMaxLoopNodes, 0u, M, n_blocks, 0, -1, false);
            }
            k_loop_scatter_state<<<dim3((kInkHidden + 255) / 256, M), 256, 0, R->st>>>(
                d_row_cur, d_row_blks, d_pre_cur, d_pre_blks, d_cur_state, d_cur_blks, d_nids, M, n_blocks);
        });
        for (int r = 0; r < M; ++r) {
            const int nid = nids[r];
            nodes[nid].n_pre_blk = n_blocks_out;
            nodes[nid].n_cur_blk = n_blocks_out;
            nodes[nid].n_bank = 0;
            nodes[nid].pass_done = 0;
        }
    }

    void run_mixed_core_step(const int32_t* nids, int M) {
        int32_t pass_r[kMaxLoopNodes];
        uint32_t msg_mask = 0u;
        const int n_pre = nodes[nids[0]].n_pre_blk;
        int n_bank = 0;
        for (int r = 0; r < M; ++r) {
            const int nid = nids[r];
            pass_r[r] = nodes[nid].pass_done;
            if (pass_r[r] > 0) {
                msg_mask |= (1u << r);
                n_bank = nodes[nid].n_cur_blk - (n_pre + 1);
                nodes[nid].n_bank = n_bank;
            }
        }
        const int core_start = R->m.man.c.core_start;
        const int core_end   = R->m.man.c.core_end;
        const int core_len   = core_end - core_start;
        LoopRowDesc h_descs_all[12 * kMaxLoopNodes];
        int visits[kMaxLoopNodes];
        for (int ip = core_start; ip < core_end; ++ip) {
            const int ci = ip - core_start;
            for (int r = 0; r < M; ++r) visits[r] = core_start + pass_r[r] * core_len + ci;
            build_batch_descs(nids, visits, nullptr, M, h_descs_all + ci * kMaxLoopNodes);
        }
        INK_CK(cudaMemcpyAsync(d_nids, nids, (size_t)M * 4, cudaMemcpyHostToDevice, R->st));
        INK_CK(cudaMemcpyAsync(d_pass, pass_r, (size_t)M * 4, cudaMemcpyHostToDevice, R->st));
        INK_CK(cudaMemcpyAsync(d_tp0, &committed_pos, sizeof(int32_t), cudaMemcpyHostToDevice, R->st));
        INK_CK(cudaMemcpyAsync(d_descs, h_descs_all, (size_t)core_len * kMaxLoopNodes * sizeof(LoopRowDesc), cudaMemcpyHostToDevice, R->st));

        int n_blocks_out = n_pre;
        for (int ip = core_start; ip < core_end; ++ip) if (ip % R->m.man.c.block_size == 0) n_blocks_out++;

        uint64_t gkey = (2ull << 56) | ((uint64_t)M << 40) | ((uint64_t)n_pre << 32) | ((uint64_t)n_bank << 24) | (uint64_t)msg_mask;
        launch_or_capture(gkey, [&]() {
            k_loop_prep_core<<<dim3((kInkHidden + 255) / 256, M), 256, 0, R->st>>>(
                d_pre_cur, d_pre_blks, d_cur_state, d_cur_blks, d_bank_blks, d_bank_out,
                d_row_cur, d_row_blks, d_nids, d_pass, M, n_pre, n_bank);
            int n_blocks = n_pre;
            for (int ip = core_start; ip < core_end; ++ip) {
                const int ci = ip - core_start;
                emit_physical_layer(ip, d_descs + ci * kMaxLoopNodes, msg_mask, M, n_blocks, n_bank, -1, false);
            }
            k_loop_scatter_state<<<dim3((kInkHidden + 255) / 256, M), 256, 0, R->st>>>(
                d_row_cur, d_row_blks, d_cur_state, d_cur_blks, nullptr, nullptr, d_nids, M, n_blocks);
        });
        for (int r = 0; r < M; ++r) {
            const int nid = nids[r];
            nodes[nid].n_cur_blk = n_blocks_out;
            nodes[nid].pass_done++;
        }
    }

    void readout_nodes_mixed(const int32_t* nids, int M, const bool* row_stage_coda,
                             int32_t* out_top1, int32_t* out_top2_ids = nullptr, float* out_top2_probs = nullptr) {
        if (M <= 0) return;
        const int n_blocks_in = nodes[nids[0]].n_cur_blk;
        const int coda_start = R->m.man.c.core_end;
        const int coda_end   = R->m.man.c.n_phys;
        const int coda_len   = coda_end - coda_start;
        bool any_stg = false;
        if (row_stage_coda) for (int r = 0; r < M; ++r) any_stg |= row_stage_coda[r];

        LoopRowDesc h_descs_all[6 * kMaxLoopNodes];
        int visits[kMaxLoopNodes];
        for (int ip = coda_start; ip < coda_end; ++ip) {
            const int coda_idx = ip - coda_start;
            for (int r = 0; r < M; ++r) visits[r] = 42 + coda_idx;
            build_batch_descs(nids, visits, row_stage_coda, M, h_descs_all + coda_idx * kMaxLoopNodes);
        }
        INK_CK(cudaMemcpyAsync(d_nids, nids, (size_t)M * 4, cudaMemcpyHostToDevice, R->st));
        INK_CK(cudaMemcpyAsync(d_tp0, &committed_pos, sizeof(int32_t), cudaMemcpyHostToDevice, R->st));
        INK_CK(cudaMemcpyAsync(d_descs, h_descs_all, (size_t)coda_len * kMaxLoopNodes * sizeof(LoopRowDesc), cudaMemcpyHostToDevice, R->st));

        uint64_t gkey = (3ull << 56) | ((uint64_t)M << 40) | ((uint64_t)n_blocks_in << 32) | (any_stg ? 1ull : 0ull);
        launch_or_capture(gkey, [&]() {
            k_loop_gather_state<<<dim3((kInkHidden + 255) / 256, M), 256, 0, R->st>>>(
                d_cur_state, d_cur_blks, d_row_cur, d_row_blks, d_nids, M, n_blocks_in);
            int n_blocks = n_blocks_in;
            for (int ip = coda_start; ip < coda_end; ++ip) {
                const int coda_idx = ip - coda_start;
                emit_physical_layer(ip, d_descs + coda_idx * kMaxLoopNodes, 0u, M, n_blocks, 0, coda_idx, any_stg);
            }
            const size_t n_hid = (size_t)M * kInkHidden;
            DepthStatePtrs stp{};
            for (int b = 0; b < n_blocks; ++b) stp.p[b] = d_row_blks + (size_t)b * n_hid;
            stp.p[n_blocks] = d_row_cur;
            stp.count = n_blocks + 1;
            k_ink_attn_res_mix<<<M, 256, 0, R->st>>>(stp, (const float*)R->m.trunk_ptr("model.llm.attn_res.output_query"),
                                                     R->d_moe_in, 1, M, kInkHidden);
            k_ink_rms_norm<<<M, 256, 0, R->st>>>(R->d_moe_in, (const float*)R->m.trunk_ptr("model.llm.norm.weight"),
                                                 R->d_h_norm, nullptr, M, kInkHidden);
        });

        if (out_top2_ids && out_top2_probs) {
            R->head_logits_full(M);
            int32_t* d_t2_i = reinterpret_cast<int32_t*>(R->d_ctrl_cat);
            float*   d_t2_p = R->d_ctrl_cat + 64;
            k_loop_top2_softmax<<<M, 256, 0, R->st>>>(R->d_logits, R->m.man.c.vocab_unpadded, d_t2_i, d_t2_p);
            INK_CK(cudaMemcpyAsync(out_top2_ids,   d_t2_i, (size_t)M * 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, R->st));
            INK_CK(cudaMemcpyAsync(out_top2_probs, d_t2_p, (size_t)M * 2 * sizeof(float),   cudaMemcpyDeviceToHost, R->st));
            INK_CK(cudaStreamSynchronize(R->st));
            if (out_top1) for (int r = 0; r < M; ++r) out_top1[r] = out_top2_ids[r * 2 + 0];
        } else {
            R->head_argmax_exact(M, out_top1);
        }
    }

    void readout_nodes(const int32_t* nids, int M, bool use_coda, bool stage_coda, int32_t* out_top1) {
        if (use_coda) {
            bool stg[kMaxLoopNodes];
            for (int r = 0; r < M; ++r) stg[r] = stage_coda;
            readout_nodes_mixed(nids, M, stg, out_top1);
            return;
        }
        int n_blocks = nodes[nids[0]].n_cur_blk;
        INK_CK(cudaMemcpyAsync(d_nids, nids, (size_t)M * 4, cudaMemcpyHostToDevice, R->st));
        k_loop_gather_state<<<dim3((kInkHidden + 255) / 256, M), 256, 0, R->st>>>(
            d_cur_state, d_cur_blks, d_row_cur, d_row_blks, d_nids, M, n_blocks);
        const size_t n_hid = (size_t)M * kInkHidden;
        DepthStatePtrs stp{};
        for (int b = 0; b < n_blocks; ++b) stp.p[b] = d_row_blks + (size_t)b * n_hid;
        stp.p[n_blocks] = d_row_cur;
        stp.count = n_blocks + 1;
        k_ink_attn_res_mix<<<M, 256, 0, R->st>>>(stp, (const float*)R->m.trunk_ptr("model.llm.attn_res.output_query"),
                                                 R->d_moe_in, 1, M, kInkHidden);
        k_ink_rms_norm<<<M, 256, 0, R->st>>>(R->d_moe_in, (const float*)R->m.trunk_ptr("model.llm.norm.weight"),
                                             R->d_h_norm, nullptr, M, kInkHidden);
        R->head_argmax_exact(M, out_top1);
    }

    void commit_node(int32_t nid) {
        INK_CK(cudaMemcpyAsync(d_commit_id, &nid, sizeof(int32_t), cudaMemcpyHostToDevice, R->st));
        k_ink_commit_sconv_all48<<<dim3(kInkVisits, 4), 256, 0, R->st>>>(
            R->d_sconv_pool_arr, d_node_sconv, d_commit_id, 1, 0, R->max_slots, kMaxLoopNodes);
        k_ink_commit_kv_all48<<<dim3(kInkVisits, kInkKVHeads), 128, 0, R->st>>>(
            R->d_kv_desc_arr, d_node_k, d_node_v, d_commit_id, committed_pos, 1, 0, kMaxLoopNodes);
        committed_pos++;
        for (int i = 0; i < kMaxLoopNodes; ++i) {
            if (nodes[i].active && nodes[i].parent == nid) nodes[i].parent = -1;
        }
        nodes[nid].active = false;
    }
};

} // namespace strata::ink
