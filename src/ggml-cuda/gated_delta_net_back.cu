// HOT-Step patch: gated-delta-net-back
//
// CUDA kernel of GGML_OP_GATED_DELTA_NET_BACK: the exact backward of the attention output of
// GGML_OP_GATED_DELTA_NET (scalar gate). The per-token formulas, the packed result layout and
// the CPU reference are in ggml-cpu/ops.cpp ("ggml_compute_forward_gated_delta_net_back_f32").
//
// One block owns one (head, sequence), S_v threads per block, scalar F32, no atomics:
//   1. snapshots: thread c owns state column c and replays the forward from s0, keeping the state at
//      the start of every GDN_BACK_SEG-th token (the last segment is not replayed here);
//   2. reverse walk, one segment at a time from the last: replay the segment from its snapshot into a
//      segment tape (the same code as step 1, so the same bits as a full tape would hold; the tape is
//      private to this kernel, so it uses [i][c] order instead of the forward's transposed [c][i],
//      which makes every access below coalesced across the threads of a warp), then walk its tokens
//      backwards in three phases per token separated by block barriers:
//        A (thread i owns row i)    G' += scale q dO, dq
//        B (thread c owns column c) kv, dd, dv, dkv, per-column parts of dbeta and dg
//        C (thread i owns row i)    dk, and G' for the previous token
//   Every sum has a fixed order (thread-local loops, shuffle reductions, thread 0 adds the
//   warp partials in order), so two runs are bit-identical.
//
// Scratch per (head, sequence), in S_v^2 floats: one per snapshot (T / GDN_BACK_SEG, rounded up,
// minus one), GDN_BACK_SEG (or T, if shorter) for the segment tape, and one for G'. That is 64 KiB
// per 64 tokens plus 4 MiB at S_v 128, against 64 KiB per token for a full tape. The forward runs
// about twice; the results are bit-identical to a full tape's.
#include "gated_delta_net_back.cuh"

static constexpr int GDN_BACK_SEG = 64;   // tokens between state snapshots

// Replay tokens [t0, t1) of one (head, sequence) for state column tid. init is the state before t0:
// s0 ([c][i], stride 1 from this column's row) when t0 is 0, else a snapshot ([i][c], stride S).
// seg receives the state after each token, token t0 first, in [i][c] order.
__device__ __forceinline__ void gated_delta_net_back_replay(
        const float * k, const float * v, const float * g, const float * beta,
        const float * init, int64_t init_stride, float * seg,
        int t0, int t1, int S, int H, int T, int b, int h, int tid) {
    const int64_t SS = (int64_t) S * S;
    for (int t = t0; t < t1; ++t) {
        const int64_t row = ((int64_t) b * T + t) * H + h;
        const float * k_t = k + row * S;
        const float bt    = beta[row];
        const float gd    = expf(g[row]);
        const float * sp  = t == t0 ? init : seg + (int64_t) (t - t0 - 1) * SS + tid;
        const int64_t si  = t == t0 ? init_stride : S;
        float * sn        = seg + (int64_t) (t - t0) * SS + tid;

        float kv = 0.0f;
        for (int i = 0; i < S; ++i) {
            kv += sp[i * si] * k_t[i];
        }
        const float d = (v[row * S + tid] - gd * kv) * bt;
        for (int i = 0; i < S; ++i) {
            sn[(int64_t) i * S] = gd * sp[i * si] + k_t[i] * d;
        }
    }
}

__global__ void gated_delta_net_back_cuda(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * s0, const float * dO, float * out, float * scratch_all,
        int S, int H, int T, int B, float scale) {
    // (head, sequence) is flattened onto grid X: grid Y and Z cap at 65535, and n_seqs is not bounded
    const int h   = blockIdx.x % H;
    const int b   = blockIdx.x / H;
    const int tid = threadIdx.x;               // column c in the forward replay and phase B, row i in A and C

    extern __shared__ float smem[];
    float * s_k   = smem;
    float * s_do  = s_k  + S;
    float * s_dl  = s_do + S;
    float * s_dkv = s_dl + S;
    float * s_red = s_dkv + S;                 // 2 floats per warp

    const int64_t SS    = (int64_t) S * S;
    const int64_t n     = (int64_t) S * H * T * B;
    const int64_t m     = (int64_t) H * T * B;
    float * out_dq      = out;
    float * out_dk      = out_dq + n;
    float * out_dv      = out_dk + n;
    float * out_dg      = out_dv + n;
    float * out_dbeta   = out_dg + m;

    const int64_t bh    = (int64_t) b * H + h;
    const float * s0_bh = s0 + bh * SS;        // [c * S + i]
    const int nseg      = (T + GDN_BACK_SEG - 1) / GDN_BACK_SEG;
    const int seg_len   = T < GDN_BACK_SEG ? T : GDN_BACK_SEG;
    float * snap        = scratch_all + bh * (nseg - 1 + seg_len + 1) * SS;   // snapshot j - 1 = state before token j * SEG, [i * S + c]
    float * tape        = snap + (int64_t) (nseg - 1) * SS;                   // [t - t0][i * S + c]
    float * G           = tape + (int64_t) seg_len * SS;                      // [i * S + c]

#define GDN_ROW(t) (((int64_t) b * T + (t)) * H + h)

    // state before the first token of segment j (thread c's column): s0 for the first, else a snapshot
#define GDN_INIT(j)   ((j) == 0 ? s0_bh + (int64_t) tid * S : snap + (int64_t) ((j) - 1) * SS + tid)
#define GDN_INIT_STRIDE(j) ((j) == 0 ? (int64_t) 1 : (int64_t) S)

    // 1. snapshots: replay every segment but the last through the segment tape and keep its final state
    for (int j = 0; j + 1 < nseg; ++j) {
        gated_delta_net_back_replay(k, v, g, beta, GDN_INIT(j), GDN_INIT_STRIDE(j), tape,
                j * GDN_BACK_SEG, (j + 1) * GDN_BACK_SEG, S, H, T, b, h, tid);
        const float * last = tape + (int64_t) (GDN_BACK_SEG - 1) * SS + tid;
        float * dst        = snap + (int64_t) j * SS + tid;
        for (int i = 0; i < S; ++i) {
            dst[(int64_t) i * S] = last[(int64_t) i * S];
        }
    }

    // G' = 0 (thread i zeroes row i)
    for (int c = 0; c < S; ++c) {
        G[(int64_t) tid * S + c] = 0.0f;
    }
    __syncthreads();

    // 2. reverse walk
    const int warp  = tid / WARP_SIZE;
    const int lane  = tid % WARP_SIZE;
    const int nwarp = S / WARP_SIZE;

    for (int j = nseg - 1; j >= 0; --j) {
        const int t0 = j * GDN_BACK_SEG;
        const int t1 = t0 + GDN_BACK_SEG < T ? t0 + GDN_BACK_SEG : T;

        __syncthreads();   // the previous segment's walk is done with the tape
        gated_delta_net_back_replay(k, v, g, beta, GDN_INIT(j), GDN_INIT_STRIDE(j), tape, t0, t1, S, H, T, b, h, tid);
        __syncthreads();   // phases A and C read other threads' columns of the tape

        for (int t = t1 - 1; t >= t0; --t) {
            const int64_t row = GDN_ROW(t);
            const float bt = beta[row];
            const float gd = expf(g[row]);
            const float * sa = tape + (int64_t) (t - t0) * SS;                   // S' [i * S + c]
            const bool first = t == 0;
            // S: s0 [c * S + i] for the first token, else the snapshot or the previous tape entry, [i * S + c]
            const float * sp = first ? s0_bh : t == t0 ? snap + (int64_t) (j - 1) * SS : tape + (int64_t) (t - t0 - 1) * SS;

            s_k[tid]  = k[row * S + tid];
            s_do[tid] = dO[row * S + tid];
            const float q_i = q[row * S + tid];
            __syncthreads();

            // A: G'[i][c] += scale q[i] dO[c]; dq[i] = scale sum_c S'[i][c] dO[c]
            {
                float acc = 0.0f;
                float * Gi = G + (int64_t) tid * S;
                const float * sai = sa + (int64_t) tid * S;
                for (int c = 0; c < S; ++c) {
                    acc   += sai[c] * s_do[c];
                    Gi[c] += scale * q_i * s_do[c];
                }
                out_dq[row * S + tid] = scale * acc;
            }
            __syncthreads();

            // B: column c = tid
            float dbeta_c, dg_c;
            {
                float a = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int i = 0; i < S; ++i) {
                    const float sv  = first ? sp[(int64_t) tid * S + i] : sp[(int64_t) i * S + tid];
                    const float gic = G[(int64_t) i * S + tid];
                    a  += sv * s_k[i];
                    a2 += s_k[i] * gic;
                    a3 += gic * sv;
                }
                const float r = v[row * S + tid] - gd * a;
                s_dl[tid]  = bt * r;
                s_dkv[tid] = -bt * gd * a2;
                out_dv[row * S + tid] = bt * a2;
                dbeta_c = a2 * r;
                dg_c    = a3 - bt * a2 * a;
            }
            dbeta_c = warp_reduce_sum(dbeta_c);
            dg_c    = warp_reduce_sum(dg_c);
            if (lane == 0) {
                s_red[2 * warp]     = dbeta_c;
                s_red[2 * warp + 1] = dg_c;
            }
            __syncthreads();   // also publishes s_dl and s_dkv
            if (tid == 0) {
                float db = 0.0f, dg = 0.0f;
                for (int w = 0; w < nwarp; ++w) {
                    db += s_red[2 * w];
                    dg += s_red[2 * w + 1];
                }
                out_dbeta[row] = db;
                out_dg[row]    = gd * dg;
            }

            // C: row i = tid. dk[i] = sum_c G'[i][c] d[c] + S[i][c] dkv[c]; G' -> previous token
            {
                float acc = 0.0f;
                const float k_i = s_k[tid];
                float * Gi = G + (int64_t) tid * S;
                for (int c = 0; c < S; ++c) {
                    const float sv  = first ? sp[(int64_t) c * S + tid] : sp[(int64_t) tid * S + c];
                    const float gic = Gi[c];
                    acc   += gic * s_dl[c] + sv * s_dkv[c];
                    Gi[c]  = gd * gic + k_i * s_dkv[c];
                }
                out_dk[row * S + tid] = acc;
            }
        }
    }
#undef GDN_INIT_STRIDE
#undef GDN_INIT
#undef GDN_ROW
}

bool ggml_cuda_gated_delta_net_back_supported(const ggml_tensor * op) {
    const int64_t S = op->src[2]->ne[0];
    for (int i = 0; i < 7; ++i) {
        if (op->src[i] == nullptr || op->src[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[i])) {
            return false;
        }
    }
    return op->type == GGML_TYPE_F32 && op->src[3]->ne[0] == 1 && S % WARP_SIZE == 0 && S <= 1024;
}

void ggml_cuda_op_gated_delta_net_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];
    const ggml_tensor * dO    = dst->src[6];

    GGML_ASSERT(ggml_cuda_gated_delta_net_back_supported(dst));

    const int S = (int) v->ne[0];
    const int H = (int) v->ne[1];
    const int T = (int) v->ne[2];
    const int B = (int) v->ne[3];

    // snapshots, segment tape and G' per (head, sequence), in S_v^2 floats; see the header comment
    const size_t n_seg   = (size_t) (T + GDN_BACK_SEG - 1) / GDN_BACK_SEG;
    const size_t n_slots = n_seg - 1 + (size_t) (T < GDN_BACK_SEG ? T : GDN_BACK_SEG) + 1;
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), (size_t) B * H * n_slots * S * S);

    const int    nwarp = S / WARP_SIZE;
    const size_t smem  = (4 * (size_t) S + 2 * nwarp) * sizeof(float);
    gated_delta_net_back_cuda<<<(unsigned) (H * B), S, smem, ctx.stream()>>>(
        (const float *) q->data, (const float *) k->data, (const float *) v->data,
        (const float *) g->data, (const float *) beta->data, (const float *) state->data,
        (const float *) dO->data, (float *) dst->data, scratch.get(),
        S, H, T, B, 1.0f / sqrtf((float) S));
    CUDA_CHECK(cudaGetLastError());
}
