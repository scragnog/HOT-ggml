// HOT-Step patch: gated-delta-net-back
//
// CUDA kernel of GGML_OP_GATED_DELTA_NET_BACK: the exact backward of the attention output of
// GGML_OP_GATED_DELTA_NET (scalar gate). The per-token formulas, the packed result layout and
// the CPU reference are in ggml-cpu/ops.cpp ("ggml_compute_forward_gated_delta_net_back_f32").
//
// One block owns one (head, sequence), S_v threads per block, scalar F32, no atomics:
//   1. forward replay: thread c owns state column c and writes the state after every token into
//      a tape in global memory (the tape is private to this kernel, so it uses [i][c] order
//      instead of the forward's transposed [c][i], which makes every access below coalesced
//      across the threads of a warp);
//   2. reverse walk over the tokens, three phases per token separated by block barriers:
//        A (thread i owns row i)    G' += scale q dO, dq
//        B (thread c owns column c) kv, dd, dv, dkv, per-column parts of dbeta and dg
//        C (thread i owns row i)    dk, and G' for the previous token
//   Every sum has a fixed order (thread-local loops, shuffle reductions, thread 0 adds the
//   warp partials in order), so two runs are bit-identical.
//
// The tape is T * S_v^2 floats per (head, sequence): 1 MiB per token per layer for S_v 128 and
// 16 heads. v1 caps it (GDN_BACK_MAX_TAPE_BYTES = 2048 tokens at that size) and has no snapshots.
#include "gated_delta_net_back.cuh"

static constexpr size_t GDN_BACK_MAX_TAPE_BYTES = (size_t) 2 << 30;

__global__ void gated_delta_net_back_cuda(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * s0, const float * dO, float * out, float * tape_all, float * G_all,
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
    float * tape        = tape_all + bh * T * SS;   // [t][i * S + c]
    float * G           = G_all + bh * SS;          // [i * S + c]

#define GDN_ROW(t) (((int64_t) b * T + (t)) * H + h)

    // 1. forward replay (thread c owns column c; reads only its own column of the previous token)
    for (int t = 0; t < T; ++t) {
        const int64_t row = GDN_ROW(t);
        const float * k_t = k + row * S;
        const float bt    = beta[row];
        const float gd    = expf(g[row]);
        const float * sp  = t == 0 ? s0_bh + (int64_t) tid * S : tape + (int64_t) (t - 1) * SS + tid;
        const int64_t si  = t == 0 ? 1 : S;
        float * sn        = tape + (int64_t) t * SS + tid;

        float kv = 0.0f;
        for (int i = 0; i < S; ++i) {
            kv += sp[i * si] * k_t[i];
        }
        const float d = (v[row * S + tid] - gd * kv) * bt;
        for (int i = 0; i < S; ++i) {
            sn[(int64_t) i * S] = gd * sp[i * si] + k_t[i] * d;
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

    for (int t = T - 1; t >= 0; --t) {
        const int64_t row = GDN_ROW(t);
        const float bt = beta[row];
        const float gd = expf(g[row]);
        const float * sa = tape + (int64_t) t * SS;                          // S' [i * S + c]
        const bool first = t == 0;
        const float * sp = first ? s0_bh : tape + (int64_t) (t - 1) * SS;    // S: [c * S + i] when first, else [i * S + c]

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

    const size_t n_tape = (size_t) B * H * T * S * S;
    const size_t n_G    = (size_t) B * H * S * S;
    if (n_tape * sizeof(float) > GDN_BACK_MAX_TAPE_BYTES) {
        GGML_ABORT("gated_delta_net_back: state tape of %zu MiB exceeds the 2048 MiB v1 cap "
                   "(S_v %d, %d heads, %d sequences, %d tokens): shorten the training window",
                   n_tape * sizeof(float) >> 20, S, H, B, T);
    }
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), n_tape + n_G);

    const int    nwarp = S / WARP_SIZE;
    const size_t smem  = (4 * (size_t) S + 2 * nwarp) * sizeof(float);
    gated_delta_net_back_cuda<<<(unsigned) (H * B), S, smem, ctx.stream()>>>(
        (const float *) q->data, (const float *) k->data, (const float *) v->data,
        (const float *) g->data, (const float *) beta->data, (const float *) state->data,
        (const float *) dO->data, (float *) dst->data, scratch.get(), scratch.get() + n_tape,
        S, H, T, B, 1.0f / sqrtf((float) S));
    CUDA_CHECK(cudaGetLastError());
}
