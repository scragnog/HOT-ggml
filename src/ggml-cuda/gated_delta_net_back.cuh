#include "common.cuh"
#include "ggml.h"

// HOT-Step patch: gated-delta-net-back. CUDA kernel of GGML_OP_GATED_DELTA_NET_BACK.
void ggml_cuda_op_gated_delta_net_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// supports_op: F32, contiguous, scalar gate, no q/k head broadcast, S_v a multiple of 32 up to 1024
bool ggml_cuda_gated_delta_net_back_supported(const ggml_tensor * op);
