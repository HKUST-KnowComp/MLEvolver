import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

attn_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Kt[bh, d, j] = K[bh, j, d]; one thread per element.
__global__ void transpose_kernel(const float* K, float* Kt, int64_t BH, int64_t L, int64_t D) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < BH * L * D) {
        int64_t d = idx % D;
        int64_t j = (idx / D) % L;
        int64_t bh = idx / (L * D);
        Kt[(bh * D + d) * L + j] = K[idx];
    }
}

// S[bh, i, j] = scale * sum_d Q[bh, i, d] * Kt[bh, d, j]; one thread per score.
__global__ void scores_kernel(const float* Q, const float* Kt, float* S,
                              int64_t BH, int64_t L, int64_t D, float scale) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < BH * L * L) {
        int64_t j = idx % L;
        int64_t i = (idx / L) % L;
        int64_t bh = idx / (L * L);
        const float* q = Q + (bh * L + i) * D;
        const float* kt = Kt + bh * D * L;
        float acc = 0.0f;
        for (int64_t d = 0; d < D; ++d) {
            acc += q[d] * kt[d * L + j];
        }
        S[idx] = acc * scale;
    }
}

// Row-wise softmax; one thread per row.
__global__ void softmax_kernel(const float* S, float* P, int64_t rows, int64_t L) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* s = S + r * L;
        float* p = P + r * L;
        float mx = -INFINITY;
        for (int64_t j = 0; j < L; ++j) {
            mx = fmaxf(mx, s[j]);
        }
        float sum = 0.0f;
        for (int64_t j = 0; j < L; ++j) {
            float e = expf(s[j] - mx);
            p[j] = e;
            sum += e;
        }
        for (int64_t j = 0; j < L; ++j) {
            p[j] = p[j] / sum;
        }
    }
}

// O[bh, i, d] = sum_j P[bh, i, j] * V[bh, j, d]; one thread per output element.
__global__ void pv_kernel(const float* P, const float* V, float* O,
                          int64_t BH, int64_t L, int64_t D) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < BH * L * D) {
        int64_t d = idx % D;
        int64_t i = (idx / D) % L;
        int64_t bh = idx / (L * D);
        const float* p = P + (bh * L + i) * L;
        const float* v = V + bh * L * D;
        float acc = 0.0f;
        for (int64_t j = 0; j < L; ++j) {
            acc += p[j] * v[j * D + d];
        }
        O[idx] = acc;
    }
}

torch::Tensor attention_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    Q = Q.contiguous();
    K = K.contiguous();
    V = V.contiguous();
    int64_t nb = Q.size(0);
    int64_t nh = Q.size(1);
    int64_t L = Q.size(2);
    int64_t D = Q.size(3);
    int64_t BH = nb * nh;
    float scale = 1.0f / sqrtf((float)D);

    auto Kt = torch::zeros({nb, nh, D, L}, Q.options());
    auto S = torch::zeros({nb, nh, L, L}, Q.options());
    auto P = torch::zeros({nb, nh, L, L}, Q.options());
    auto O = torch::zeros({nb, nh, L, D}, Q.options());

    const int block_size = 256;
    int64_t n_scores = BH * L * L;
    int64_t n_rows = BH * L;
    int64_t n_out = BH * L * D;

    transpose_kernel<<<(n_out + block_size - 1) / block_size, block_size>>>(
        K.data_ptr<float>(), Kt.data_ptr<float>(), BH, L, D);
    scores_kernel<<<(n_scores + block_size - 1) / block_size, block_size>>>(
        Q.data_ptr<float>(), Kt.data_ptr<float>(), S.data_ptr<float>(), BH, L, D, scale);
    softmax_kernel<<<(n_rows + block_size - 1) / block_size, block_size>>>(
        S.data_ptr<float>(), P.data_ptr<float>(), n_rows, L);
    pv_kernel<<<(n_out + block_size - 1) / block_size, block_size>>>(
        P.data_ptr<float>(), V.data_ptr<float>(), O.data_ptr<float>(), BH, L, D);
    return O;
}
"""

attn_cpp_source = "torch::Tensor attention_cuda(torch::Tensor Q, torch::Tensor K, torch::Tensor V);"

attn_op = load_inline(
    name="seed_l1p97_attention",
    cpp_sources=attn_cpp_source,
    cuda_sources=attn_source,
    functions=["attention_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.attn_op = attn_op

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        return self.attn_op.attention_cuda(Q, K, V)
