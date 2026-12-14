import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

sig_lse_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// Linear: out[m, n] = sum_k x[m, k] * w[n, k] + bias[n]. One thread per output
// element, double accumulator; consecutive threads take consecutive rows m.
__global__ void linear_kernel(const float* x, const float* w, const float* bias, float* out,
                              int64_t rows, int64_t in_f, int64_t out_f) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * out_f) return;
    int64_t n = idx / rows;
    int64_t m = idx % rows;
    double acc = 0.0;
    for (int64_t k = 0; k < in_f; ++k) {
        acc += (double)x[m * in_f + k] * (double)w[n * in_f + k];
    }
    out[m * out_f + n] = (float)(acc + (double)bias[n]);
}

// Sigmoid: one thread per row, looping over its columns.
__global__ void sigmoid_kernel(const float* x, float* out, int64_t rows, int64_t cols) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    for (int64_t j = 0; j < cols; ++j) {
        out[r * cols + j] = 1.0f / (1.0f + expf(-x[r * cols + j]));
    }
}

// LogSumExp over dim 1: one thread per row. Row max, then the sum of
// exp(x - max) accumulated in double, then max + log(sum).
__global__ void logsumexp_kernel(const float* x, float* out, int64_t rows, int64_t cols) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* row = x + r * cols;
    float m = row[0];
    for (int64_t j = 1; j < cols; ++j) {
        m = fmaxf(m, row[j]);
    }
    double s = 0.0;
    for (int64_t j = 0; j < cols; ++j) {
        s += (double)expf(row[j] - m);
    }
    out[r] = (float)((double)m + log(s));
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    x = x.contiguous();
    w = w.contiguous();
    bias = bias.contiguous();
    int64_t rows = x.size(0);
    int64_t in_f = x.size(1);
    int64_t out_f = w.size(0);
    auto out = torch::zeros({rows, out_f}, x.options());
    const int block_size = 256;
    const int64_t num_blocks = (rows * out_f + block_size - 1) / block_size;
    linear_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), w.data_ptr<float>(), bias.data_ptr<float>(),
                                              out.data_ptr<float>(), rows, in_f, out_f);
    return out;
}

torch::Tensor sigmoid_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t rows = x.size(0);
    int64_t cols = x.size(1);
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int64_t num_blocks = (rows + block_size - 1) / block_size;
    sigmoid_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    return out;
}

torch::Tensor logsumexp_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t rows = x.size(0);
    int64_t cols = x.size(1);
    auto out = torch::zeros({rows}, x.options());
    const int block_size = 256;
    const int64_t num_blocks = (rows + block_size - 1) / block_size;
    logsumexp_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    return out;
}
"""

sig_lse_cpp_source = """
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);
torch::Tensor sigmoid_cuda(torch::Tensor x);
torch::Tensor logsumexp_cuda(torch::Tensor x);
"""

sig_lse_op = load_inline(
    name="seed_l2p45_linear_sigmoid_lse",
    cpp_sources=sig_lse_cpp_source,
    cuda_sources=sig_lse_source,
    functions=["linear_cuda", "sigmoid_cuda", "logsumexp_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)
        self.sig_lse_op = sig_lse_op

    def forward(self, x):
        x = self.linear1(x)
        x = self.sig_lse_op.sigmoid_cuda(x)
        x = self.sig_lse_op.linear_cuda(x, self.linear2.weight, self.linear2.bias)
        x = self.sig_lse_op.logsumexp_cuda(x)
        return x
