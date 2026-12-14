import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

pool_sum_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// MaxPool1d (stride = kernel size): one thread per row, looping over its windows.
__global__ void maxpool_kernel(const float* x, float* out, int64_t rows, int64_t in_len,
                               int64_t out_len, int64_t k) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    for (int64_t j = 0; j < out_len; ++j) {
        const float* src = x + r * in_len + j * k;
        float m = src[0];
        for (int64_t t = 1; t < k; ++t) {
            m = fmaxf(m, src[t]);
        }
        out[r * out_len + j] = m;
    }
}

// Sum over dim 1: one thread per row, sequential loop, double accumulation.
__global__ void row_sum_kernel(const float* x, float* out, int64_t rows, int64_t cols) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    double s = 0.0;
    for (int64_t j = 0; j < cols; ++j) {
        s += (double)x[r * cols + j];
    }
    out[r] = (float)s;
}

// Scale: one thread per element.
__global__ void scale_kernel(const float* x, float* out, int64_t size, float s) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] * s;
    }
}

torch::Tensor maxpool_cuda(torch::Tensor x, int64_t k) {
    x = x.contiguous();
    int64_t rows = x.size(0);
    int64_t in_len = x.size(1);
    int64_t out_len = (in_len - k) / k + 1;
    auto out = torch::zeros({rows, out_len}, x.options());
    const int block_size = 256;
    const int64_t num_blocks = (rows + block_size - 1) / block_size;
    maxpool_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(),
                                               rows, in_len, out_len, k);
    return out;
}

torch::Tensor row_sum_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t rows = x.size(0);
    int64_t cols = x.size(1);
    auto out = torch::zeros({rows}, x.options());
    const int block_size = 256;
    const int64_t num_blocks = (rows + block_size - 1) / block_size;
    row_sum_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    return out;
}

torch::Tensor scale_cuda(torch::Tensor x, double s) {
    x = x.contiguous();
    auto size = x.numel();
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    scale_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size, (float)s);
    return out;
}
"""

pool_sum_cpp_source = """
torch::Tensor maxpool_cuda(torch::Tensor x, int64_t k);
torch::Tensor row_sum_cuda(torch::Tensor x);
torch::Tensor scale_cuda(torch::Tensor x, double s);
"""

pool_sum_op = load_inline(
    name="seed_l2p55_pool_sum_scale",
    cpp_sources=pool_sum_cpp_source,
    cuda_sources=pool_sum_source,
    functions=["maxpool_cuda", "row_sum_cuda", "scale_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.pool_k = kernel_size
        self.scale_factor = scale_factor
        self.pool_sum_op = pool_sum_op

    def forward(self, x):
        x = self.matmul(x)
        x = self.pool_sum_op.maxpool_cuda(x, self.pool_k)
        x = self.pool_sum_op.row_sum_cuda(x)
        x = self.pool_sum_op.scale_cuda(x, self.scale_factor)
        return x
