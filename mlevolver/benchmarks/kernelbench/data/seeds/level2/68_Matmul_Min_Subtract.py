import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

min_sub_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread per row, looping over the columns: out = min(x, c).
__global__ void min_const_kernel(const float* x, const float* c, float* out, int64_t rows, int64_t cols) {
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    for (int64_t col = 0; col < cols; ++col) {
        int64_t i = row * cols + col;
        out[i] = fminf(x[i], c[0]);
    }
}

// One thread per row, looping over the columns: out = x - c.
__global__ void sub_const_kernel(const float* x, const float* c, float* out, int64_t rows, int64_t cols) {
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    for (int64_t col = 0; col < cols; ++col) {
        int64_t i = row * cols + col;
        out[i] = x[i] - c[0];
    }
}

static int64_t row_blocks(int64_t rows) {
    return (rows + 255) / 256;
}

torch::Tensor min_const_cuda(torch::Tensor x, torch::Tensor c) {
    x = x.contiguous();
    c = c.contiguous();
    int64_t rows = x.size(0), cols = x.size(1);
    auto out = torch::zeros_like(x);
    min_const_kernel<<<row_blocks(rows), 256>>>(x.data_ptr<float>(), c.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    return out;
}

torch::Tensor sub_const_cuda(torch::Tensor x, torch::Tensor c) {
    x = x.contiguous();
    c = c.contiguous();
    int64_t rows = x.size(0), cols = x.size(1);
    auto out = torch::zeros_like(x);
    sub_const_kernel<<<row_blocks(rows), 256>>>(x.data_ptr<float>(), c.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    return out;
}
"""

min_sub_cpp_source = """
torch::Tensor min_const_cuda(torch::Tensor x, torch::Tensor c);
torch::Tensor sub_const_cuda(torch::Tensor x, torch::Tensor c);
"""

min_sub_op = load_inline(
    name="seed_l2p68_min_sub",
    cpp_sources=min_sub_cpp_source,
    cuda_sources=min_sub_source,
    functions=["min_const_cuda", "sub_const_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, constant):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.constant = nn.Parameter(torch.tensor(constant))
        self.min_sub_op = min_sub_op

    def forward(self, x):
        x = self.linear(x)
        x = self.min_sub_op.min_const_cuda(x, self.constant)
        x = self.min_sub_op.sub_const_cuda(x, self.constant)
        return x
