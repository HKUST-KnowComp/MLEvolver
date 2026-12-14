import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

elementwise_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// Each kernel: one thread per row, looping over the columns.
__global__ void sigmoid_kernel(const float* x, float* out, int64_t rows, int64_t cols) {
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    for (int64_t col = 0; col < cols; ++col) {
        int64_t i = row * cols + col;
        out[i] = 1.0f / (1.0f + expf(-x[i]));
    }
}

__global__ void mul_kernel(const float* a, const float* b, float* out, int64_t rows, int64_t cols) {
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    for (int64_t col = 0; col < cols; ++col) {
        int64_t i = row * cols + col;
        out[i] = a[i] * b[i];
    }
}

__global__ void div_scalar_kernel(const float* x, float d, float* out, int64_t rows, int64_t cols) {
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    for (int64_t col = 0; col < cols; ++col) {
        int64_t i = row * cols + col;
        out[i] = x[i] / d;
    }
}

__global__ void clamp_kernel(const float* x, float lo, float hi, float* out, int64_t rows, int64_t cols) {
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    for (int64_t col = 0; col < cols; ++col) {
        int64_t i = row * cols + col;
        out[i] = fminf(fmaxf(x[i], lo), hi);
    }
}

__global__ void tanh_kernel(const float* x, float* out, int64_t rows, int64_t cols) {
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    for (int64_t col = 0; col < cols; ++col) {
        int64_t i = row * cols + col;
        out[i] = tanhf(x[i]);
    }
}

static int64_t row_blocks(int64_t rows) {
    return (rows + 255) / 256;
}

torch::Tensor sigmoid_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t rows = x.size(0), cols = x.size(1);
    auto out = torch::zeros_like(x);
    sigmoid_kernel<<<row_blocks(rows), 256>>>(x.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    return out;
}

torch::Tensor mul_cuda(torch::Tensor a, torch::Tensor b) {
    a = a.contiguous();
    b = b.contiguous();
    int64_t rows = a.size(0), cols = a.size(1);
    auto out = torch::zeros_like(a);
    mul_kernel<<<row_blocks(rows), 256>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    return out;
}

torch::Tensor div_scalar_cuda(torch::Tensor x, double d) {
    x = x.contiguous();
    int64_t rows = x.size(0), cols = x.size(1);
    auto out = torch::zeros_like(x);
    div_scalar_kernel<<<row_blocks(rows), 256>>>(x.data_ptr<float>(), (float)d, out.data_ptr<float>(), rows, cols);
    return out;
}

torch::Tensor clamp_cuda(torch::Tensor x, double lo, double hi) {
    x = x.contiguous();
    int64_t rows = x.size(0), cols = x.size(1);
    auto out = torch::zeros_like(x);
    clamp_kernel<<<row_blocks(rows), 256>>>(x.data_ptr<float>(), (float)lo, (float)hi, out.data_ptr<float>(), rows, cols);
    return out;
}

torch::Tensor tanh_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t rows = x.size(0), cols = x.size(1);
    auto out = torch::zeros_like(x);
    tanh_kernel<<<row_blocks(rows), 256>>>(x.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    return out;
}
"""

elementwise_cpp_source = """
torch::Tensor sigmoid_cuda(torch::Tensor x);
torch::Tensor mul_cuda(torch::Tensor a, torch::Tensor b);
torch::Tensor div_scalar_cuda(torch::Tensor x, double d);
torch::Tensor clamp_cuda(torch::Tensor x, double lo, double hi);
torch::Tensor tanh_cuda(torch::Tensor x);
"""

elementwise_ops = load_inline(
    name="seed_l2p81_elementwise",
    cpp_sources=elementwise_cpp_source,
    cuda_sources=elementwise_source,
    functions=["sigmoid_cuda", "mul_cuda", "div_scalar_cuda", "clamp_cuda", "tanh_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)
        self.ops = elementwise_ops

    def forward(self, x):
        x = self.gemm(x)
        s = self.ops.sigmoid_cuda(x)
        x = self.ops.mul_cuda(x, s)
        x = self.ops.div_scalar_cuda(x, 2.0)
        x = self.ops.clamp_cuda(x, -1.0, 1.0)
        x = self.ops.tanh_cuda(x)
        x = self.ops.clamp_cuda(x, -1.0, 1.0)
        return x
