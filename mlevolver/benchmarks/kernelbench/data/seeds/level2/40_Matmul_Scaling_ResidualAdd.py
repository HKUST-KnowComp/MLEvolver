import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

scale_res_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// Copy: one thread per row, looping over its columns.
__global__ void copy_kernel(const float* x, float* out, int64_t rows, int64_t cols) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    for (int64_t j = 0; j < cols; ++j) {
        out[r * cols + j] = x[r * cols + j];
    }
}

// Scale: one thread per row, looping over its columns.
__global__ void scale_kernel(const float* x, float* out, int64_t rows, int64_t cols, float s) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    for (int64_t j = 0; j < cols; ++j) {
        out[r * cols + j] = x[r * cols + j] * s;
    }
}

// Add: one thread per row, looping over its columns.
__global__ void add_kernel(const float* a, const float* b, float* out, int64_t rows, int64_t cols) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    for (int64_t j = 0; j < cols; ++j) {
        out[r * cols + j] = a[r * cols + j] + b[r * cols + j];
    }
}

torch::Tensor copy_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t rows = x.size(0);
    int64_t cols = x.size(1);
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int64_t num_blocks = (rows + block_size - 1) / block_size;
    copy_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    return out;
}

torch::Tensor scale_cuda(torch::Tensor x, double s) {
    x = x.contiguous();
    int64_t rows = x.size(0);
    int64_t cols = x.size(1);
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int64_t num_blocks = (rows + block_size - 1) / block_size;
    scale_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), rows, cols, (float)s);
    return out;
}

torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b) {
    a = a.contiguous();
    b = b.contiguous();
    int64_t rows = a.size(0);
    int64_t cols = a.size(1);
    auto out = torch::zeros_like(a);
    const int block_size = 256;
    const int64_t num_blocks = (rows + block_size - 1) / block_size;
    add_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    return out;
}
"""

scale_res_cpp_source = """
torch::Tensor copy_cuda(torch::Tensor x);
torch::Tensor scale_cuda(torch::Tensor x, double s);
torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b);
"""

scale_res_op = load_inline(
    name="seed_l2p40_scale_residual",
    cpp_sources=scale_res_cpp_source,
    cuda_sources=scale_res_source,
    functions=["copy_cuda", "scale_cuda", "add_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor
        self.scale_res_op = scale_res_op

    def forward(self, x):
        x = self.matmul(x)
        original_x = self.scale_res_op.copy_cuda(x)
        x = self.scale_res_op.scale_cuda(x, self.scaling_factor)
        x = self.scale_res_op.add_cuda(x, original_x)
        return x
