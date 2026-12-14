import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread per element: relu.
__global__ void relu_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fmaxf(x[idx], 0.0f);
    }
}

// One thread per element: x + value.
__global__ void add_scalar_kernel(const float* x, float* out, float value, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] + value;
    }
}

// One thread per element: x / value.
__global__ void div_scalar_kernel(const float* x, float* out, float value, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] / value;
    }
}

// One thread per element: clamp to [lo, hi].
__global__ void clamp_kernel(const float* x, float* out, float lo, float hi, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fminf(fmaxf(x[idx], lo), hi);
    }
}

// One thread per element: a * b.
__global__ void mul_kernel(const float* a, const float* b, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] * b[idx];
    }
}

torch::Tensor relu_cuda(torch::Tensor x) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    relu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor add_scalar_cuda(torch::Tensor x, double value) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    add_scalar_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), (float)value, size);
    return out;
}

torch::Tensor div_scalar_cuda(torch::Tensor x, double value) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    div_scalar_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), (float)value, size);
    return out;
}

torch::Tensor clamp_cuda(torch::Tensor x, double lo, double hi) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    clamp_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), (float)lo, (float)hi, size);
    return out;
}

torch::Tensor mul_cuda(torch::Tensor a, torch::Tensor b) {
    a = a.contiguous();
    b = b.contiguous();
    auto out = torch::zeros_like(a);
    int64_t size = a.numel();
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    mul_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}
"""

ops_cpp_source = """
torch::Tensor relu_cuda(torch::Tensor x);
torch::Tensor add_scalar_cuda(torch::Tensor x, double value);
torch::Tensor div_scalar_cuda(torch::Tensor x, double value);
torch::Tensor clamp_cuda(torch::Tensor x, double lo, double hi);
torch::Tensor mul_cuda(torch::Tensor a, torch::Tensor b);
"""

seed_ops = load_inline(
    name="seed_l2p57_ops",
    cpp_sources=ops_cpp_source,
    cuda_sources=ops_source,
    functions=["relu_cuda", "add_scalar_cuda", "div_scalar_cuda", "clamp_cuda", "mul_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = seed_ops.relu_cuda(x)
        t = seed_ops.add_scalar_cuda(x, 3.0)
        t = seed_ops.div_scalar_cuda(t, 6.0)
        t = seed_ops.clamp_cuda(t, 0.0, 1.0)
        x = seed_ops.mul_cuda(x, t)
        return x
