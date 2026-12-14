import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread per element: min(x, constant).
__global__ void min_const_kernel(const float* x, float* out, float value, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fminf(x[idx], value);
    }
}

// One thread per element: add the per-channel bias.
__global__ void bias_add_kernel(const float* x, const float* bias, float* out,
                                int64_t size, int64_t channels, int64_t plane) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int64_t c = (idx / plane) % channels;
        out[idx] = x[idx] + bias[c];
    }
}

// One thread per element: multiply by a scalar.
__global__ void scale_kernel(const float* x, float* out, float factor, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] * factor;
    }
}

torch::Tensor min_const_cuda(torch::Tensor x, double value) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    min_const_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), (float)value, size);
    return out;
}

torch::Tensor bias_add_cuda(torch::Tensor x, torch::Tensor bias) {
    x = x.contiguous();
    bias = bias.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    int64_t channels = x.size(1);
    int64_t plane = x.size(2) * x.size(3);
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    bias_add_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
                                                size, channels, plane);
    return out;
}

torch::Tensor scale_cuda(torch::Tensor x, double factor) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    scale_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), (float)factor, size);
    return out;
}
"""

ops_cpp_source = """
torch::Tensor min_const_cuda(torch::Tensor x, double value);
torch::Tensor bias_add_cuda(torch::Tensor x, torch::Tensor bias);
torch::Tensor scale_cuda(torch::Tensor x, double factor);
"""

seed_ops = load_inline(
    name="seed_l2p31_ops",
    cpp_sources=ops_cpp_source,
    cuda_sources=ops_source,
    functions=["min_const_cuda", "bias_add_cuda", "scale_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.constant_value = constant_value
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv(x)
        x = seed_ops.min_const_cuda(x, float(self.constant_value))
        x = seed_ops.bias_add_cuda(x, self.bias)
        x = seed_ops.scale_cuda(x, float(self.scaling_factor))
        return x
