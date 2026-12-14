import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// Mish, one thread per element: x * tanh(softplus(x)).
__global__ void mish_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float v = x[idx];
        float sp = (v > 20.0f) ? v : log1pf(expf(v));
        out[idx] = v * tanhf(sp);
    }
}

// Add a scalar, one thread per element.
__global__ void add_scalar_kernel(const float* x, float* out, int64_t size, float value) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] + value;
    }
}

// Hardtanh, one thread per element.
__global__ void hardtanh_kernel(const float* x, float* out, int64_t size, float lo, float hi) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fminf(fmaxf(x[idx], lo), hi);
    }
}

// Multiply by a scalar, one thread per element.
__global__ void mul_scalar_kernel(const float* x, float* out, int64_t size, float value) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] * value;
    }
}

torch::Tensor mish_cuda(torch::Tensor x) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    mish_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor add_scalar_cuda(torch::Tensor x, double value) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    add_scalar_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size, (float)value);
    return out;
}

torch::Tensor hardtanh_cuda(torch::Tensor x, double lo, double hi) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    hardtanh_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size,
                                                (float)lo, (float)hi);
    return out;
}

torch::Tensor mul_scalar_cuda(torch::Tensor x, double value) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    mul_scalar_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size, (float)value);
    return out;
}
"""

ops_cpp_source = """
torch::Tensor mish_cuda(torch::Tensor x);
torch::Tensor add_scalar_cuda(torch::Tensor x, double value);
torch::Tensor hardtanh_cuda(torch::Tensor x, double lo, double hi);
torch::Tensor mul_scalar_cuda(torch::Tensor x, double value);
"""

seed_ops = load_inline(
    name="seed_l2p16_ops",
    cpp_sources=ops_cpp_source,
    cuda_sources=ops_source,
    functions=["mish_cuda", "add_scalar_cuda", "hardtanh_cuda", "mul_scalar_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.add_value = add_value
        self.scale = scale
        self.seed_ops = seed_ops

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.seed_ops.mish_cuda(x)
        x = self.seed_ops.add_scalar_cuda(x, float(self.add_value))
        x = self.seed_ops.hardtanh_cuda(x, -1.0, 1.0)
        x = self.seed_ops.mul_scalar_cuda(x, float(self.scale))
        return x
