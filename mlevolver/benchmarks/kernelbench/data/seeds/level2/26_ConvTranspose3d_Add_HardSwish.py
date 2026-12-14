import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// Elementwise add of two tensors, one thread per element.
__global__ void add_kernel(const float* a, const float* b, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

// HardSwish, one thread per element.
__global__ void hardswish_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float v = x[idx];
        out[idx] = v * fminf(fmaxf(v + 3.0f, 0.0f), 6.0f) / 6.0f;
    }
}

// Elementwise multiply of two tensors, one thread per element.
__global__ void mul_kernel(const float* a, const float* b, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] * b[idx];
    }
}

torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b) {
    a = a.contiguous();
    b = b.contiguous();
    auto out = torch::zeros_like(a);
    int64_t size = a.numel();
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    add_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor hardswish_cuda(torch::Tensor x) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    hardswish_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor mul_cuda(torch::Tensor a, torch::Tensor b) {
    a = a.contiguous();
    b = b.contiguous();
    auto out = torch::zeros_like(a);
    int64_t size = a.numel();
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    mul_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}
"""

ops_cpp_source = """
torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b);
torch::Tensor hardswish_cuda(torch::Tensor x);
torch::Tensor mul_cuda(torch::Tensor a, torch::Tensor b);
"""

seed_ops = load_inline(
    name="seed_l2p26_ops",
    cpp_sources=ops_cpp_source,
    cuda_sources=ops_source,
    functions=["add_cuda", "hardswish_cuda", "mul_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.seed_ops = seed_ops

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        x = self.seed_ops.add_cuda(x, add_input)
        hs = self.seed_ops.hardswish_cuda(x)
        x = self.seed_ops.mul_cuda(x, hs)
        return x
