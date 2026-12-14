import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// Copy, one thread per element.
__global__ void copy_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx];
    }
}

// Add a per-channel bias, one thread per element.
__global__ void add_channel_bias_kernel(const float* x, const float* bias, float* out,
                                        int64_t size, int64_t channels, int64_t spatial) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int64_t c = (idx / spatial) % channels;
        out[idx] = x[idx] + bias[c];
    }
}

// Elementwise add of two tensors, one thread per element.
__global__ void add_kernel(const float* a, const float* b, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

// Elementwise multiply of two tensors, one thread per element.
__global__ void mul_kernel(const float* a, const float* b, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] * b[idx];
    }
}

torch::Tensor copy_cuda(torch::Tensor x) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    copy_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor add_channel_bias_cuda(torch::Tensor x, torch::Tensor bias) {
    x = x.contiguous();
    bias = bias.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    int64_t channels = x.size(1);
    int64_t spatial = x.size(2) * x.size(3) * x.size(4);
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    add_channel_bias_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), bias.data_ptr<float>(),
                                                        out.data_ptr<float>(), size, channels, spatial);
    return out;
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
torch::Tensor copy_cuda(torch::Tensor x);
torch::Tensor add_channel_bias_cuda(torch::Tensor x, torch::Tensor bias);
torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b);
torch::Tensor mul_cuda(torch::Tensor a, torch::Tensor b);
"""

seed_ops = load_inline(
    name="seed_l2p20_ops",
    cpp_sources=ops_cpp_source,
    cuda_sources=ops_source,
    functions=["copy_cuda", "add_channel_bias_cuda", "add_cuda", "mul_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.seed_ops = seed_ops

    def forward(self, x):
        x = self.conv_transpose(x)
        original_x = self.seed_ops.copy_cuda(x.detach())
        x = self.seed_ops.add_channel_bias_cuda(x, self.bias)
        x = self.seed_ops.add_cuda(x, original_x)
        x = self.seed_ops.mul_cuda(x, original_x)
        x = self.seed_ops.add_cuda(x, original_x)
        return x
