import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread per element: multiply by a per-channel value.
__global__ void channel_mul_kernel(const float* x, const float* w, float* out,
                                   int64_t size, int64_t channels, int64_t volume) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int64_t c = (idx / volume) % channels;
        out[idx] = x[idx] * w[c];
    }
}

// One thread per element: tanh.
__global__ void tanh_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = tanhf(x[idx]);
    }
}

// One thread per element: sigmoid.
__global__ void sigmoid_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = 1.0f / (1.0f + expf(-x[idx]));
    }
}

torch::Tensor channel_mul_cuda(torch::Tensor x, torch::Tensor w) {
    x = x.contiguous();
    w = w.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    int64_t channels = x.size(1);
    int64_t volume = x.size(2) * x.size(3) * x.size(4);
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    channel_mul_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(),
                                                   size, channels, volume);
    return out;
}

torch::Tensor tanh_cuda(torch::Tensor x) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    tanh_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor sigmoid_cuda(torch::Tensor x) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    sigmoid_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}
"""

ops_cpp_source = """
torch::Tensor channel_mul_cuda(torch::Tensor x, torch::Tensor w);
torch::Tensor tanh_cuda(torch::Tensor x);
torch::Tensor sigmoid_cuda(torch::Tensor x);
"""

seed_ops = load_inline(
    name="seed_l2p48_ops",
    cpp_sources=ops_cpp_source,
    cuda_sources=ops_source,
    functions=["channel_mul_cuda", "tanh_cuda", "sigmoid_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = nn.Parameter(torch.randn(bias_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv(x)
        x = seed_ops.channel_mul_cuda(x, self.scaling_factor)
        x = seed_ops.tanh_cuda(x)
        x = seed_ops.channel_mul_cuda(x, self.bias)
        x = seed_ops.sigmoid_cuda(x)
        return x
