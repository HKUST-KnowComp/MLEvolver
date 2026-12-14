import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// GroupNorm on a (rows, channels) tensor: one thread per row, looping over
// its groups with a sequential mean and variance for each group.
__global__ void group_norm_kernel(const float* x, const float* gamma, const float* beta,
                                  float* out, int64_t rows, int64_t channels,
                                  int64_t groups, float eps) {
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int64_t cpg = channels / groups;
    for (int64_t g = 0; g < groups; ++g) {
        const float* src = x + row * channels + g * cpg;
        float* dst = out + row * channels + g * cpg;
        float sum = 0.0f;
        for (int64_t c = 0; c < cpg; ++c) {
            sum += src[c];
        }
        float mean = sum / (float)cpg;
        float sq = 0.0f;
        for (int64_t c = 0; c < cpg; ++c) {
            float d = src[c] - mean;
            sq += d * d;
        }
        float var = sq / (float)cpg;
        float inv_std = 1.0f / sqrtf(var + eps);
        for (int64_t c = 0; c < cpg; ++c) {
            int64_t ch = g * cpg + c;
            dst[c] = (src[c] - mean) * inv_std * gamma[ch] + beta[ch];
        }
    }
}

// Elementwise kernels: one thread per element.
__global__ void sigmoid_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = 1.0f / (1.0f + expf(-x[idx]));
    }
}

__global__ void mul_kernel(const float* a, const float* b, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] * b[idx];
    }
}

// out[r, c] = x[r, c] * w[c]
__global__ void mul_channel_kernel(const float* x, const float* w, float* out,
                                   int64_t size, int64_t channels) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] * w[idx % channels];
    }
}

static int64_t blocks_for(int64_t size) {
    return (size + 255) / 256;
}

torch::Tensor group_norm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta,
                              int64_t groups, double eps) {
    x = x.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();
    int64_t rows = x.size(0);
    int64_t channels = x.size(1);
    auto out = torch::zeros_like(x);
    group_norm_kernel<<<blocks_for(rows), 256>>>(
        x.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(),
        out.data_ptr<float>(), rows, channels, groups, (float)eps);
    return out;
}

torch::Tensor sigmoid_cuda(torch::Tensor x) {
    x = x.contiguous();
    auto size = x.numel();
    auto out = torch::zeros_like(x);
    sigmoid_kernel<<<blocks_for(size), 256>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor mul_cuda(torch::Tensor a, torch::Tensor b) {
    a = a.contiguous();
    b = b.contiguous();
    auto size = a.numel();
    auto out = torch::zeros_like(a);
    mul_kernel<<<blocks_for(size), 256>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor mul_channel_cuda(torch::Tensor x, torch::Tensor w) {
    x = x.contiguous();
    w = w.contiguous();
    auto size = x.numel();
    int64_t channels = x.size(1);
    auto out = torch::zeros_like(x);
    mul_channel_kernel<<<blocks_for(size), 256>>>(x.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(), size, channels);
    return out;
}
"""

ops_cpp_source = """
torch::Tensor group_norm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int64_t groups, double eps);
torch::Tensor sigmoid_cuda(torch::Tensor x);
torch::Tensor mul_cuda(torch::Tensor a, torch::Tensor b);
torch::Tensor mul_channel_cuda(torch::Tensor x, torch::Tensor w);
"""

seed_ops = load_inline(
    name="seed_l2p88_ops",
    cpp_sources=ops_cpp_source,
    cuda_sources=ops_source,
    functions=["group_norm_cuda", "sigmoid_cuda", "mul_cuda", "mul_channel_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape))
        self.ops = seed_ops

    def forward(self, x):
        x = self.gemm(x)
        gn = self.group_norm
        x = self.ops.group_norm_cuda(x, gn.weight, gn.bias, gn.num_groups, gn.eps)
        s = self.ops.sigmoid_cuda(x)
        x = self.ops.mul_cuda(x, s)
        x = self.ops.mul_channel_cuda(x, self.multiply_weight)
        s = self.ops.sigmoid_cuda(x)
        x = self.ops.mul_cuda(x, s)
        return x
