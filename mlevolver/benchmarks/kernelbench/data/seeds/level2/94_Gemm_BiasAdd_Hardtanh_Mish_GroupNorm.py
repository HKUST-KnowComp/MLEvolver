import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// Elementwise kernels: one thread per element.
// out[r, c] = x[r, c] + b[c]
__global__ void add_channel_kernel(const float* x, const float* b, float* out,
                                   int64_t size, int64_t channels) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] + b[idx % channels];
    }
}

__global__ void hardtanh_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fminf(fmaxf(x[idx], -1.0f), 1.0f);
    }
}

// mish(x) = x * tanh(softplus(x)), softplus with threshold 20.
__global__ void mish_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float v = x[idx];
        float sp = v > 20.0f ? v : log1pf(expf(v));
        out[idx] = v * tanhf(sp);
    }
}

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

static int64_t blocks_for(int64_t size) {
    return (size + 255) / 256;
}

torch::Tensor add_channel_cuda(torch::Tensor x, torch::Tensor b) {
    x = x.contiguous();
    b = b.contiguous();
    auto size = x.numel();
    int64_t channels = x.size(1);
    auto out = torch::zeros_like(x);
    add_channel_kernel<<<blocks_for(size), 256>>>(x.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size, channels);
    return out;
}

torch::Tensor hardtanh_cuda(torch::Tensor x) {
    x = x.contiguous();
    auto size = x.numel();
    auto out = torch::zeros_like(x);
    hardtanh_kernel<<<blocks_for(size), 256>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor mish_cuda(torch::Tensor x) {
    x = x.contiguous();
    auto size = x.numel();
    auto out = torch::zeros_like(x);
    mish_kernel<<<blocks_for(size), 256>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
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
"""

ops_cpp_source = """
torch::Tensor add_channel_cuda(torch::Tensor x, torch::Tensor b);
torch::Tensor hardtanh_cuda(torch::Tensor x);
torch::Tensor mish_cuda(torch::Tensor x);
torch::Tensor group_norm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int64_t groups, double eps);
"""

seed_ops = load_inline(
    name="seed_l2p94_ops",
    cpp_sources=ops_cpp_source,
    cuda_sources=ops_source,
    functions=["add_channel_cuda", "hardtanh_cuda", "mish_cuda", "group_norm_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape, num_groups):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.hardtanh = nn.Hardtanh()
        self.mish = nn.Mish()
        self.groupnorm = nn.GroupNorm(num_groups=num_groups, num_channels=out_features)
        self.ops = seed_ops

    def forward(self, x):
        x = self.gemm(x)
        x = self.ops.add_channel_cuda(x, self.bias)
        x = self.ops.hardtanh_cuda(x)
        x = self.ops.mish_cuda(x)
        gn = self.groupnorm
        x = self.ops.group_norm_cuda(x, gn.weight, gn.bias, gn.num_groups, gn.eps)
        return x
