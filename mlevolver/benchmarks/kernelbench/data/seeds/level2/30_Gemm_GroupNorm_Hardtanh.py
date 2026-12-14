import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gn_ht_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// GroupNorm: one thread per row, looping over its groups; double accumulation.
__global__ void group_norm_kernel(const float* x, const float* gamma, const float* beta,
                                  float* out, int64_t rows, int64_t channels,
                                  int64_t groups, double eps) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    int64_t group_size = channels / groups;
    for (int64_t g = 0; g < groups; ++g) {
        int64_t start = r * channels + g * group_size;

        double sum = 0.0;
        for (int64_t i = 0; i < group_size; ++i) {
            sum += (double)x[start + i];
        }
        double mean = sum / (double)group_size;

        double sq = 0.0;
        for (int64_t i = 0; i < group_size; ++i) {
            double d = (double)x[start + i] - mean;
            sq += d * d;
        }
        double var = sq / (double)group_size;
        double rstd = 1.0 / sqrt(var + eps);

        for (int64_t i = 0; i < group_size; ++i) {
            int64_t c = g * group_size + i;
            double v = ((double)x[start + i] - mean) * rstd;
            out[start + i] = (float)v * gamma[c] + beta[c];
        }
    }
}

// Hardtanh: one thread per element.
__global__ void hardtanh_kernel(const float* x, float* out, int64_t size,
                                float min_val, float max_val) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fminf(fmaxf(x[idx], min_val), max_val);
    }
}

torch::Tensor group_norm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta,
                              int64_t groups, double eps) {
    x = x.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();
    auto out = torch::zeros_like(x);
    int64_t rows = x.size(0);
    int64_t channels = x.size(1);
    const int block_size = 256;
    const int64_t num_blocks = (rows + block_size - 1) / block_size;
    group_norm_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(),
        out.data_ptr<float>(), rows, channels, groups, eps);
    return out;
}

torch::Tensor hardtanh_cuda(torch::Tensor x, double min_val, double max_val) {
    x = x.contiguous();
    auto size = x.numel();
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    hardtanh_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), size, (float)min_val, (float)max_val);
    return out;
}
"""

gn_ht_cpp_source = """
torch::Tensor group_norm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int64_t groups, double eps);
torch::Tensor hardtanh_cuda(torch::Tensor x, double min_val, double max_val);
"""

gn_ht_op = load_inline(
    name="seed_l2p30_gn_hardtanh",
    cpp_sources=gn_ht_cpp_source,
    cuda_sources=gn_ht_source,
    functions=["group_norm_cuda", "hardtanh_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, hardtanh_min, hardtanh_max):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.num_groups = num_groups
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max
        self.gn_ht_op = gn_ht_op

    def forward(self, x):
        x = self.gemm(x)
        x = self.gn_ht_op.group_norm_cuda(x, self.group_norm.weight, self.group_norm.bias,
                                          self.num_groups, self.group_norm.eps)
        x = self.gn_ht_op.hardtanh_cuda(x, self.hardtanh_min, self.hardtanh_max)
        return x
