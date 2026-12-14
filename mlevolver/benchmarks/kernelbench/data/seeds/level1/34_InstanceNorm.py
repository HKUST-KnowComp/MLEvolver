import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

instance_norm_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread per (n, c) plane: sequential mean, then sequential variance.
__global__ void instance_stats_kernel(const float* x, float* mean, float* rstd,
                                      int64_t planes, int64_t plane_size, double eps) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p < planes) {
        const float* src = x + p * plane_size;
        double sum = 0.0;
        for (int64_t i = 0; i < plane_size; i++) {
            sum += (double)src[i];
        }
        double m = sum / (double)plane_size;
        double sq = 0.0;
        for (int64_t i = 0; i < plane_size; i++) {
            double d = (double)src[i] - m;
            sq += d * d;
        }
        double var = sq / (double)plane_size;
        mean[p] = (float)m;
        rstd[p] = (float)(1.0 / sqrt(var + eps));
    }
}

// One thread per element.
__global__ void instance_apply_kernel(const float* x, const float* mean, const float* rstd,
                                      float* out, int64_t size, int64_t plane_size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int64_t p = idx / plane_size;
        out[idx] = (x[idx] - mean[p]) * rstd[p];
    }
}

torch::Tensor instance_norm_cuda(torch::Tensor x, double eps) {
    x = x.contiguous();
    int64_t n = x.size(0);
    int64_t c = x.size(1);
    int64_t planes = n * c;
    int64_t plane_size = x.numel() / planes;
    int64_t size = x.numel();

    auto mean = torch::zeros({planes}, x.options());
    auto rstd = torch::zeros({planes}, x.options());
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    int64_t stat_blocks = (planes + block_size - 1) / block_size;
    instance_stats_kernel<<<stat_blocks, block_size>>>(
        x.data_ptr<float>(), mean.data_ptr<float>(), rstd.data_ptr<float>(),
        planes, plane_size, eps);

    int64_t num_blocks = (size + block_size - 1) / block_size;
    instance_apply_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), mean.data_ptr<float>(), rstd.data_ptr<float>(),
        out.data_ptr<float>(), size, plane_size);

    return out;
}
"""

instance_norm_cpp_source = "torch::Tensor instance_norm_cuda(torch::Tensor x, double eps);"

instance_norm_op = load_inline(
    name="seed_l1p34_instance_norm",
    cpp_sources=instance_norm_cpp_source,
    cuda_sources=instance_norm_source,
    functions=["instance_norm_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = 1e-5
        self.instance_norm_op = instance_norm_op

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.instance_norm_op.instance_norm_cuda(x, self.eps)
