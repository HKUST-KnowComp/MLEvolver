import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread per (n, c): sequential sum and sum of squares over the plane.
__global__ void bn_partial_kernel(const float* x, double* psum, double* psq, int64_t nc, int64_t plane) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nc) {
        const float* base = x + idx * plane;
        double s = 0.0;
        double q = 0.0;
        for (int64_t i = 0; i < plane; i++) {
            double v = (double)base[i];
            s += v;
            q += v * v;
        }
        psum[idx] = s;
        psq[idx] = q;
    }
}

// One thread per channel: combine the per-sample partials into mean and 1/std.
__global__ void bn_stats_kernel(const double* psum, const double* psq, float* mean, float* invstd,
                                int64_t n, int64_t channels, int64_t plane, double eps) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c < channels) {
        double s = 0.0;
        double q = 0.0;
        for (int64_t i = 0; i < n; i++) {
            s += psum[i * channels + c];
            q += psq[i * channels + c];
        }
        double count = (double)(n * plane);
        double m = s / count;
        double var = q / count - m * m;
        if (var < 0.0) {
            var = 0.0;
        }
        mean[c] = (float)m;
        invstd[c] = (float)(1.0 / sqrt(var + eps));
    }
}

// One thread per element: normalize with batch statistics and apply the affine transform.
__global__ void bn_apply_kernel(const float* x, const float* mean, const float* invstd,
                                const float* gamma, const float* beta, float* out,
                                int64_t size, int64_t channels, int64_t plane) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int64_t c = (idx / plane) % channels;
        out[idx] = (x[idx] - mean[c]) * invstd[c] * gamma[c] + beta[c];
    }
}

// One thread per element: multiply by a scalar.
__global__ void scale_kernel(const float* x, float* out, float factor, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] * factor;
    }
}

torch::Tensor batch_norm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, double eps) {
    x = x.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();
    int64_t n = x.size(0);
    int64_t channels = x.size(1);
    int64_t plane = x.size(2) * x.size(3);
    int64_t size = x.numel();
    auto dopts = x.options().dtype(torch::kFloat64);
    auto psum = torch::zeros({n, channels}, dopts);
    auto psq = torch::zeros({n, channels}, dopts);
    auto mean = torch::zeros({channels}, x.options());
    auto invstd = torch::zeros({channels}, x.options());
    auto out = torch::zeros_like(x);
    const int block_size = 256;

    int64_t blocks_nc = (n * channels + block_size - 1) / block_size;
    bn_partial_kernel<<<blocks_nc, block_size>>>(x.data_ptr<float>(), psum.data_ptr<double>(), psq.data_ptr<double>(),
                                                 n * channels, plane);

    int64_t blocks_c = (channels + block_size - 1) / block_size;
    bn_stats_kernel<<<blocks_c, block_size>>>(psum.data_ptr<double>(), psq.data_ptr<double>(),
                                              mean.data_ptr<float>(), invstd.data_ptr<float>(),
                                              n, channels, plane, eps);

    int64_t blocks_all = (size + block_size - 1) / block_size;
    bn_apply_kernel<<<blocks_all, block_size>>>(x.data_ptr<float>(), mean.data_ptr<float>(), invstd.data_ptr<float>(),
                                                gamma.data_ptr<float>(), beta.data_ptr<float>(), out.data_ptr<float>(),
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
torch::Tensor batch_norm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, double eps);
torch::Tensor scale_cuda(torch::Tensor x, double factor);
"""

seed_ops = load_inline(
    name="seed_l2p73_ops",
    cpp_sources=ops_cpp_source,
    cuda_sources=ops_source,
    functions=["batch_norm_cuda", "scale_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv(x)
        x = seed_ops.batch_norm_cuda(x, self.bn.weight, self.bn.bias, float(self.bn.eps))
        x = seed_ops.scale_cuda(x, float(self.scaling_factor))
        return x
