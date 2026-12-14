import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// Multiply by a scalar, one thread per element.
__global__ void mul_scalar_kernel(const float* x, float* out, int64_t size, float value) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] * value;
    }
}

// Batch statistics, one thread per channel with sequential loops (mean, then biased variance).
__global__ void channel_stats_kernel(const float* x, float* mean_out, float* var_out,
                                     int64_t n, int64_t channels, int64_t spatial) {
    int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c < channels) {
        double sum = 0.0;
        for (int64_t b = 0; b < n; b++) {
            const float* p = x + (b * channels + c) * spatial;
            for (int64_t t = 0; t < spatial; t++) {
                sum += (double)p[t];
            }
        }
        double count = (double)(n * spatial);
        double mean = sum / count;
        double sq = 0.0;
        for (int64_t b = 0; b < n; b++) {
            const float* p = x + (b * channels + c) * spatial;
            for (int64_t t = 0; t < spatial; t++) {
                double d = (double)p[t] - mean;
                sq += d * d;
            }
        }
        mean_out[c] = (float)mean;
        var_out[c] = (float)(sq / count);
    }
}

// Normalize with batch statistics and apply the affine transform, one thread per element.
__global__ void batchnorm_apply_kernel(const float* x, const float* mean, const float* var,
                                       const float* weight, const float* bias, float* out,
                                       int64_t size, int64_t channels, int64_t spatial, float eps) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int64_t c = (idx / spatial) % channels;
        float invstd = 1.0f / sqrtf(var[c] + eps);
        out[idx] = (x[idx] - mean[c]) * invstd * weight[c] + bias[c];
    }
}

// Global average pool, one thread per (n, c) with a sequential loop.
__global__ void global_avg_kernel(const float* x, float* out, int64_t nc, int64_t spatial) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nc) {
        float acc = 0.0f;
        for (int64_t t = 0; t < spatial; t++) {
            acc += x[idx * spatial + t];
        }
        out[idx] = acc / (float)spatial;
    }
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

torch::Tensor batchnorm_train_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, double eps) {
    x = x.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();
    int64_t n = x.size(0);
    int64_t channels = x.size(1);
    int64_t spatial = x.numel() / (n * channels);
    auto mean = torch::zeros({channels}, x.options());
    auto var = torch::zeros({channels}, x.options());
    const int block_size = 256;
    const int64_t stat_blocks = (channels + block_size - 1) / block_size;
    channel_stats_kernel<<<stat_blocks, block_size>>>(x.data_ptr<float>(), mean.data_ptr<float>(),
                                                      var.data_ptr<float>(), n, channels, spatial);
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    batchnorm_apply_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), mean.data_ptr<float>(),
                                                       var.data_ptr<float>(), weight.data_ptr<float>(),
                                                       bias.data_ptr<float>(), out.data_ptr<float>(),
                                                       size, channels, spatial, (float)eps);
    return out;
}

torch::Tensor global_avg_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t n = x.size(0);
    int64_t channels = x.size(1);
    int64_t spatial = x.numel() / (n * channels);
    auto out = torch::zeros({n, channels, 1, 1, 1}, x.options());
    const int block_size = 256;
    const int64_t num_blocks = (n * channels + block_size - 1) / block_size;
    global_avg_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), n * channels, spatial);
    return out;
}
"""

ops_cpp_source = """
torch::Tensor mul_scalar_cuda(torch::Tensor x, double value);
torch::Tensor batchnorm_train_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, double eps);
torch::Tensor global_avg_cuda(torch::Tensor x);
"""

seed_ops = load_inline(
    name="seed_l2p77_ops",
    cpp_sources=ops_cpp_source,
    cuda_sources=ops_source,
    functions=["mul_scalar_cuda", "batchnorm_train_cuda", "global_avg_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum)
        self.seed_ops = seed_ops

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.seed_ops.mul_scalar_cuda(x, float(self.scale_factor))
        x = self.seed_ops.batchnorm_train_cuda(x, self.batch_norm.weight, self.batch_norm.bias, float(self.batch_norm.eps))
        x = self.seed_ops.global_avg_cuda(x)
        return x
