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

// One thread per (n, c): sequential mean and variance over the volume.
__global__ void instance_stats_kernel(const float* x, float* mean, float* invstd,
                                      int64_t nc, int64_t volume, double eps) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nc) {
        const float* base = x + idx * volume;
        double s = 0.0;
        double q = 0.0;
        for (int64_t i = 0; i < volume; i++) {
            double v = (double)base[i];
            s += v;
            q += v * v;
        }
        double m = s / (double)volume;
        double var = q / (double)volume - m * m;
        if (var < 0.0) {
            var = 0.0;
        }
        mean[idx] = (float)m;
        invstd[idx] = (float)(1.0 / sqrt(var + eps));
    }
}

// One thread per element: normalize with the per-instance statistics.
__global__ void instance_apply_kernel(const float* x, const float* mean, const float* invstd, float* out,
                                      int64_t size, int64_t volume) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int64_t p = idx / volume;
        out[idx] = (x[idx] - mean[p]) * invstd[p];
    }
}

// One thread per element: clamp to [lo, hi].
__global__ void clamp_kernel(const float* x, float* out, float lo, float hi, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fminf(fmaxf(x[idx], lo), hi);
    }
}

// One thread per output element: max over the channel dimension.
__global__ void channel_max_kernel(const float* x, float* out, int64_t n, int64_t channels, int64_t volume) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * volume) {
        int64_t b = idx / volume;
        int64_t v = idx % volume;
        float m = x[(b * channels) * volume + v];
        for (int64_t c = 1; c < channels; c++) {
            float t = x[(b * channels + c) * volume + v];
            if (t > m || isnan(t)) {
                m = t;
            }
        }
        out[idx] = m;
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

torch::Tensor instance_norm_cuda(torch::Tensor x, double eps) {
    x = x.contiguous();
    int64_t nc = x.size(0) * x.size(1);
    int64_t volume = x.size(2) * x.size(3) * x.size(4);
    int64_t size = x.numel();
    auto mean = torch::zeros({nc}, x.options());
    auto invstd = torch::zeros({nc}, x.options());
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    int64_t blocks_nc = (nc + block_size - 1) / block_size;
    instance_stats_kernel<<<blocks_nc, block_size>>>(x.data_ptr<float>(), mean.data_ptr<float>(), invstd.data_ptr<float>(),
                                                     nc, volume, eps);
    int64_t blocks_all = (size + block_size - 1) / block_size;
    instance_apply_kernel<<<blocks_all, block_size>>>(x.data_ptr<float>(), mean.data_ptr<float>(), invstd.data_ptr<float>(),
                                                      out.data_ptr<float>(), size, volume);
    return out;
}

torch::Tensor clamp_cuda(torch::Tensor x, double lo, double hi) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    clamp_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), (float)lo, (float)hi, size);
    return out;
}

torch::Tensor channel_max_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t n = x.size(0);
    int64_t channels = x.size(1);
    int64_t volume = x.size(2) * x.size(3) * x.size(4);
    auto out = torch::zeros({n, x.size(2), x.size(3), x.size(4)}, x.options());
    const int block_size = 256;
    int64_t num_blocks = (n * volume + block_size - 1) / block_size;
    channel_max_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), n, channels, volume);
    return out;
}
"""

ops_cpp_source = """
torch::Tensor channel_mul_cuda(torch::Tensor x, torch::Tensor w);
torch::Tensor instance_norm_cuda(torch::Tensor x, double eps);
torch::Tensor clamp_cuda(torch::Tensor x, double lo, double hi);
torch::Tensor channel_max_cuda(torch::Tensor x);
"""

seed_ops = load_inline(
    name="seed_l2p79_ops",
    cpp_sources=ops_cpp_source,
    cuda_sources=ops_source,
    functions=["channel_mul_cuda", "instance_norm_cuda", "clamp_cuda", "channel_max_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.eps = 1e-5
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        x = self.conv(x)
        x = seed_ops.channel_mul_cuda(x, self.multiplier)
        x = seed_ops.instance_norm_cuda(x, self.eps)
        x = seed_ops.clamp_cuda(x, float(self.clamp_min), float(self.clamp_max))
        x = seed_ops.channel_mul_cuda(x, self.multiplier)
        x = seed_ops.channel_max_cuda(x)
        return x
