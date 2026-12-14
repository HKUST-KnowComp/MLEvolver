import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

shufflenet_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// ReLU: one thread per element.
__global__ void relu_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fmaxf(x[idx], 0.0f);
    }
}

// Channel shuffle: one thread per output element.
// Output channel co = j * groups + i reads input channel ci = i * cpg + j.
__global__ void channel_shuffle_kernel(const float* x, float* out,
                                       int64_t c, int64_t hw, int64_t groups,
                                       int64_t cpg, int64_t total) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int64_t p = idx % hw;
    int64_t co = (idx / hw) % c;
    int64_t b = idx / (hw * c);
    int64_t j = co / groups;
    int64_t i = co % groups;
    int64_t ci = i * cpg + j;
    out[idx] = x[(b * c + ci) * hw + p];
}

// Elementwise add: one thread per element.
__global__ void add_kernel(const float* a, const float* b, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

// BatchNorm (training mode) statistics in double:
// row kernels use one thread per (n, c, h) row and loop over W;
// channel kernels use one thread per channel and loop over that channel's N*H row results.
__global__ void bn_row_sum_kernel(const float* x, double* row_out,
                                  int64_t rows, int64_t w) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    double s = 0.0;
    for (int64_t i = 0; i < w; i++) {
        s += (double)x[r * w + i];
    }
    row_out[r] = s;
}

__global__ void bn_row_sqdev_kernel(const float* x, const double* mean, double* row_out,
                                    int64_t rows, int64_t c, int64_t h, int64_t w) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    int64_t ch = (r / h) % c;
    double m = mean[ch];
    double s = 0.0;
    for (int64_t i = 0; i < w; i++) {
        double d = (double)x[r * w + i] - m;
        s += d * d;
    }
    row_out[r] = s;
}

__global__ void bn_channel_mean_kernel(const double* row_sums, double* mean,
                                       int64_t n, int64_t c, int64_t h, int64_t w) {
    int64_t ch = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c) return;
    double s = 0.0;
    for (int64_t b = 0; b < n; b++) {
        for (int64_t y = 0; y < h; y++) {
            s += row_sums[(b * c + ch) * h + y];
        }
    }
    mean[ch] = s / (double)(n * h * w);
}

__global__ void bn_channel_invstd_kernel(const double* row_sq, double* invstd,
                                         int64_t n, int64_t c, int64_t h, int64_t w, double eps) {
    int64_t ch = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c) return;
    double s = 0.0;
    for (int64_t b = 0; b < n; b++) {
        for (int64_t y = 0; y < h; y++) {
            s += row_sq[(b * c + ch) * h + y];
        }
    }
    double var = s / (double)(n * h * w);
    invstd[ch] = 1.0 / sqrt(var + eps);
}

// BatchNorm apply: one thread per element.
__global__ void bn_apply_kernel(const float* x, const double* mean, const double* invstd,
                                const float* weight, const float* bias, float* out,
                                int64_t c, int64_t hw, int64_t total) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int64_t ch = (idx / hw) % c;
    float m = (float)mean[ch];
    float inv = (float)invstd[ch];
    out[idx] = (x[idx] - m) * inv * weight[ch] + bias[ch];
}

torch::Tensor relu_cuda(torch::Tensor x) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    relu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor channel_shuffle_cuda(torch::Tensor x, int64_t groups) {
    x = x.contiguous();
    int64_t c = x.size(1);
    int64_t hw = x.size(2) * x.size(3);
    auto out = torch::zeros_like(x);
    int64_t total = x.numel();
    const int block_size = 256;
    int64_t num_blocks = (total + block_size - 1) / block_size;
    channel_shuffle_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(),
                                                       c, hw, groups, c / groups, total);
    return out;
}

torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b) {
    a = a.contiguous();
    b = b.contiguous();
    auto out = torch::zeros_like(a);
    int64_t size = a.numel();
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    add_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor batchnorm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, double eps) {
    x = x.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();
    int64_t n = x.size(0), c = x.size(1), h = x.size(2), w = x.size(3);
    int64_t rows = n * c * h;
    auto dopts = x.options().dtype(torch::kFloat64);
    auto row_buf = torch::zeros({rows}, dopts);
    auto mean = torch::zeros({c}, dopts);
    auto invstd = torch::zeros({c}, dopts);
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    int64_t row_blocks = (rows + block_size - 1) / block_size;
    int64_t ch_blocks = (c + block_size - 1) / block_size;
    bn_row_sum_kernel<<<row_blocks, block_size>>>(x.data_ptr<float>(), row_buf.data_ptr<double>(), rows, w);
    bn_channel_mean_kernel<<<ch_blocks, block_size>>>(row_buf.data_ptr<double>(), mean.data_ptr<double>(), n, c, h, w);
    bn_row_sqdev_kernel<<<row_blocks, block_size>>>(x.data_ptr<float>(), mean.data_ptr<double>(),
                                                    row_buf.data_ptr<double>(), rows, c, h, w);
    bn_channel_invstd_kernel<<<ch_blocks, block_size>>>(row_buf.data_ptr<double>(), invstd.data_ptr<double>(),
                                                        n, c, h, w, eps);
    int64_t total = x.numel();
    int64_t num_blocks = (total + block_size - 1) / block_size;
    bn_apply_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), mean.data_ptr<double>(),
                                                invstd.data_ptr<double>(), weight.data_ptr<float>(),
                                                bias.data_ptr<float>(), out.data_ptr<float>(), c, h * w, total);
    return out;
}
"""

shufflenet_cpp_source = """
torch::Tensor relu_cuda(torch::Tensor x);
torch::Tensor channel_shuffle_cuda(torch::Tensor x, int64_t groups);
torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b);
torch::Tensor batchnorm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, double eps);
"""

shufflenet_ops = load_inline(
    name="seed_l3p25_shufflenet_ops",
    cpp_sources=shufflenet_cpp_source,
    cuda_sources=shufflenet_source,
    functions=["relu_cuda", "channel_shuffle_cuda", "add_cuda", "batchnorm_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, groups=3):
        super(ModelNew, self).__init__()
        assert out_channels % 4 == 0
        mid_channels = out_channels // 4
        self.groups = groups

        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, groups=groups, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)

        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=1, groups=mid_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)

        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0, groups=groups, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.has_proj = in_channels != out_channels
        if in_channels == out_channels:
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def _bn(self, t, bn):
        return shufflenet_ops.batchnorm_cuda(t, bn.weight, bn.bias, bn.eps)

    def forward(self, x):
        ops = shufflenet_ops
        out = ops.relu_cuda(self._bn(self.conv1(x), self.bn1))
        out = self._bn(self.conv2(out), self.bn2)
        out = ops.channel_shuffle_cuda(out, self.groups)
        out = ops.relu_cuda(self._bn(self.conv3(out), self.bn3))
        if self.has_proj:
            short = self._bn(self.shortcut[0](x), self.shortcut[1])
        else:
            short = x
        out = ops.add_cuda(out, short)
        return out
