import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

regnet_source = """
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

// MaxPool2d (no padding): one thread per output element, loop over the window.
__global__ void maxpool2d_kernel(const float* x, float* out,
                                 int64_t n, int64_t c, int64_t h, int64_t w,
                                 int64_t oh, int64_t ow,
                                 int64_t k, int64_t stride, int64_t total) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int64_t ox = idx % ow;
    int64_t oy = (idx / ow) % oh;
    int64_t ch = (idx / (ow * oh)) % c;
    int64_t b = idx / (ow * oh * c);
    float best = -INFINITY;
    for (int64_t ky = 0; ky < k; ky++) {
        int64_t iy = oy * stride + ky;
        for (int64_t kx = 0; kx < k; kx++) {
            int64_t ix = ox * stride + kx;
            float v = x[((b * c + ch) * h + iy) * w + ix];
            if (v > best) best = v;
        }
    }
    out[idx] = best;
}

// Spatial mean: one thread per (n, c), sequential double accumulation over H*W.
__global__ void spatial_mean_kernel(const float* x, float* out, int64_t nc, int64_t hw) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc) return;
    double s = 0.0;
    for (int64_t i = 0; i < hw; i++) {
        s += (double)x[idx * hw + i];
    }
    out[idx] = (float)(s / (double)hw);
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

torch::Tensor maxpool2d_cuda(torch::Tensor x, int64_t k, int64_t stride) {
    x = x.contiguous();
    int64_t n = x.size(0), c = x.size(1), h = x.size(2), w = x.size(3);
    int64_t oh = (h - k) / stride + 1;
    int64_t ow = (w - k) / stride + 1;
    auto out = torch::zeros({n, c, oh, ow}, x.options());
    int64_t total = n * c * oh * ow;
    const int block_size = 256;
    int64_t num_blocks = (total + block_size - 1) / block_size;
    maxpool2d_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(),
                                                 n, c, h, w, oh, ow, k, stride, total);
    return out;
}

torch::Tensor spatial_mean_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t n = x.size(0), c = x.size(1), hw = x.size(2) * x.size(3);
    auto out = torch::zeros({n, c}, x.options());
    const int block_size = 256;
    int64_t num_blocks = (n * c + block_size - 1) / block_size;
    spatial_mean_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), n * c, hw);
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

regnet_cpp_source = """
torch::Tensor relu_cuda(torch::Tensor x);
torch::Tensor maxpool2d_cuda(torch::Tensor x, int64_t k, int64_t stride);
torch::Tensor spatial_mean_cuda(torch::Tensor x);
torch::Tensor batchnorm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, double eps);
"""

regnet_ops = load_inline(
    name="seed_l3p27_regnet_ops",
    cpp_sources=regnet_cpp_source,
    cuda_sources=regnet_source,
    functions=["relu_cuda", "maxpool2d_cuda", "spatial_mean_cuda", "batchnorm_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, input_channels, stages, block_widths, output_classes):
        super(ModelNew, self).__init__()
        self.stages = stages
        self.block_widths = block_widths

        convs_a, bns_a, convs_b, bns_b = [], [], [], []
        cur = input_channels
        for i in range(stages):
            w_out = block_widths[i]
            convs_a.append(nn.Conv2d(cur, w_out, kernel_size=3, padding=1))
            bns_a.append(nn.BatchNorm2d(w_out))
            convs_b.append(nn.Conv2d(w_out, w_out, kernel_size=3, padding=1))
            bns_b.append(nn.BatchNorm2d(w_out))
            cur = w_out
        self.convs_a = nn.ModuleList(convs_a)
        self.bns_a = nn.ModuleList(bns_a)
        self.convs_b = nn.ModuleList(convs_b)
        self.bns_b = nn.ModuleList(bns_b)

        self.fc = nn.Linear(block_widths[-1], output_classes)

    def forward(self, x):
        ops = regnet_ops
        for i in range(self.stages):
            bn = self.bns_a[i]
            x = ops.batchnorm_cuda(self.convs_a[i](x), bn.weight, bn.bias, bn.eps)
            x = ops.relu_cuda(x)
            bn = self.bns_b[i]
            x = ops.batchnorm_cuda(self.convs_b[i](x), bn.weight, bn.bias, bn.eps)
            x = ops.relu_cuda(x)
            x = ops.maxpool2d_cuda(x, 2, 2)
        x = ops.spatial_mean_cuda(x)
        x = self.fc(x)
        return x
