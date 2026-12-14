import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

resnet_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// Direct conv2d, no bias: one thread per output element (n, oc, oh, ow), loops over the input
// channels and the KHxKW window with bounds checks for the zero padding.
__global__ void conv2d_kernel(const float* x, const float* w, float* out,
                              int64_t n, int64_t cin, int64_t h, int64_t wd,
                              int64_t cout, int64_t kh, int64_t kw, int64_t stride, int64_t pad,
                              int64_t oh, int64_t ow) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * cout * oh * ow) return;
    int64_t ox = idx % ow;
    int64_t oy = (idx / ow) % oh;
    int64_t oc = (idx / (ow * oh)) % cout;
    int64_t b = idx / (ow * oh * cout);
    float acc = 0.0f;
    for (int64_t ic = 0; ic < cin; ic++) {
        for (int64_t ky = 0; ky < kh; ky++) {
            int64_t iy = oy * stride - pad + ky;
            if (iy < 0 || iy >= h) continue;
            for (int64_t kx = 0; kx < kw; kx++) {
                int64_t ix = ox * stride - pad + kx;
                if (ix < 0 || ix >= wd) continue;
                acc += x[((b * cin + ic) * h + iy) * wd + ix] * w[((oc * cin + ic) * kh + ky) * kw + kx];
            }
        }
    }
    out[idx] = acc;
}

// ReLU: one thread per element.
__global__ void relu_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fmaxf(x[idx], 0.0f);
    }
}

// Elementwise add: one thread per element.
__global__ void add_kernel(const float* a, const float* b, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

// MaxPool2d: one thread per output element, loop over the window with bounds checks.
__global__ void maxpool2d_kernel(const float* x, float* out,
                                 int64_t n, int64_t c, int64_t h, int64_t w,
                                 int64_t oh, int64_t ow,
                                 int64_t k, int64_t stride, int64_t pad, int64_t total) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int64_t ox = idx % ow;
    int64_t oy = (idx / ow) % oh;
    int64_t ch = (idx / (ow * oh)) % c;
    int64_t b = idx / (ow * oh * c);
    float best = -INFINITY;
    for (int64_t ky = 0; ky < k; ky++) {
        int64_t iy = oy * stride - pad + ky;
        if (iy < 0 || iy >= h) continue;
        for (int64_t kx = 0; kx < k; kx++) {
            int64_t ix = ox * stride - pad + kx;
            if (ix < 0 || ix >= w) continue;
            float v = x[((b * c + ch) * h + iy) * w + ix];
            if (v > best) best = v;
        }
    }
    out[idx] = best;
}

// Global average pool: one thread per (n, c), sequential loop over H*W.
__global__ void global_avgpool_kernel(const float* x, float* out, int64_t nc, int64_t hw) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nc) return;
    float s = 0.0f;
    for (int64_t i = 0; i < hw; i++) {
        s += x[idx * hw + i];
    }
    out[idx] = s / (float)hw;
}

// BatchNorm (training mode) statistics: one thread per channel, sequential double
// accumulation over N*H*W; two passes (mean, then biased variance).
__global__ void bn_stats_kernel(const float* x, float* mean, float* invstd,
                                int64_t n, int64_t c, int64_t hw, double eps) {
    int64_t ch = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c) return;
    double count = (double)(n * hw);
    double s = 0.0;
    for (int64_t b = 0; b < n; b++) {
        for (int64_t i = 0; i < hw; i++) {
            s += (double)x[(b * c + ch) * hw + i];
        }
    }
    double m = s / count;
    double sq = 0.0;
    for (int64_t b = 0; b < n; b++) {
        for (int64_t i = 0; i < hw; i++) {
            double d = (double)x[(b * c + ch) * hw + i] - m;
            sq += d * d;
        }
    }
    double var = sq / count;
    mean[ch] = (float)m;
    invstd[ch] = (float)(1.0 / sqrt(var + eps));
}

// BatchNorm apply: one thread per element.
__global__ void bn_apply_kernel(const float* x, const float* mean, const float* invstd,
                                const float* weight, const float* bias, float* out,
                                int64_t c, int64_t hw, int64_t total) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int64_t ch = (idx / hw) % c;
    out[idx] = (x[idx] - mean[ch]) * invstd[ch] * weight[ch] + bias[ch];
}

torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor w, int64_t stride, int64_t pad) {
    x = x.contiguous();
    w = w.contiguous();
    int64_t n = x.size(0), cin = x.size(1), h = x.size(2), wd = x.size(3);
    int64_t cout = w.size(0), kh = w.size(2), kw = w.size(3);
    int64_t oh = (h + 2 * pad - kh) / stride + 1;
    int64_t ow = (wd + 2 * pad - kw) / stride + 1;
    auto out = torch::zeros({n, cout, oh, ow}, x.options());
    const int block_size = 256;
    int64_t num_blocks = (n * cout * oh * ow + block_size - 1) / block_size;
    conv2d_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(),
                                              n, cin, h, wd, cout, kh, kw, stride, pad, oh, ow);
    return out;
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

torch::Tensor maxpool2d_cuda(torch::Tensor x, int64_t k, int64_t stride, int64_t pad) {
    x = x.contiguous();
    int64_t n = x.size(0), c = x.size(1), h = x.size(2), w = x.size(3);
    int64_t oh = (h + 2 * pad - k) / stride + 1;
    int64_t ow = (w + 2 * pad - k) / stride + 1;
    auto out = torch::zeros({n, c, oh, ow}, x.options());
    int64_t total = n * c * oh * ow;
    const int block_size = 256;
    int64_t num_blocks = (total + block_size - 1) / block_size;
    maxpool2d_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(),
                                                 n, c, h, w, oh, ow, k, stride, pad, total);
    return out;
}

torch::Tensor global_avgpool_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t n = x.size(0), c = x.size(1), hw = x.size(2) * x.size(3);
    auto out = torch::zeros({n, c, 1, 1}, x.options());
    const int block_size = 256;
    int64_t num_blocks = (n * c + block_size - 1) / block_size;
    global_avgpool_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), n * c, hw);
    return out;
}

torch::Tensor batchnorm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, double eps) {
    x = x.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();
    int64_t n = x.size(0), c = x.size(1), hw = x.size(2) * x.size(3);
    auto mean = torch::zeros({c}, x.options());
    auto invstd = torch::zeros({c}, x.options());
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    int64_t stat_blocks = (c + block_size - 1) / block_size;
    bn_stats_kernel<<<stat_blocks, block_size>>>(x.data_ptr<float>(), mean.data_ptr<float>(),
                                                 invstd.data_ptr<float>(), n, c, hw, eps);
    int64_t total = x.numel();
    int64_t num_blocks = (total + block_size - 1) / block_size;
    bn_apply_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), mean.data_ptr<float>(),
                                                invstd.data_ptr<float>(), weight.data_ptr<float>(),
                                                bias.data_ptr<float>(), out.data_ptr<float>(), c, hw, total);
    return out;
}
"""

resnet_cpp_source = """
torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor w, int64_t stride, int64_t pad);
torch::Tensor relu_cuda(torch::Tensor x);
torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b);
torch::Tensor maxpool2d_cuda(torch::Tensor x, int64_t k, int64_t stride, int64_t pad);
torch::Tensor global_avgpool_cuda(torch::Tensor x);
torch::Tensor batchnorm_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, double eps);
"""

resnet_ops = load_inline(
    name="seed_l3p9_resnet18_ops",
    cpp_sources=resnet_cpp_source,
    cuda_sources=resnet_source,
    functions=["conv2d_cuda", "relu_cuda", "add_cuda", "maxpool2d_cuda", "global_avgpool_cuda", "batchnorm_cuda"],
    verbose=False,
)


def batch_norm(t, bn):
    return resnet_ops.batchnorm_cuda(t, bn.weight, bn.bias, bn.eps)


class BasicBlockNew(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlockNew, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = resnet_ops.conv2d_cuda(x, self.conv1.weight, self.stride, 1)
        out = batch_norm(out, self.bn1)
        out = resnet_ops.relu_cuda(out)

        out = resnet_ops.conv2d_cuda(out, self.conv2.weight, 1, 1)
        out = batch_norm(out, self.bn2)

        if self.downsample is not None:
            identity = batch_norm(resnet_ops.conv2d_cuda(x, self.downsample[0].weight, self.stride, 0),
                                  self.downsample[1])

        out = resnet_ops.add_cuda(out, identity)
        out = resnet_ops.relu_cuda(out)
        return out


class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(BasicBlockNew, 64, 2, stride=1)
        self.layer2 = self._make_layer(BasicBlockNew, 128, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlockNew, 256, 2, stride=2)
        self.layer4 = self._make_layer(BasicBlockNew, 512, 2, stride=2)

        self.fc = nn.Linear(512 * BasicBlockNew.expansion, num_classes)

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = resnet_ops.conv2d_cuda(x, self.conv1.weight, 2, 3)
        x = batch_norm(x, self.bn1)
        x = resnet_ops.relu_cuda(x)
        x = resnet_ops.maxpool2d_cuda(x, 3, 2, 1)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = resnet_ops.global_avgpool_cuda(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
