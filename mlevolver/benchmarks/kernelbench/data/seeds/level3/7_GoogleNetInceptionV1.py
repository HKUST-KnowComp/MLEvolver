import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

googlenet_source = """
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

// Channel concat: copy one input into its channel slice of the output, one thread per element.
__global__ void concat_slice_kernel(const float* x, float* out,
                                    int64_t n, int64_t c, int64_t hw,
                                    int64_t c_total, int64_t c_offset, int64_t total) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int64_t p = idx % hw;
    int64_t ch = (idx / hw) % c;
    int64_t b = idx / (hw * c);
    out[(b * c_total + c_offset + ch) * hw + p] = x[idx];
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

// Pointwise (1x1, stride 1) convolution: one thread per output element,
// sequential loop over input channels.
__global__ void conv1x1_kernel(const float* x, const float* weight, const float* bias, float* out,
                               int64_t n, int64_t cin, int64_t cout, int64_t hw, int64_t total) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int64_t p = idx % hw;
    int64_t co = (idx / hw) % cout;
    int64_t b = idx / (hw * cout);
    float acc = bias[co];
    for (int64_t ci = 0; ci < cin; ci++) {
        acc += weight[co * cin + ci] * x[(b * cin + ci) * hw + p];
    }
    out[idx] = acc;
}

// Direct conv2d with bias and zero padding: one thread per output element (n, oc, oh, ow),
// loops over the input channels and the KHxKW window with bounds checks.
__global__ void conv2d_kernel(const float* x, const float* w, const float* bias, float* out,
                              int64_t n, int64_t cin, int64_t h, int64_t wd,
                              int64_t cout, int64_t kh, int64_t kw, int64_t stride, int64_t pad,
                              int64_t oh, int64_t ow) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * cout * oh * ow) return;
    int64_t ox = idx % ow;
    int64_t oy = (idx / ow) % oh;
    int64_t oc = (idx / (ow * oh)) % cout;
    int64_t b = idx / (ow * oh * cout);
    float acc = bias[oc];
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

torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias, int64_t stride, int64_t pad) {
    x = x.contiguous();
    w = w.contiguous();
    bias = bias.contiguous();
    int64_t n = x.size(0), cin = x.size(1), h = x.size(2), wd = x.size(3);
    int64_t cout = w.size(0), kh = w.size(2), kw = w.size(3);
    int64_t oh = (h + 2 * pad - kh) / stride + 1;
    int64_t ow = (wd + 2 * pad - kw) / stride + 1;
    auto out = torch::zeros({n, cout, oh, ow}, x.options());
    const int block_size = 256;
    int64_t num_blocks = (n * cout * oh * ow + block_size - 1) / block_size;
    conv2d_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), w.data_ptr<float>(), bias.data_ptr<float>(),
                                              out.data_ptr<float>(), n, cin, h, wd, cout, kh, kw, stride, pad, oh, ow);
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

torch::Tensor concat4_cuda(torch::Tensor a, torch::Tensor b, torch::Tensor c, torch::Tensor d) {
    std::vector<torch::Tensor> parts = {a.contiguous(), b.contiguous(), c.contiguous(), d.contiguous()};
    int64_t n = parts[0].size(0), h = parts[0].size(2), w = parts[0].size(3);
    int64_t c_total = 0;
    for (auto& t : parts) c_total += t.size(1);
    auto out = torch::zeros({n, c_total, h, w}, parts[0].options());
    int64_t c_offset = 0;
    const int block_size = 256;
    for (auto& t : parts) {
        int64_t total = t.numel();
        int64_t num_blocks = (total + block_size - 1) / block_size;
        concat_slice_kernel<<<num_blocks, block_size>>>(t.data_ptr<float>(), out.data_ptr<float>(),
                                                        n, t.size(1), h * w, c_total, c_offset, total);
        c_offset += t.size(1);
    }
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
torch::Tensor conv1x1_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias) {
    x = x.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();
    int64_t n = x.size(0), cin = x.size(1), h = x.size(2), w = x.size(3);
    int64_t cout = weight.size(0);
    auto out = torch::zeros({n, cout, h, w}, x.options());
    int64_t total = n * cout * h * w;
    const int block_size = 256;
    int64_t num_blocks = (total + block_size - 1) / block_size;
    conv1x1_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), weight.data_ptr<float>(),
                                               bias.data_ptr<float>(), out.data_ptr<float>(),
                                               n, cin, cout, h * w, total);
    return out;
}
"""

googlenet_cpp_source = """
torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias, int64_t stride, int64_t pad);
torch::Tensor relu_cuda(torch::Tensor x);
torch::Tensor maxpool2d_cuda(torch::Tensor x, int64_t k, int64_t stride, int64_t pad);
torch::Tensor concat4_cuda(torch::Tensor a, torch::Tensor b, torch::Tensor c, torch::Tensor d);
torch::Tensor global_avgpool_cuda(torch::Tensor x);
torch::Tensor conv1x1_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias);
"""

googlenet_ops = load_inline(
    name="seed_l3p7_googlenet_ops",
    cpp_sources=googlenet_cpp_source,
    cuda_sources=googlenet_source,
    functions=["conv2d_cuda", "relu_cuda", "maxpool2d_cuda", "concat4_cuda", "global_avgpool_cuda", "conv1x1_cuda"],
    verbose=False,
)


def pointwise_conv(x, conv):
    return googlenet_ops.conv1x1_cuda(x, conv.weight, conv.bias)


def spatial_conv(x, conv):
    return googlenet_ops.conv2d_cuda(x, conv.weight, conv.bias, conv.stride[0], conv.padding[0])


class InceptionModuleNew(nn.Module):
    def __init__(self, in_channels, out_1x1, reduce_3x3, out_3x3, reduce_5x5, out_5x5, pool_proj):
        super(InceptionModuleNew, self).__init__()
        self.branch1x1 = nn.Conv2d(in_channels, out_1x1, kernel_size=1)
        self.branch3x3 = nn.Sequential(
            nn.Conv2d(in_channels, reduce_3x3, kernel_size=1),
            nn.Conv2d(reduce_3x3, out_3x3, kernel_size=3, padding=1)
        )
        self.branch5x5 = nn.Sequential(
            nn.Conv2d(in_channels, reduce_5x5, kernel_size=1),
            nn.Conv2d(reduce_5x5, out_5x5, kernel_size=5, padding=2)
        )
        self.pool_proj = nn.Conv2d(in_channels, pool_proj, kernel_size=1)

    def forward(self, x):
        b1 = pointwise_conv(x, self.branch1x1)
        b3 = spatial_conv(pointwise_conv(x, self.branch3x3[0]), self.branch3x3[1])
        b5 = spatial_conv(pointwise_conv(x, self.branch5x5[0]), self.branch5x5[1])
        bp = pointwise_conv(googlenet_ops.maxpool2d_cuda(x, 3, 1, 1), self.pool_proj)
        return googlenet_ops.concat4_cuda(b1, b3, b5, bp)


class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=1)
        self.conv3 = nn.Conv2d(64, 192, kernel_size=3, padding=1)

        self.inception3a = InceptionModuleNew(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = InceptionModuleNew(256, 128, 128, 192, 32, 96, 64)

        self.inception4a = InceptionModuleNew(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = InceptionModuleNew(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = InceptionModuleNew(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = InceptionModuleNew(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = InceptionModuleNew(528, 256, 160, 320, 32, 128, 128)

        self.inception5a = InceptionModuleNew(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = InceptionModuleNew(832, 384, 192, 384, 48, 128, 128)

        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        ops = googlenet_ops
        x = ops.maxpool2d_cuda(ops.relu_cuda(spatial_conv(x, self.conv1)), 3, 2, 1)
        x = ops.relu_cuda(pointwise_conv(x, self.conv2))
        x = ops.maxpool2d_cuda(ops.relu_cuda(spatial_conv(x, self.conv3)), 3, 2, 1)

        x = self.inception3a(x)
        x = self.inception3b(x)
        x = ops.maxpool2d_cuda(x, 3, 2, 1)

        x = self.inception4a(x)
        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        x = self.inception4e(x)
        x = ops.maxpool2d_cuda(x, 3, 2, 1)

        x = self.inception5a(x)
        x = self.inception5b(x)

        x = ops.global_avgpool_cuda(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x
