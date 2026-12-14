import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

vgg_source = """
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

// out[m, n] = bias[n] + sum_k x[m, k] * w[n, k]. One thread per output element; the sum is in double.
__global__ void linear_kernel(const float* x, const float* w, const float* bias, float* out,
                              int64_t m, int64_t n, int64_t k) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * n) return;
    int64_t row = idx / n;
    int64_t col = idx % n;
    double acc = 0.0;
    for (int64_t i = 0; i < k; i++) {
        acc += (double)x[row * k + i] * (double)w[col * k + i];
    }
    out[idx] = (float)(acc + (double)bias[col]);
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    x = x.contiguous();
    w = w.contiguous();
    bias = bias.contiguous();
    int64_t m = x.size(0), k = x.size(1), n = w.size(0);
    auto out = torch::zeros({m, n}, x.options());
    const int block_size = 256;
    int64_t num_blocks = (m * n + block_size - 1) / block_size;
    linear_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), w.data_ptr<float>(), bias.data_ptr<float>(),
                                              out.data_ptr<float>(), m, n, k);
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
"""

vgg_cpp_source = """
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);
torch::Tensor relu_cuda(torch::Tensor x);
torch::Tensor maxpool2d_cuda(torch::Tensor x, int64_t k, int64_t stride);
"""

vgg_ops = load_inline(
    name="seed_l3p12_vgg19_ops",
    cpp_sources=vgg_cpp_source,
    cuda_sources=vgg_source,
    functions=["linear_cuda", "relu_cuda", "maxpool2d_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        # conv channel plan; 0 marks a 2x2 max pool
        plan = [64, 64, 0, 128, 128, 0, 256, 256, 256, 256, 0,
                512, 512, 512, 512, 0, 512, 512, 512, 512, 0]
        self.plan = plan
        convs = []
        cin = 3
        for v in plan:
            if v > 0:
                convs.append(nn.Conv2d(cin, v, kernel_size=3, padding=1))
                cin = v
        self.convs = nn.ModuleList(convs)

        self.fc1 = nn.Linear(512 * 7 * 7, 4096)
        self.fc2 = nn.Linear(4096, 4096)
        self.fc3 = nn.Linear(4096, num_classes)

    def forward(self, x):
        ci = 0
        for v in self.plan:
            if v > 0:
                x = vgg_ops.relu_cuda(self.convs[ci](x))
                ci += 1
            else:
                x = vgg_ops.maxpool2d_cuda(x, 2, 2)
        x = torch.flatten(x, 1)
        x = vgg_ops.relu_cuda(vgg_ops.linear_cuda(x, self.fc1.weight, self.fc1.bias))
        x = vgg_ops.relu_cuda(vgg_ops.linear_cuda(x, self.fc2.weight, self.fc2.bias))
        x = vgg_ops.linear_cuda(x, self.fc3.weight, self.fc3.bias)
        return x
