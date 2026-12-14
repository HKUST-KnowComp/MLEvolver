import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// Max pooling, one thread per output element.
__global__ void maxpool2d_kernel(const float* x, float* out, int64_t nc, int64_t h, int64_t w,
                                 int64_t oh, int64_t ow, int64_t k, int64_t s) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = nc * oh * ow;
    if (idx < total) {
        int64_t j = idx % ow;
        int64_t i = (idx / ow) % oh;
        int64_t p = idx / (ow * oh);
        float m = -INFINITY;
        for (int64_t a = 0; a < k; a++) {
            for (int64_t b = 0; b < k; b++) {
                int64_t r = i * s + a;
                int64_t c = j * s + b;
                float v = x[p * h * w + r * w + c];
                if (v > m || isnan(v)) {
                    m = v;
                }
            }
        }
        out[idx] = m;
    }
}

// Hardtanh, one thread per element.
__global__ void hardtanh_kernel(const float* x, float* out, int64_t size, float lo, float hi) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fminf(fmaxf(x[idx], lo), hi);
    }
}

// Mean over the spatial plane, one thread per (n, c) with a sequential loop.
__global__ void plane_mean_kernel(const float* x, float* out, int64_t nc, int64_t plane) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nc) {
        float acc = 0.0f;
        for (int64_t t = 0; t < plane; t++) {
            acc += x[idx * plane + t];
        }
        out[idx] = acc / (float)plane;
    }
}

// Tanh, one thread per element.
__global__ void tanh_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = tanhf(x[idx]);
    }
}

torch::Tensor maxpool2d_cuda(torch::Tensor x, int64_t k, int64_t s) {
    x = x.contiguous();
    int64_t n = x.size(0), c = x.size(1), h = x.size(2), w = x.size(3);
    int64_t oh = (h - k) / s + 1;
    int64_t ow = (w - k) / s + 1;
    auto out = torch::zeros({n, c, oh, ow}, x.options());
    int64_t total = n * c * oh * ow;
    const int block_size = 256;
    const int64_t num_blocks = (total + block_size - 1) / block_size;
    maxpool2d_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(),
                                                 n * c, h, w, oh, ow, k, s);
    return out;
}

torch::Tensor hardtanh_cuda(torch::Tensor x, double lo, double hi) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    hardtanh_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size,
                                                (float)lo, (float)hi);
    return out;
}

torch::Tensor plane_mean_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t n = x.size(0), c = x.size(1);
    int64_t plane = x.size(2) * x.size(3);
    auto out = torch::zeros({n, c, 1, 1}, x.options());
    const int block_size = 256;
    const int64_t num_blocks = (n * c + block_size - 1) / block_size;
    plane_mean_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), n * c, plane);
    return out;
}

torch::Tensor tanh_cuda(torch::Tensor x) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    tanh_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}
"""

ops_cpp_source = """
torch::Tensor maxpool2d_cuda(torch::Tensor x, int64_t k, int64_t s);
torch::Tensor hardtanh_cuda(torch::Tensor x, double lo, double hi);
torch::Tensor plane_mean_cuda(torch::Tensor x);
torch::Tensor tanh_cuda(torch::Tensor x);
"""

seed_ops = load_inline(
    name="seed_l2p10_ops",
    cpp_sources=ops_cpp_source,
    cuda_sources=ops_source,
    functions=["maxpool2d_cuda", "hardtanh_cuda", "plane_mean_cuda", "tanh_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.pool_k = int(maxpool_kernel_size)
        self.pool_s = int(maxpool_stride)
        self.ht_min = float(hardtanh_min)
        self.ht_max = float(hardtanh_max)
        self.seed_ops = seed_ops

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.seed_ops.maxpool2d_cuda(x, self.pool_k, self.pool_s)
        x = self.seed_ops.hardtanh_cuda(x, self.ht_min, self.ht_max)
        x = self.seed_ops.plane_mean_cuda(x)
        x = self.seed_ops.tanh_cuda(x)
        return x
