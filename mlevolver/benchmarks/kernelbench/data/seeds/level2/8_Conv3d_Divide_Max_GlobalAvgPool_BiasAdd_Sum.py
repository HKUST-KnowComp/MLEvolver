import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread per element: x / divisor.
__global__ void divide_kernel(const float* x, float* out, float divisor, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] / divisor;
    }
}

// One thread per pooled output element; loops over the pooling window.
__global__ void max_pool3d_kernel(const float* x, float* out,
                                  int64_t nc, int64_t d, int64_t h, int64_t w,
                                  int64_t kd, int64_t kh, int64_t kw,
                                  int64_t od, int64_t oh, int64_t ow) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = nc * od * oh * ow;
    if (idx < total) {
        int64_t owi = idx % ow;
        int64_t ohi = (idx / ow) % oh;
        int64_t odi = (idx / (ow * oh)) % od;
        int64_t p = idx / (ow * oh * od);
        const float* base = x + p * d * h * w;
        float m = -INFINITY;
        for (int64_t a = 0; a < kd; a++) {
            for (int64_t b = 0; b < kh; b++) {
                for (int64_t c = 0; c < kw; c++) {
                    int64_t zi = odi * kd + a;
                    int64_t yi = ohi * kh + b;
                    int64_t xi = owi * kw + c;
                    float v = base[(zi * h + yi) * w + xi];
                    if (v > m || isnan(v)) {
                        m = v;
                    }
                }
            }
        }
        out[idx] = m;
    }
}

// One thread per (n, c): sequential mean over the spatial volume.
__global__ void global_avg_pool_kernel(const float* x, float* out, int64_t nc, int64_t spatial) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nc) {
        const float* base = x + idx * spatial;
        float s = 0.0f;
        for (int64_t i = 0; i < spatial; i++) {
            s += base[i];
        }
        out[idx] = s / (float)spatial;
    }
}

// One thread per (n, c): add the per-channel bias.
__global__ void bias_add_kernel(const float* x, const float* bias, float* out, int64_t size, int64_t channels) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] + bias[idx % channels];
    }
}

// One thread per batch item: sequential sum over channels.
__global__ void channel_sum_kernel(const float* x, float* out, int64_t n, int64_t channels) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float s = 0.0f;
        for (int64_t c = 0; c < channels; c++) {
            s += x[idx * channels + c];
        }
        out[idx] = s;
    }
}

torch::Tensor divide_cuda(torch::Tensor x, double divisor) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    divide_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), (float)divisor, size);
    return out;
}

torch::Tensor max_pool3d_cuda(torch::Tensor x, int64_t kd, int64_t kh, int64_t kw) {
    x = x.contiguous();
    int64_t n = x.size(0);
    int64_t c = x.size(1);
    int64_t d = x.size(2);
    int64_t h = x.size(3);
    int64_t w = x.size(4);
    int64_t od = d / kd;
    int64_t oh = h / kh;
    int64_t ow = w / kw;
    auto out = torch::zeros({n, c, od, oh, ow}, x.options());
    int64_t total = out.numel();
    const int block_size = 256;
    int64_t num_blocks = (total + block_size - 1) / block_size;
    max_pool3d_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(),
                                                  n * c, d, h, w, kd, kh, kw, od, oh, ow);
    return out;
}

torch::Tensor global_avg_pool_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t n = x.size(0);
    int64_t c = x.size(1);
    int64_t spatial = x.size(2) * x.size(3) * x.size(4);
    auto out = torch::zeros({n, c, 1, 1, 1}, x.options());
    const int block_size = 256;
    int64_t num_blocks = (n * c + block_size - 1) / block_size;
    global_avg_pool_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), n * c, spatial);
    return out;
}

torch::Tensor bias_add_cuda(torch::Tensor x, torch::Tensor bias) {
    x = x.contiguous();
    bias = bias.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    int64_t channels = x.size(1);
    const int block_size = 256;
    int64_t num_blocks = (size + block_size - 1) / block_size;
    bias_add_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), size, channels);
    return out;
}

torch::Tensor channel_sum_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t n = x.size(0);
    int64_t channels = x.size(1);
    auto out = torch::zeros({n, 1, 1, 1}, x.options());
    const int block_size = 256;
    int64_t num_blocks = (n + block_size - 1) / block_size;
    channel_sum_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), n, channels);
    return out;
}
"""

ops_cpp_source = """
torch::Tensor divide_cuda(torch::Tensor x, double divisor);
torch::Tensor max_pool3d_cuda(torch::Tensor x, int64_t kd, int64_t kh, int64_t kw);
torch::Tensor global_avg_pool_cuda(torch::Tensor x);
torch::Tensor bias_add_cuda(torch::Tensor x, torch::Tensor bias);
torch::Tensor channel_sum_cuda(torch::Tensor x);
"""

seed_ops = load_inline(
    name="seed_l2p8_ops",
    cpp_sources=ops_cpp_source,
    cuda_sources=ops_source,
    functions=["divide_cuda", "max_pool3d_cuda", "global_avg_pool_cuda", "bias_add_cuda", "channel_sum_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.divisor = divisor
        self.pool_size = pool_size
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.sum_dim = sum_dim

    def forward(self, x):
        x = self.conv(x)
        x = seed_ops.divide_cuda(x, float(self.divisor))
        kd, kh, kw = self.pool_size
        x = seed_ops.max_pool3d_cuda(x, kd, kh, kw)
        x = seed_ops.global_avg_pool_cuda(x)
        x = seed_ops.bias_add_cuda(x, self.bias)
        x = seed_ops.channel_sum_cuda(x)
        return x
