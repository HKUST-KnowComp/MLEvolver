import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

ops_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// 3D max pooling (stride = kernel size), one thread per (n, c) plane with sequential loops.
__global__ void maxpool3d_kernel(const float* x, float* out, int64_t nc,
                                 int64_t d, int64_t h, int64_t w,
                                 int64_t od, int64_t oh, int64_t ow, int64_t k) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p < nc) {
        const float* src = x + p * d * h * w;
        float* dst = out + p * od * oh * ow;
        for (int64_t z = 0; z < od; z++) {
            for (int64_t i = 0; i < oh; i++) {
                for (int64_t j = 0; j < ow; j++) {
                    float m = -INFINITY;
                    for (int64_t a = 0; a < k; a++) {
                        for (int64_t b = 0; b < k; b++) {
                            for (int64_t e = 0; e < k; e++) {
                                float v = src[((z * k + a) * h + (i * k + b)) * w + (j * k + e)];
                                if (v > m || isnan(v)) {
                                    m = v;
                                }
                            }
                        }
                    }
                    dst[(z * oh + i) * ow + j] = m;
                }
            }
        }
    }
}

// Sum over the channel dimension, one thread per output element with a sequential loop.
__global__ void channel_sum_kernel(const float* x, float* out, int64_t n, int64_t channels, int64_t spatial) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * spatial) {
        int64_t b = idx / spatial;
        int64_t s = idx % spatial;
        float acc = 0.0f;
        for (int64_t c = 0; c < channels; c++) {
            acc += x[(b * channels + c) * spatial + s];
        }
        out[idx] = acc;
    }
}

torch::Tensor maxpool3d_cuda(torch::Tensor x, int64_t k) {
    x = x.contiguous();
    int64_t n = x.size(0), c = x.size(1), d = x.size(2), h = x.size(3), w = x.size(4);
    int64_t od = (d - k) / k + 1;
    int64_t oh = (h - k) / k + 1;
    int64_t ow = (w - k) / k + 1;
    auto out = torch::zeros({n, c, od, oh, ow}, x.options());
    const int block_size = 256;
    const int64_t num_blocks = (n * c + block_size - 1) / block_size;
    maxpool3d_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(),
                                                 n * c, d, h, w, od, oh, ow, k);
    return out;
}

torch::Tensor channel_sum_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t n = x.size(0), c = x.size(1);
    int64_t spatial = x.size(2) * x.size(3) * x.size(4);
    auto out = torch::zeros({n, 1, x.size(2), x.size(3), x.size(4)}, x.options());
    const int block_size = 256;
    const int64_t num_blocks = (n * spatial + block_size - 1) / block_size;
    channel_sum_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), n, c, spatial);
    return out;
}
"""

ops_cpp_source = """
torch::Tensor maxpool3d_cuda(torch::Tensor x, int64_t k);
torch::Tensor channel_sum_cuda(torch::Tensor x);
"""

seed_ops = load_inline(
    name="seed_l2p78_ops",
    cpp_sources=ops_cpp_source,
    cuda_sources=ops_source,
    functions=["maxpool3d_cuda", "channel_sum_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.pool1_k = 2
        self.pool2_k = 3
        self.seed_ops = seed_ops

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.seed_ops.maxpool3d_cuda(x, self.pool1_k)
        x = self.seed_ops.maxpool3d_cuda(x, self.pool2_k)
        x = self.seed_ops.channel_sum_cuda(x)
        return x
