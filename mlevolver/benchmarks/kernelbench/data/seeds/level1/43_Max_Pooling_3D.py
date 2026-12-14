import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

maxpool3d_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

// One thread per output element; loop over the kernel window with bounds checks.
__global__ void maxpool3d_kernel(const float* x, float* out,
                                 int64_t nc, int64_t in_d, int64_t in_h, int64_t in_w,
                                 int64_t out_d, int64_t out_h, int64_t out_w,
                                 int64_t ksize, int64_t kstride, int64_t pad, int64_t dil) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = nc * out_d * out_h * out_w;
    if (idx < total) {
        int64_t ow = idx % out_w;
        int64_t oh = (idx / out_w) % out_h;
        int64_t od = (idx / (out_w * out_h)) % out_d;
        int64_t plane = idx / (out_w * out_h * out_d);

        const float* src = x + plane * in_d * in_h * in_w;
        float best = -INFINITY;
        for (int64_t kd = 0; kd < ksize; kd++) {
            int64_t id = od * kstride - pad + kd * dil;
            if (id < 0 || id >= in_d) continue;
            for (int64_t kh = 0; kh < ksize; kh++) {
                int64_t ih = oh * kstride - pad + kh * dil;
                if (ih < 0 || ih >= in_h) continue;
                for (int64_t kw = 0; kw < ksize; kw++) {
                    int64_t iw = ow * kstride - pad + kw * dil;
                    if (iw < 0 || iw >= in_w) continue;
                    float v = src[(id * in_h + ih) * in_w + iw];
                    if (v > best || isnan(v)) {
                        best = v;
                    }
                }
            }
        }
        out[idx] = best;
    }
}

torch::Tensor maxpool3d_cuda(torch::Tensor x, int64_t ksize, int64_t kstride, int64_t pad, int64_t dil) {
    x = x.contiguous();
    int64_t n = x.size(0);
    int64_t c = x.size(1);
    int64_t in_d = x.size(2);
    int64_t in_h = x.size(3);
    int64_t in_w = x.size(4);
    int64_t out_d = (in_d + 2 * pad - dil * (ksize - 1) - 1) / kstride + 1;
    int64_t out_h = (in_h + 2 * pad - dil * (ksize - 1) - 1) / kstride + 1;
    int64_t out_w = (in_w + 2 * pad - dil * (ksize - 1) - 1) / kstride + 1;

    auto out = torch::zeros({n, c, out_d, out_h, out_w}, x.options());
    int64_t total = out.numel();

    const int block_size = 256;
    int64_t num_blocks = (total + block_size - 1) / block_size;
    maxpool3d_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(),
        n * c, in_d, in_h, in_w, out_d, out_h, out_w,
        ksize, kstride, pad, dil);

    return out;
}
"""

maxpool3d_cpp_source = (
    "torch::Tensor maxpool3d_cuda(torch::Tensor x, int64_t ksize, int64_t kstride, int64_t pad, int64_t dil);"
)

maxpool3d_op = load_inline(
    name="seed_l1p43_maxpool3d",
    cpp_sources=maxpool3d_cpp_source,
    cuda_sources=maxpool3d_source,
    functions=["maxpool3d_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False, ceil_mode: bool = False):
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.maxpool3d_op = maxpool3d_op

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool3d_op.maxpool3d_cuda(x, self.kernel_size, self.stride, self.padding, self.dilation)
