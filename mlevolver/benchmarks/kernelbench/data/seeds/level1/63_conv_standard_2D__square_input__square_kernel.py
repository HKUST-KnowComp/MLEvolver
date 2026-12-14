import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

conv2d_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread per output element; loops over the input channels of its group and the kernel window.
__global__ void conv2d_kernel(const float* x, const float* w, const float* b, float* out,
                              int64_t N, int64_t C_in, int64_t H, int64_t W,
                              int64_t C_out, int64_t KH, int64_t KW,
                              int64_t H_out, int64_t W_out,
                              int64_t stride, int64_t pad, int64_t dil, int64_t groups,
                              int64_t total) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        int64_t ow = idx % W_out;
        int64_t oh = (idx / W_out) % H_out;
        int64_t oc = (idx / (W_out * H_out)) % C_out;
        int64_t n = idx / (W_out * H_out * C_out);

        int64_t cin_per_group = C_in / groups;
        int64_t cout_per_group = C_out / groups;
        int64_t g = oc / cout_per_group;

        float sum = 0.0f;
        if (b != nullptr) {
            sum = b[oc];
        }
        for (int64_t ic = 0; ic < cin_per_group; ++ic) {
            int64_t c = g * cin_per_group + ic;
            for (int64_t kh = 0; kh < KH; ++kh) {
                int64_t ih = oh * stride - pad + kh * dil;
                if (ih < 0 || ih >= H) continue;
                for (int64_t kw = 0; kw < KW; ++kw) {
                    int64_t iw = ow * stride - pad + kw * dil;
                    if (iw < 0 || iw >= W) continue;
                    float xv = x[((n * C_in + c) * H + ih) * W + iw];
                    float wv = w[((oc * cin_per_group + ic) * KH + kh) * KW + kw];
                    sum += xv * wv;
                }
            }
        }
        out[idx] = sum;
    }
}

torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b, bool has_bias,
                          int64_t stride, int64_t pad, int64_t dil, int64_t groups) {
    x = x.contiguous();
    w = w.contiguous();
    int64_t N = x.size(0);
    int64_t C_in = x.size(1);
    int64_t H = x.size(2);
    int64_t W = x.size(3);
    int64_t C_out = w.size(0);
    int64_t KH = w.size(2);
    int64_t KW = w.size(3);
    int64_t H_out = (H + 2 * pad - dil * (KH - 1) - 1) / stride + 1;
    int64_t W_out = (W + 2 * pad - dil * (KW - 1) - 1) / stride + 1;

    auto out = torch::zeros({N, C_out, H_out, W_out}, x.options());
    int64_t total = out.numel();

    const float* b_ptr = nullptr;
    if (has_bias) {
        b = b.contiguous();
        b_ptr = b.data_ptr<float>();
    }

    const int block_size = 256;
    const int64_t num_blocks = (total + block_size - 1) / block_size;
    conv2d_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), w.data_ptr<float>(), b_ptr,
                                              out.data_ptr<float>(), N, C_in, H, W, C_out, KH, KW,
                                              H_out, W_out, stride, pad, dil, groups, total);
    return out;
}
"""

conv2d_cpp_source = (
    "torch::Tensor conv2d_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b, bool has_bias, "
    "int64_t stride, int64_t pad, int64_t dil, int64_t groups);"
)

conv2d_op = load_inline(
    name="seed_l1p63_conv2d",
    cpp_sources=conv2d_cpp_source,
    cuda_sources=conv2d_source,
    functions=["conv2d_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.conv2d_op = conv2d_op

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        has_bias = self.conv2d.bias is not None
        b = self.conv2d.bias if has_bias else self.conv2d.weight
        return self.conv2d_op.conv2d_cuda(x, self.conv2d.weight, b, has_bias,
                                          self.stride, self.padding, self.dilation, self.groups)
