import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

convt3d_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// Transposed 3D convolution, gather form. One thread per output element.
__global__ void convt3d_kernel(const float* x, const float* w, float* out,
                               int64_t nb, int64_t cin, int64_t din, int64_t hin, int64_t win,
                               int64_t cout, int64_t dout, int64_t hout, int64_t wout,
                               int64_t kd_size, int64_t kh_size, int64_t kw_size,
                               int64_t sd, int64_t sh, int64_t sw,
                               int64_t pd, int64_t ph, int64_t pw, int64_t groups) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = nb * cout * dout * hout * wout;
    if (idx >= total) {
        return;
    }
    int64_t ow = idx % wout;
    int64_t oh = (idx / wout) % hout;
    int64_t od = (idx / (wout * hout)) % dout;
    int64_t oc = (idx / (wout * hout * dout)) % cout;
    int64_t n = idx / (wout * hout * dout * cout);

    int64_t cin_g = cin / groups;
    int64_t cout_g = cout / groups;
    int64_t g = oc / cout_g;
    int64_t ocg = oc % cout_g;

    float sum = 0.0f;
    for (int64_t icg = 0; icg < cin_g; icg++) {
        int64_t ic = g * cin_g + icg;
        for (int64_t kd = 0; kd < kd_size; kd++) {
            int64_t td = od + pd - kd;
            if (td < 0 || td % sd != 0) {
                continue;
            }
            int64_t id = td / sd;
            if (id >= din) {
                continue;
            }
            for (int64_t kh = 0; kh < kh_size; kh++) {
                int64_t th = oh + ph - kh;
                if (th < 0 || th % sh != 0) {
                    continue;
                }
                int64_t ih = th / sh;
                if (ih >= hin) {
                    continue;
                }
                for (int64_t kw = 0; kw < kw_size; kw++) {
                    int64_t tw = ow + pw - kw;
                    if (tw < 0 || tw % sw != 0) {
                        continue;
                    }
                    int64_t iw = tw / sw;
                    if (iw >= win) {
                        continue;
                    }
                    int64_t x_idx = (((n * cin + ic) * din + id) * hin + ih) * win + iw;
                    int64_t w_idx = (((ic * cout_g + ocg) * kd_size + kd) * kh_size + kh) * kw_size + kw;
                    sum += x[x_idx] * w[w_idx];
                }
            }
        }
    }
    out[idx] = sum;
}

torch::Tensor convt3d_forward(torch::Tensor x, torch::Tensor w,
                              int64_t sd, int64_t sh, int64_t sw,
                              int64_t pd, int64_t ph, int64_t pw,
                              int64_t opd, int64_t oph, int64_t opw,
                              int64_t groups) {
    x = x.contiguous();
    w = w.contiguous();
    int64_t nb = x.size(0);
    int64_t cin = x.size(1);
    int64_t din = x.size(2);
    int64_t hin = x.size(3);
    int64_t win = x.size(4);
    int64_t cout = w.size(1) * groups;
    int64_t kd_size = w.size(2);
    int64_t kh_size = w.size(3);
    int64_t kw_size = w.size(4);
    int64_t dout = (din - 1) * sd - 2 * pd + kd_size + opd;
    int64_t hout = (hin - 1) * sh - 2 * ph + kh_size + oph;
    int64_t wout = (win - 1) * sw - 2 * pw + kw_size + opw;

    auto out = torch::zeros({nb, cout, dout, hout, wout}, x.options());
    int64_t total = nb * cout * dout * hout * wout;
    const int block_size = 256;
    const int64_t num_blocks = (total + block_size - 1) / block_size;

    convt3d_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(),
        nb, cin, din, hin, win, cout, dout, hout, wout,
        kd_size, kh_size, kw_size, sd, sh, sw, pd, ph, pw, groups);
    return out;
}
"""

convt3d_cpp_source = (
    "torch::Tensor convt3d_forward(torch::Tensor x, torch::Tensor w, "
    "int64_t sd, int64_t sh, int64_t sw, int64_t pd, int64_t ph, int64_t pw, "
    "int64_t opd, int64_t oph, int64_t opw, int64_t groups);"
)

convt3d_op = load_inline(
    name="seed_l1p72_convt3d",
    cpp_sources=convt3d_cpp_source,
    cuda_sources=convt3d_source,
    functions=["convt3d_forward"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)
        self.convt3d_op = convt3d_op

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = self.conv_transpose3d
        out = self.convt3d_op.convt3d_forward(
            x, m.weight,
            m.stride[0], m.stride[1], m.stride[2],
            m.padding[0], m.padding[1], m.padding[2],
            m.output_padding[0], m.output_padding[1], m.output_padding[2],
            m.groups,
        )
        if m.bias is not None:
            out = out + m.bias.view(1, -1, 1, 1, 1)
        return out
