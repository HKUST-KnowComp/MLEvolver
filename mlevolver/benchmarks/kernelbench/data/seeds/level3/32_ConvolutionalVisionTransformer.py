import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cvit_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// out[b, 0, e] = cls[e]; out[b, 1, e] = x[b, e]. One thread per output element.
__global__ void cat_cls_kernel(const float* cls, const float* x, float* out, int64_t nb, int64_t e) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nb * 2 * e) {
        int64_t j = idx % e;
        int64_t t = (idx / e) % 2;
        int64_t b = idx / (2 * e);
        out[idx] = (t == 0) ? cls[j] : x[b * e + j];
    }
}

// out = a + b. One thread per element.
__global__ void add_kernel(const float* a, const float* b, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

// out = max(x, 0). One thread per element.
__global__ void relu_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fmaxf(x[idx], 0.0f);
    }
}

// out[:, n] = bias[n] + x @ w[n, :]. One thread per output feature loops over the rows; sums in double.
__global__ void linear_kernel(const float* x, const float* w, const float* bias, float* out,
                              int64_t m, int64_t n, int64_t k) {
    int64_t col = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (col < n) {
        for (int64_t row = 0; row < m; row++) {
            double acc = 0.0;
            for (int64_t i = 0; i < k; i++) {
                acc += (double)x[row * k + i] * (double)w[col * k + i];
            }
            out[row * n + col] = (float)(acc + (double)bias[col]);
        }
    }
}

// Layer normalization over the last dimension. One thread per row; mean and variance in double.
__global__ void layernorm_kernel(const float* x, const float* gamma, const float* beta, float* out,
                                 int64_t rows, int64_t d, double eps) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* xr = x + r * d;
        double sum = 0.0;
        for (int64_t k = 0; k < d; k++) {
            sum += (double)xr[k];
        }
        double mean = sum / (double)d;
        double sq = 0.0;
        for (int64_t k = 0; k < d; k++) {
            double t = (double)xr[k] - mean;
            sq += t * t;
        }
        double rstd = 1.0 / sqrt(sq / (double)d + eps);
        for (int64_t k = 0; k < d; k++) {
            out[r * d + k] = (float)(((double)xr[k] - mean) * rstd * (double)gamma[k] + (double)beta[k]);
        }
    }
}

torch::Tensor cat_cls_cuda(torch::Tensor cls, torch::Tensor x) {
    cls = cls.contiguous();
    x = x.contiguous();
    int64_t nb = x.size(0);
    int64_t e = x.size(1);
    auto out = torch::zeros({nb, 2, e}, x.options());
    const int block_size = 256;
    const int64_t num_blocks = (nb * 2 * e + block_size - 1) / block_size;
    cat_cls_kernel<<<num_blocks, block_size>>>(cls.data_ptr<float>(), x.data_ptr<float>(),
                                               out.data_ptr<float>(), nb, e);
    return out;
}

torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b) {
    a = a.contiguous();
    b = b.contiguous();
    auto size = a.numel();
    auto out = torch::zeros_like(a);
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    add_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor relu_cuda(torch::Tensor x) {
    x = x.contiguous();
    auto size = x.numel();
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    relu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    x = x.contiguous();
    w = w.contiguous();
    bias = bias.contiguous();
    int64_t m = x.size(0);
    int64_t k = x.size(1);
    int64_t n = w.size(0);
    auto out = torch::zeros({m, n}, x.options());
    const int block_size = 256;
    const int64_t num_blocks = (n + block_size - 1) / block_size;
    linear_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), w.data_ptr<float>(), bias.data_ptr<float>(),
                                              out.data_ptr<float>(), m, n, k);
    return out;
}

torch::Tensor layernorm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, double eps) {
    x = x.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();
    int64_t d = x.size(-1);
    int64_t rows = x.numel() / d;
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int64_t num_blocks = (rows + block_size - 1) / block_size;
    layernorm_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(),
                                                 out.data_ptr<float>(), rows, d, eps);
    return out;
}
"""

cvit_cpp_source = """
torch::Tensor cat_cls_cuda(torch::Tensor cls, torch::Tensor x);
torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b);
torch::Tensor relu_cuda(torch::Tensor x);
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);
torch::Tensor layernorm_cuda(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, double eps);
"""

cvit_op = load_inline(
    name="seed_l3p32_cvit",
    cpp_sources=cvit_cpp_source,
    cuda_sources=cvit_source,
    functions=["cat_cls_cuda", "add_cuda", "relu_cuda", "linear_cuda", "layernorm_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, num_classes, embed_dim=512, num_heads=8, num_layers=6,
                 mlp_ratio=4.0, patch_size=4, in_channels=3, image_size=32):
        super(ModelNew, self).__init__()

        self.patch_size = patch_size
        self.image_size = image_size
        self.embed_dim = embed_dim

        self.conv1 = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (image_size // patch_size) ** 2
        self.linear_proj = nn.Linear(embed_dim * num_patches, embed_dim)

        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio),
                dropout=0.0,
                batch_first=True
            ) for _ in range(num_layers)
        ])

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.fc_out = nn.Linear(embed_dim, num_classes)
        self.cvit_op = cvit_op

    def forward(self, x):
        x = self.conv1(x)
        x = x.flatten(start_dim=1)
        x = self.cvit_op.linear_cuda(x, self.linear_proj.weight, self.linear_proj.bias)

        x = self.cvit_op.cat_cls_cuda(self.cls_token, x)

        # Post-norm encoder layer: x = norm1(x + attn(x)); x = norm2(x + ff(x)).
        for layer in self.transformer_layers:
            sa = layer.self_attn(x, x, x, need_weights=False)[0]
            x = self.cvit_op.add_cuda(x, sa)
            x = self.cvit_op.layernorm_cuda(x, layer.norm1.weight, layer.norm1.bias, layer.norm1.eps)
            h = self.cvit_op.linear_cuda(x.reshape(-1, self.embed_dim), layer.linear1.weight, layer.linear1.bias)
            h = self.cvit_op.relu_cuda(h)
            ff = self.cvit_op.linear_cuda(h, layer.linear2.weight, layer.linear2.bias).view_as(x)
            x = self.cvit_op.add_cuda(x, ff)
            x = self.cvit_op.layernorm_cuda(x, layer.norm2.weight, layer.norm2.bias, layer.norm2.eps)

        return self.cvit_op.linear_cuda(x[:, 0], self.fc_out.weight, self.fc_out.bias)
