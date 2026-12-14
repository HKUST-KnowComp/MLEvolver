import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

gpt_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// LayerNorm over the last dim. One thread per row.
__global__ void layernorm_kernel(const float* x, const float* w, const float* b, float* out,
                                 int64_t rows, int64_t cols, float eps) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* xr = x + r * cols;
        float* orow = out + r * cols;
        double s = 0.0;
        for (int64_t j = 0; j < cols; j++) {
            s += (double)xr[j];
        }
        double mean = s / (double)cols;
        double v = 0.0;
        for (int64_t j = 0; j < cols; j++) {
            double d = (double)xr[j] - mean;
            v += d * d;
        }
        float rstd = (float)(1.0 / sqrt(v / (double)cols + (double)eps));
        float meanf = (float)mean;
        for (int64_t j = 0; j < cols; j++) {
            orow[j] = (xr[j] - meanf) * rstd * w[j] + b[j];
        }
    }
}

// out = x * s. One thread per element.
__global__ void scale_kernel(const float* x, float s, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] * s;
    }
}

// Causal mask on (N, T, T) scores: -inf where mask[i, j] == 0. One thread per element.
__global__ void causal_mask_kernel(const float* x, const float* mask, float* out,
                                   int64_t size, int64_t t, int64_t max_t) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int64_t j = idx % t;
        int64_t i = (idx / t) % t;
        out[idx] = (mask[i * max_t + j] == 0.0f) ? -INFINITY : x[idx];
    }
}

// Softmax over each row. One thread per row.
__global__ void softmax_rows_kernel(const float* x, float* out, int64_t rows, int64_t cols) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* xr = x + r * cols;
        float* orow = out + r * cols;
        float m = xr[0];
        for (int64_t j = 1; j < cols; j++) {
            m = fmaxf(m, xr[j]);
        }
        double s = 0.0;
        for (int64_t j = 0; j < cols; j++) {
            s += (double)expf(xr[j] - m);
        }
        float sf = (float)s;
        for (int64_t j = 0; j < cols; j++) {
            orow[j] = expf(xr[j] - m) / sf;
        }
    }
}

// NewGELU: 0.5 * x * (1 + tanh(c * (x + 0.044715 * x^3))). One thread per element.
__global__ void gelu_kernel(const float* x, float c, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float v = x[idx];
        float inner = c * (v + 0.044715f * powf(v, 3.0f));
        out[idx] = (0.5f * v) * (1.0f + tanhf(inner));
    }
}

// out = a + b. One thread per element.
__global__ void add_kernel(const float* a, const float* b, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

torch::Tensor layernorm_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b, double eps) {
    x = x.contiguous();
    w = w.contiguous();
    b = b.contiguous();
    int64_t cols = x.size(-1);
    int64_t rows = x.numel() / cols;
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int64_t num_blocks = (rows + block_size - 1) / block_size;
    layernorm_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(),
                                                 out.data_ptr<float>(), rows, cols, (float)eps);
    return out;
}

torch::Tensor scale_cuda(torch::Tensor x, double s) {
    x = x.contiguous();
    auto size = x.numel();
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    scale_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), (float)s, out.data_ptr<float>(), size);
    return out;
}

torch::Tensor causal_mask_cuda(torch::Tensor x, torch::Tensor mask) {
    x = x.contiguous();
    mask = mask.contiguous();
    auto size = x.numel();
    int64_t t = x.size(-1);
    int64_t max_t = mask.size(-1);
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    causal_mask_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), mask.data_ptr<float>(),
                                                   out.data_ptr<float>(), size, t, max_t);
    return out;
}

torch::Tensor softmax_rows_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t cols = x.size(-1);
    int64_t rows = x.numel() / cols;
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int64_t num_blocks = (rows + block_size - 1) / block_size;
    softmax_rows_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    return out;
}

torch::Tensor gelu_cuda(torch::Tensor x, double c) {
    x = x.contiguous();
    auto size = x.numel();
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    gelu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), (float)c, out.data_ptr<float>(), size);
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
"""

gpt_cpp_source = """
torch::Tensor layernorm_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor b, double eps);
torch::Tensor scale_cuda(torch::Tensor x, double s);
torch::Tensor causal_mask_cuda(torch::Tensor x, torch::Tensor mask);
torch::Tensor softmax_rows_cuda(torch::Tensor x);
torch::Tensor gelu_cuda(torch::Tensor x, double c);
torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b);
"""

gpt_op = load_inline(
    name="seed_l3p44_gpt_block",
    cpp_sources=gpt_cpp_source,
    cuda_sources=gpt_source,
    functions=["layernorm_cuda", "scale_cuda", "causal_mask_cuda", "softmax_rows_cuda", "gelu_cuda", "add_cuda"],
    verbose=False,
)


class NewGELU(nn.Module):
    def __init__(self):
        super(NewGELU, self).__init__()

    def forward(self, x):
        return gpt_op.gelu_cuda(x, math.sqrt(2.0 / math.pi))


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        assert n_embd % n_head == 0
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(attn_pdrop)
        self.resid_dropout = nn.Dropout(resid_pdrop)
        self.register_buffer("bias", torch.tril(torch.ones(max_seqlen, max_seqlen))
                                     .view(1, 1, max_seqlen, max_seqlen))
        self.n_head = n_head
        self.n_embd = n_embd

    def forward(self, x):
        B, T, C = x.size()

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        att = q @ k.transpose(-2, -1)
        att = gpt_op.scale_cuda(att, 1.0 / math.sqrt(k.size(-1)))
        att = gpt_op.causal_mask_cuda(att, self.bias)
        att = gpt_op.softmax_rows_cuda(att)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        y = self.resid_dropout(self.c_proj(y))
        return y


class ModelNew(nn.Module):
    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.ModuleDict(dict(
            c_fc=nn.Linear(n_embd, 4 * n_embd),
            c_proj=nn.Linear(4 * n_embd, n_embd),
            act=NewGELU(),
            dropout=nn.Dropout(resid_pdrop),
        ))

    def forward(self, x):
        m = self.mlp
        h = gpt_op.layernorm_cuda(x, self.ln_1.weight, self.ln_1.bias, self.ln_1.eps)
        x = gpt_op.add_cuda(x, self.attn(h))
        h = gpt_op.layernorm_cuda(x, self.ln_2.weight, self.ln_2.bias, self.ln_2.eps)
        h = m.dropout(m.c_proj(m.act(m.c_fc(h))))
        x = gpt_op.add_cuda(x, h)
        return x
