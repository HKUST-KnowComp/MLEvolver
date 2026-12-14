import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

lstm_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>

__device__ float sigmoid_f(float v) {
    return 1.0f / (1.0f + expf(-v));
}

// One LSTM time step from precomputed gates (B, 4H) in i, f, g, o order.
// One thread per (b, h) element of the new state.
__global__ void lstm_cell_kernel(const float* gates, const float* c_prev, float* h_out, float* c_out,
                                 int64_t nb, int64_t hs) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nb * hs) {
        int64_t b = idx / hs;
        int64_t j = idx % hs;
        const float* g = gates + b * 4 * hs;
        float ig = sigmoid_f(g[j]);
        float fg = sigmoid_f(g[hs + j]);
        float gg = tanhf(g[2 * hs + j]);
        float og = sigmoid_f(g[3 * hs + j]);
        float c = fg * c_prev[idx] + ig * gg;
        c_out[idx] = c;
        h_out[idx] = og * tanhf(c);
    }
}

// out[b, o] = sum_k x[b, k] * w[o, k] + bias[o]. One thread per output element.
__global__ void linear_kernel(const float* x, const float* w, const float* bias, float* out,
                              int64_t nb, int64_t in_f, int64_t out_f) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nb * out_f) {
        int64_t b = idx / out_f;
        int64_t o = idx % out_f;
        double acc = 0.0;
        for (int64_t k = 0; k < in_f; k++) {
            acc += (double)x[b * in_f + k] * (double)w[o * in_f + k];
        }
        out[idx] = (float)(acc + (double)bias[o]);
    }
}

std::vector<torch::Tensor> lstm_cell_cuda(torch::Tensor gates, torch::Tensor c_prev) {
    gates = gates.contiguous();
    c_prev = c_prev.contiguous();
    int64_t nb = c_prev.size(0);
    int64_t hs = c_prev.size(1);
    auto h_out = torch::zeros_like(c_prev);
    auto c_out = torch::zeros_like(c_prev);
    const int block_size = 256;
    const int64_t num_blocks = (nb * hs + block_size - 1) / block_size;
    lstm_cell_kernel<<<num_blocks, block_size>>>(gates.data_ptr<float>(), c_prev.data_ptr<float>(),
                                                 h_out.data_ptr<float>(), c_out.data_ptr<float>(), nb, hs);
    return {h_out, c_out};
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    x = x.contiguous();
    w = w.contiguous();
    bias = bias.contiguous();
    int64_t nb = x.size(0);
    int64_t in_f = x.size(1);
    int64_t out_f = w.size(0);
    auto out = torch::zeros({nb, out_f}, x.options());
    const int block_size = 256;
    const int64_t num_blocks = (nb * out_f + block_size - 1) / block_size;
    linear_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), w.data_ptr<float>(), bias.data_ptr<float>(),
                                              out.data_ptr<float>(), nb, in_f, out_f);
    return out;
}
"""

lstm_cpp_source = """
#include <vector>
std::vector<torch::Tensor> lstm_cell_cuda(torch::Tensor gates, torch::Tensor c_prev);
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);
"""

lstm_op = load_inline(
    name="seed_l3p35_lstm",
    cpp_sources=lstm_cpp_source,
    cuda_sources=lstm_source,
    functions=["lstm_cell_cuda", "linear_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.0):
        super(ModelNew, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout, bidirectional=False)
        self.fc = nn.Linear(hidden_size, output_size)
        self.lstm_op = lstm_op

    def forward(self, x, h0=None, c0=None):
        nb = x.size(0)

        if h0 is None:
            h0 = torch.randn(self.num_layers, nb, self.hidden_size, device=x.device)
        if c0 is None:
            c0 = torch.randn(self.num_layers, nb, self.hidden_size, device=x.device)

        # Layer by layer: gate GEMMs in torch, cell update in a CUDA kernel per time step.
        seq = x
        steps = x.size(1)
        for layer in range(self.num_layers):
            w_ih = getattr(self.lstm, f"weight_ih_l{layer}")
            w_hh = getattr(self.lstm, f"weight_hh_l{layer}")
            b_ih = getattr(self.lstm, f"bias_ih_l{layer}")
            b_hh = getattr(self.lstm, f"bias_hh_l{layer}")
            x_gates = torch.matmul(seq, w_ih.t()) + b_ih
            h = h0[layer]
            c = c0[layer]
            outs = []
            for t in range(steps):
                gates = x_gates[:, t, :] + torch.addmm(b_hh, h, w_hh.t())
                h, c = self.lstm_op.lstm_cell_cuda(gates, c)
                outs.append(h)
            seq = torch.stack(outs, dim=1)

        out = self.lstm_op.linear_cuda(seq[:, -1, :], self.fc.weight, self.fc.bias)
        return out
