import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

mlp_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// out[m, n] = sum_k x[m, k] * w[n, k] + bias[n]. One thread per output element;
// consecutive threads take consecutive rows m of the same output column n.
__global__ void linear_kernel(const float* x, const float* w, const float* bias, float* out,
                              int64_t rows, int64_t in_f, int64_t out_f) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * out_f) {
        int64_t n = idx / rows;
        int64_t m = idx % rows;
        double acc = 0.0;
        for (int64_t k = 0; k < in_f; k++) {
            acc += (double)(x[m * in_f + k] * w[n * in_f + k]);
        }
        out[m * out_f + n] = (float)(acc + (double)bias[n]);
    }
}

// out = max(x, 0). One thread per element.
__global__ void relu_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fmaxf(x[idx], 0.0f);
    }
}

torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    x = x.contiguous();
    w = w.contiguous();
    bias = bias.contiguous();
    int64_t rows = x.size(0);
    int64_t in_f = x.size(1);
    int64_t out_f = w.size(0);
    auto out = torch::zeros({rows, out_f}, x.options());
    const int block_size = 256;
    const int64_t num_blocks = (rows * out_f + block_size - 1) / block_size;
    linear_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), w.data_ptr<float>(), bias.data_ptr<float>(),
                                              out.data_ptr<float>(), rows, in_f, out_f);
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
"""

mlp_cpp_source = """
torch::Tensor linear_cuda(torch::Tensor x, torch::Tensor w, torch::Tensor bias);
torch::Tensor relu_cuda(torch::Tensor x);
"""

mlp_op = load_inline(
    name="seed_l3p2_mlp",
    cpp_sources=mlp_cpp_source,
    cuda_sources=mlp_source,
    functions=["linear_cuda", "relu_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_layer_sizes, output_size):
        super(ModelNew, self).__init__()

        layers = []
        current_input_size = input_size

        for hidden_size in hidden_layer_sizes:
            layers.append(nn.Linear(current_input_size, hidden_size))
            layers.append(nn.ReLU())
            current_input_size = hidden_size

        layers.append(nn.Linear(current_input_size, output_size))

        self.network = nn.Sequential(*layers)
        self.mlp_op = mlp_op

    def forward(self, x):
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                x = self.mlp_op.linear_cuda(x, layer.weight, layer.bias)
            else:
                x = self.mlp_op.relu_cuda(x)
        return x
