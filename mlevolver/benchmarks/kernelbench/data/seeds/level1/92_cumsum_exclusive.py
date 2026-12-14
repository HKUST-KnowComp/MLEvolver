import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cumsum_exclusive_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread per scan line; sequential exclusive prefix sum along the scan dimension.
__global__ void cumsum_exclusive_kernel(const float* x, float* out,
                                        int64_t outer, int64_t len, int64_t inner) {
    int64_t line = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (line < outer * inner) {
        int64_t o = line / inner;
        int64_t i = line % inner;
        int64_t base = o * len * inner + i;
        float acc = 0.0f;
        out[base] = 0.0f;
        for (int64_t j = 1; j < len; ++j) {
            acc += x[base + (j - 1) * inner];
            out[base + j * inner] = acc;
        }
    }
}

torch::Tensor cumsum_exclusive_cuda(torch::Tensor x, int64_t axis) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t outer = 1;
    for (int64_t d = 0; d < axis; ++d) outer *= x.size(d);
    int64_t len = x.size(axis);
    int64_t inner = 1;
    for (int64_t d = axis + 1; d < x.dim(); ++d) inner *= x.size(d);

    int64_t lines = outer * inner;
    if (lines == 0 || len == 0) return out;
    const int block_size = 256;
    const int64_t num_blocks = (lines + block_size - 1) / block_size;
    cumsum_exclusive_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), outer, len, inner);
    return out;
}
"""

cumsum_exclusive_cpp_source = "torch::Tensor cumsum_exclusive_cuda(torch::Tensor x, int64_t axis);"

cumsum_exclusive_op = load_inline(
    name="seed_l1p92_cumsum_exclusive",
    cpp_sources=cumsum_exclusive_cpp_source,
    cuda_sources=cumsum_exclusive_source,
    functions=["cumsum_exclusive_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.cumsum_exclusive_op = cumsum_exclusive_op

    def forward(self, x):
        axis = self.dim % x.dim()
        return self.cumsum_exclusive_op.cumsum_exclusive_cuda(x, axis)
