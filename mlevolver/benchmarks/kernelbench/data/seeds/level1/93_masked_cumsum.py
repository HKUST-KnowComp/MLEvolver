import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

masked_cumsum_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread per scan line; sequential inclusive prefix sum of x * mask.
__global__ void masked_cumsum_kernel(const float* x, const float* mask, float* out,
                                     int64_t outer, int64_t len, int64_t inner) {
    int64_t line = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (line < outer * inner) {
        int64_t o = line / inner;
        int64_t i = line % inner;
        int64_t base = o * len * inner + i;
        float acc = 0.0f;
        for (int64_t j = 0; j < len; ++j) {
            int64_t idx = base + j * inner;
            acc += x[idx] * mask[idx];
            out[idx] = acc;
        }
    }
}

torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int64_t axis) {
    x = x.contiguous();
    mask = mask.to(x.scalar_type()).contiguous();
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
    masked_cumsum_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), mask.data_ptr<float>(), out.data_ptr<float>(), outer, len, inner);
    return out;
}
"""

masked_cumsum_cpp_source = "torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int64_t axis);"

masked_cumsum_op = load_inline(
    name="seed_l1p93_masked_cumsum",
    cpp_sources=masked_cumsum_cpp_source,
    cuda_sources=masked_cumsum_source,
    functions=["masked_cumsum_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.masked_cumsum_op = masked_cumsum_op

    def forward(self, x, mask):
        axis = self.dim % x.dim()
        return self.masked_cumsum_op.masked_cumsum_cuda(x, mask, axis)
