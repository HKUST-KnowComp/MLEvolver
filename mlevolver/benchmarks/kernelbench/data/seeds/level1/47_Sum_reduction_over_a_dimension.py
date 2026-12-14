import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

sum_rows_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread per row; sequential loop over the row.
__global__ void sum_rows_kernel(const float* x, float* out, int64_t rows, int64_t len) {
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        const float* src = x + row * len;
        float acc = 0.0f;
        for (int64_t r = 0; r < len; r++) {
            acc += src[r];
        }
        out[row] = acc;
    }
}

torch::Tensor sum_rows_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t len = x.size(-1);
    int64_t rows = x.numel() / len;
    auto out = torch::zeros({rows}, x.options());

    const int block_size = 256;
    int64_t num_blocks = (rows + block_size - 1) / block_size;
    sum_rows_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), rows, len);

    return out;
}
"""

sum_rows_cpp_source = "torch::Tensor sum_rows_cuda(torch::Tensor x);"

sum_rows_op = load_inline(
    name="seed_l1p47_sum_rows",
    cpp_sources=sum_rows_cpp_source,
    cuda_sources=sum_rows_source,
    functions=["sum_rows_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.sum_rows_op = sum_rows_op

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = self.dim if self.dim >= 0 else self.dim + x.dim()
        # Move the reduced dimension last so each row is contiguous.
        xt = x.movedim(d, -1).contiguous()
        out_shape = list(x.shape)
        out_shape[d] = 1
        return self.sum_rows_op.sum_rows_cuda(xt).view(out_shape)
