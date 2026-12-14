import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

bmm_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread per output element C[b, i, j]; sequential loop over K with a double accumulator.
__global__ void bmm_kernel(const float* A, const float* B, float* C,
                           int64_t nb, int64_t M, int64_t K, int64_t N) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = nb * M * N;
    if (idx < total) {
        int64_t j = idx % N;
        int64_t i = (idx / N) % M;
        int64_t b = idx / (M * N);
        const float* a_row = A + b * M * K + i * K;
        const float* b_mat = B + b * K * N;
        double acc = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            acc += (double)a_row[k] * (double)b_mat[k * N + j];
        }
        C[idx] = (float)acc;
    }
}

torch::Tensor bmm_cuda(torch::Tensor A, torch::Tensor B) {
    A = A.contiguous();
    B = B.contiguous();
    int64_t nb = A.size(0);
    int64_t M = A.size(1);
    int64_t K = A.size(2);
    int64_t N = B.size(2);
    auto C = torch::zeros({nb, M, N}, A.options());

    const int block_size = 256;
    const int64_t total = nb * M * N;
    const int64_t num_blocks = (total + block_size - 1) / block_size;

    bmm_kernel<<<num_blocks, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(),
                                           C.data_ptr<float>(), nb, M, K, N);
    return C;
}
"""

bmm_cpp_source = "torch::Tensor bmm_cuda(torch::Tensor A, torch::Tensor B);"

bmm_op = load_inline(
    name="seed_l1p3_bmm",
    cpp_sources=bmm_cpp_source,
    cuda_sources=bmm_source,
    functions=["bmm_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.bmm_op = bmm_op

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return self.bmm_op.bmm_cuda(A, B)
