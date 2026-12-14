import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

matmul_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread per output element C[i, j]; sequential loop over K with a double accumulator.
__global__ void matmul_kernel(const float* A, const float* B, float* C,
                              int64_t M, int64_t K, int64_t N) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * N) {
        int64_t i = idx / N;
        int64_t j = idx % N;
        double acc = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            acc += (double)A[i * K + k] * (double)B[k * N + j];
        }
        C[idx] = (float)acc;
    }
}

torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B) {
    A = A.contiguous();
    B = B.contiguous();
    int64_t M = A.size(0);
    int64_t K = A.size(1);
    int64_t N = B.size(1);
    auto C = torch::zeros({M, N}, A.options());

    const int block_size = 256;
    const int64_t num_blocks = (M * N + block_size - 1) / block_size;

    matmul_kernel<<<num_blocks, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(),
                                              C.data_ptr<float>(), M, K, N);
    return C;
}
"""

matmul_cpp_source = "torch::Tensor matmul_cuda(torch::Tensor A, torch::Tensor B);"

matmul_op = load_inline(
    name="seed_l1p13_matmul",
    cpp_sources=matmul_cpp_source,
    cuda_sources=matmul_source,
    functions=["matmul_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.matmul_op = matmul_op

    def forward(self, A, B):
        return self.matmul_op.matmul_cuda(A, B)
