import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

triplet_loss_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread per row: L2 distances ||a - p + eps|| and ||a - n + eps||, then the hinge.
__global__ void triplet_row_kernel(const float* a, const float* p, const float* n,
                                   float* row_loss, int64_t rows, int64_t cols,
                                   float margin, float eps) {
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        int64_t base = row * cols;
        float sum_ap = 0.0f;
        float sum_an = 0.0f;
        for (int64_t j = 0; j < cols; ++j) {
            float dap = a[base + j] - p[base + j] + eps;
            float dan = a[base + j] - n[base + j] + eps;
            sum_ap += dap * dap;
            sum_an += dan * dan;
        }
        float d_ap = sqrtf(sum_ap);
        float d_an = sqrtf(sum_an);
        row_loss[row] = fmaxf(margin + d_ap - d_an, 0.0f);
    }
}

// Single thread: mean over the per-row losses.
__global__ void mean_kernel(const float* row_loss, float* out, int64_t rows) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double acc = 0.0;
        for (int64_t r = 0; r < rows; ++r) {
            acc += (double)row_loss[r];
        }
        out[0] = (float)(acc / (double)rows);
    }
}

torch::Tensor triplet_loss_cuda(torch::Tensor a, torch::Tensor p, torch::Tensor n, double margin) {
    a = a.contiguous();
    p = p.contiguous();
    n = n.contiguous();
    int64_t rows = a.size(0);
    int64_t cols = a.numel() / rows;
    auto row_loss = torch::zeros({rows}, a.options());
    auto out = torch::zeros({}, a.options());

    const int block_size = 256;
    const int64_t num_blocks = (rows + block_size - 1) / block_size;
    triplet_row_kernel<<<num_blocks, block_size>>>(
        a.data_ptr<float>(), p.data_ptr<float>(), n.data_ptr<float>(),
        row_loss.data_ptr<float>(), rows, cols, (float)margin, 1e-6f);
    mean_kernel<<<1, 1>>>(row_loss.data_ptr<float>(), out.data_ptr<float>(), rows);
    return out;
}
"""

triplet_loss_cpp_source = "torch::Tensor triplet_loss_cuda(torch::Tensor a, torch::Tensor p, torch::Tensor n, double margin);"

triplet_loss_op = load_inline(
    name="seed_l1p99_triplet_margin_loss",
    cpp_sources=triplet_loss_cpp_source,
    cuda_sources=triplet_loss_source,
    functions=["triplet_loss_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, margin=1.0):
        super(ModelNew, self).__init__()
        self.margin = float(margin)
        self.triplet_loss_op = triplet_loss_op

    def forward(self, anchor, positive, negative):
        return self.triplet_loss_op.triplet_loss_cuda(anchor, positive, negative, self.margin)
