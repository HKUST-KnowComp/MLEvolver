import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

hinge_loss_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// One thread per element: pred * target, targets broadcast over the last dim.
__global__ void mul_broadcast_kernel(const float* pred, const float* targ, float* out,
                                     int64_t size, int64_t cols) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = pred[idx] * targ[idx % cols];
    }
}

// One thread per element: 1 - x.
__global__ void one_minus_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = 1.0f - x[idx];
    }
}

// One thread per element: clamp(x, min=0).
__global__ void clamp_min_zero_kernel(const float* x, float* out, int64_t size) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float v = x[idx];
        out[idx] = v > 0.0f ? v : 0.0f;
    }
}

// One thread per row: sum of the row in double.
__global__ void row_sum_kernel(const float* x, double* row_sum, int64_t rows, int64_t cols) {
    int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        int64_t base = row * cols;
        double acc = 0.0;
        for (int64_t j = 0; j < cols; ++j) {
            acc += (double)x[base + j];
        }
        row_sum[row] = acc;
    }
}

// Single thread: mean over all elements from the per-row sums.
__global__ void mean_kernel(const double* row_sum, float* out, int64_t rows, int64_t total) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double acc = 0.0;
        for (int64_t r = 0; r < rows; ++r) {
            acc += row_sum[r];
        }
        out[0] = (float)(acc / (double)total);
    }
}

torch::Tensor mul_broadcast_cuda(torch::Tensor pred, torch::Tensor targ) {
    pred = pred.contiguous();
    targ = targ.contiguous();
    int64_t cols = pred.size(pred.dim() - 1);
    TORCH_CHECK(targ.numel() == cols, "targets must broadcast over the last dimension");
    auto out = torch::zeros_like(pred);
    int64_t size = pred.numel();
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    mul_broadcast_kernel<<<num_blocks, block_size>>>(
        pred.data_ptr<float>(), targ.data_ptr<float>(), out.data_ptr<float>(), size, cols);
    return out;
}

torch::Tensor one_minus_cuda(torch::Tensor x) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    one_minus_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor clamp_min_zero_cuda(torch::Tensor x) {
    x = x.contiguous();
    auto out = torch::zeros_like(x);
    int64_t size = x.numel();
    const int block_size = 256;
    const int64_t num_blocks = (size + block_size - 1) / block_size;
    clamp_min_zero_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor mean_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t cols = x.size(x.dim() - 1);
    int64_t rows = x.numel() / cols;
    auto row_sum = torch::zeros({rows}, x.options().dtype(torch::kFloat64));
    auto out = torch::zeros({}, x.options());
    const int block_size = 256;
    const int64_t num_blocks = (rows + block_size - 1) / block_size;
    row_sum_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), row_sum.data_ptr<double>(), rows, cols);
    mean_kernel<<<1, 1>>>(row_sum.data_ptr<double>(), out.data_ptr<float>(), rows, x.numel());
    return out;
}
"""

hinge_loss_cpp_source = """
torch::Tensor mul_broadcast_cuda(torch::Tensor pred, torch::Tensor targ);
torch::Tensor one_minus_cuda(torch::Tensor x);
torch::Tensor clamp_min_zero_cuda(torch::Tensor x);
torch::Tensor mean_cuda(torch::Tensor x);
"""

hinge_loss_ops = load_inline(
    name="seed_l1p100_hinge_loss",
    cpp_sources=hinge_loss_cpp_source,
    cuda_sources=hinge_loss_source,
    functions=["mul_broadcast_cuda", "one_minus_cuda", "clamp_min_zero_cuda", "mean_cuda"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()
        self.ops = hinge_loss_ops

    def forward(self, predictions, targets):
        prod = self.ops.mul_broadcast_cuda(predictions, targets)
        margin = self.ops.one_minus_cuda(prod)
        hinge = self.ops.clamp_min_zero_cuda(margin)
        return self.ops.mean_cuda(hinge)
