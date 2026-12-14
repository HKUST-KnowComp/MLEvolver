import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

netvlad_source = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// Softmax over each row of a (rows, cols) matrix. One thread per row.
__global__ void softmax_rows_kernel(const float* x, float* out, int64_t rows, int64_t cols) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* xr = x + r * cols;
        float* orow = out + r * cols;
        float m = xr[0];
        for (int64_t j = 1; j < cols; j++) {
            m = fmaxf(m, xr[j]);
        }
        float s = 0.0f;
        for (int64_t j = 0; j < cols; j++) {
            s += expf(xr[j] - m);
        }
        for (int64_t j = 0; j < cols; j++) {
            orow[j] = expf(xr[j] - m) / s;
        }
    }
}

// Sum of a (B, N, K) tensor over N -> (B, 1, K). One thread per (b, k).
__global__ void sum_over_n_kernel(const float* a, float* out, int64_t nb, int64_t n, int64_t k) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nb * k) {
        int64_t b = idx / k;
        int64_t c = idx % k;
        double s = 0.0;
        for (int64_t i = 0; i < n; i++) {
            s += (double)a[(b * n + i) * k + c];
        }
        out[idx] = (float)s;
    }
}

// a[b, d, k] = a_sum[b, k] * c2[d, k]. One thread per output element.
__global__ void scale_clusters_kernel(const float* a_sum, const float* c2, float* out,
                                      int64_t nb, int64_t d, int64_t k) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nb * d * k) {
        int64_t c = idx % k;
        int64_t j = (idx / k) % d;
        int64_t b = idx / (k * d);
        out[idx] = a_sum[b * k + c] * c2[j * k + c];
    }
}

// out[b, d, k] = v[b, k, d] - a[b, d, k]. One thread per output element.
__global__ void sub_transposed_kernel(const float* v, const float* a, float* out,
                                      int64_t nb, int64_t d, int64_t k) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nb * d * k) {
        int64_t c = idx % k;
        int64_t j = (idx / k) % d;
        int64_t b = idx / (k * d);
        out[idx] = v[(b * k + c) * d + j] - a[idx];
    }
}

// L2 normalize a (B, D, K) tensor over D. One thread per (b, k).
__global__ void normalize_dim1_kernel(const float* x, float* out, int64_t nb, int64_t d, int64_t k) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nb * k) {
        int64_t b = idx / k;
        int64_t c = idx % k;
        double ss = 0.0;
        for (int64_t j = 0; j < d; j++) {
            double v = (double)x[(b * d + j) * k + c];
            ss += v * v;
        }
        float nrm = fmaxf((float)sqrt(ss), 1e-12f);
        for (int64_t j = 0; j < d; j++) {
            int64_t p = (b * d + j) * k + c;
            out[p] = x[p] / nrm;
        }
    }
}

// L2 normalize each row of a (rows, cols) matrix. One thread per row.
__global__ void normalize_rows_kernel(const float* x, float* out, int64_t rows, int64_t cols) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* xr = x + r * cols;
        float* orow = out + r * cols;
        double ss = 0.0;
        for (int64_t j = 0; j < cols; j++) {
            double v = (double)xr[j];
            ss += v * v;
        }
        float nrm = fmaxf((float)sqrt(ss), 1e-12f);
        for (int64_t j = 0; j < cols; j++) {
            orow[j] = xr[j] / nrm;
        }
    }
}

torch::Tensor softmax_rows_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t rows = x.size(0);
    int64_t cols = x.size(1);
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int64_t num_blocks = (rows + block_size - 1) / block_size;
    softmax_rows_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    return out;
}

torch::Tensor sum_over_n_cuda(torch::Tensor a) {
    a = a.contiguous();
    int64_t nb = a.size(0);
    int64_t n = a.size(1);
    int64_t k = a.size(2);
    auto out = torch::zeros({nb, 1, k}, a.options());
    const int block_size = 256;
    const int64_t num_blocks = (nb * k + block_size - 1) / block_size;
    sum_over_n_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), out.data_ptr<float>(), nb, n, k);
    return out;
}

torch::Tensor scale_clusters_cuda(torch::Tensor a_sum, torch::Tensor c2) {
    a_sum = a_sum.contiguous();
    c2 = c2.contiguous();
    int64_t nb = a_sum.size(0);
    int64_t k = a_sum.size(2);
    int64_t d = c2.size(1);
    auto out = torch::zeros({nb, d, k}, a_sum.options());
    const int block_size = 256;
    const int64_t num_blocks = (nb * d * k + block_size - 1) / block_size;
    scale_clusters_kernel<<<num_blocks, block_size>>>(a_sum.data_ptr<float>(), c2.data_ptr<float>(),
                                                      out.data_ptr<float>(), nb, d, k);
    return out;
}

torch::Tensor sub_transposed_cuda(torch::Tensor v, torch::Tensor a) {
    v = v.contiguous();
    a = a.contiguous();
    int64_t nb = a.size(0);
    int64_t d = a.size(1);
    int64_t k = a.size(2);
    auto out = torch::zeros_like(a);
    const int block_size = 256;
    const int64_t num_blocks = (nb * d * k + block_size - 1) / block_size;
    sub_transposed_kernel<<<num_blocks, block_size>>>(v.data_ptr<float>(), a.data_ptr<float>(),
                                                      out.data_ptr<float>(), nb, d, k);
    return out;
}

torch::Tensor normalize_dim1_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t nb = x.size(0);
    int64_t d = x.size(1);
    int64_t k = x.size(2);
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int64_t num_blocks = (nb * k + block_size - 1) / block_size;
    normalize_dim1_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), nb, d, k);
    return out;
}

torch::Tensor normalize_rows_cuda(torch::Tensor x) {
    x = x.contiguous();
    int64_t rows = x.size(0);
    int64_t cols = x.size(1);
    auto out = torch::zeros_like(x);
    const int block_size = 256;
    const int64_t num_blocks = (rows + block_size - 1) / block_size;
    normalize_rows_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    return out;
}
"""

netvlad_cpp_source = """
torch::Tensor softmax_rows_cuda(torch::Tensor x);
torch::Tensor sum_over_n_cuda(torch::Tensor a);
torch::Tensor scale_clusters_cuda(torch::Tensor a_sum, torch::Tensor c2);
torch::Tensor sub_transposed_cuda(torch::Tensor v, torch::Tensor a);
torch::Tensor normalize_dim1_cuda(torch::Tensor x);
torch::Tensor normalize_rows_cuda(torch::Tensor x);
"""

netvlad_op = load_inline(
    name="seed_l3p47_netvlad",
    cpp_sources=netvlad_cpp_source,
    cuda_sources=netvlad_source,
    functions=[
        "softmax_rows_cuda",
        "sum_over_n_cuda",
        "scale_clusters_cuda",
        "sub_transposed_cuda",
        "normalize_dim1_cuda",
        "normalize_rows_cuda",
    ],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, cluster_size, feature_size, ghost_clusters):
        super(ModelNew, self).__init__()

        self.feature_size = feature_size
        self.cluster_size = cluster_size
        self.ghost_clusters = ghost_clusters

        init_sc = (1 / math.sqrt(feature_size))
        clusters = cluster_size + ghost_clusters

        self.clusters = nn.Parameter(init_sc * torch.randn(feature_size, clusters))
        self.batch_norm = nn.BatchNorm1d(clusters)
        self.clusters2 = nn.Parameter(init_sc * torch.randn(1, feature_size, cluster_size))
        self.out_dim = self.cluster_size * feature_size
        self.netvlad_op = netvlad_op

    def forward(self, x, mask=None):
        max_sample = x.size()[1]
        x = x.view(-1, self.feature_size)

        assignment = torch.matmul(x, self.clusters)
        assignment = self.batch_norm(assignment)

        assignment = self.netvlad_op.softmax_rows_cuda(assignment)
        assignment = assignment[:, :self.cluster_size]
        assignment = assignment.contiguous().view(-1, max_sample, self.cluster_size)
        a_sum = self.netvlad_op.sum_over_n_cuda(assignment)
        a = self.netvlad_op.scale_clusters_cuda(a_sum, self.clusters2)

        assignment = assignment.transpose(1, 2)

        x = x.view(-1, max_sample, self.feature_size)
        vlad = torch.matmul(assignment, x)
        vlad = self.netvlad_op.sub_transposed_cuda(vlad, a)

        vlad = self.netvlad_op.normalize_dim1_cuda(vlad)

        vlad = vlad.reshape(-1, self.cluster_size * self.feature_size)
        vlad = self.netvlad_op.normalize_rows_cuda(vlad)
        return vlad
