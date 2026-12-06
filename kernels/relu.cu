#include "cuda_utils.cuh"
#include "kernels.cuh"

// CUDA in one paragraph: a kernel is a function that runs on the GPU in thousands of
// threads at once. Threads are grouped into blocks, and blocks form a grid. Every
// thread can ask "who am I?" through built-ins:
//   threadIdx.x : my position inside my block
//   blockIdx.x  : which block I am in
//   blockDim.x  : how many threads per block
// So a thread's global index is blockIdx.x * blockDim.x + threadIdx.x. For an
// element-wise op we give each thread exactly one element.

constexpr int RELU_BLOCK = 256;  // threads per block (a multiple of 32, the warp size)

__global__ void relu_forward_kernel(const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // my element
    // The grid is rounded up to whole blocks, so the last block may have extra threads.
    if (i < n) {
        y[i] = (x[i] > 0.0f) ? x[i] : 0.0f;
    }
}

__global__ void relu_backward_kernel(const float* x, const float* dy, float* dx, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dx[i] = (x[i] > 0.0f) ? dy[i] : 0.0f;
    }
}

void relu_forward_gpu(const float* x, float* y, int n) {
    if (n <= 0) return;
    relu_forward_kernel<<<ceil_div(n, RELU_BLOCK), RELU_BLOCK>>>(x, y, n);
    CUDA_CHECK_LAST();  // catches bad launch configs; async errors surface at the next sync
}

void relu_backward_gpu(const float* x, const float* dy, float* dx, int n) {
    if (n <= 0) return;
    relu_backward_kernel<<<ceil_div(n, RELU_BLOCK), RELU_BLOCK>>>(x, dy, dx, n);
    CUDA_CHECK_LAST();
}
