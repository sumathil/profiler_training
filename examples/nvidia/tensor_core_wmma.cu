#include <cuda_runtime.h>
#include <mma.h>
#include <nvtx3/nvToolsExt.h>

#include "utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

using namespace nvcuda;

namespace {
constexpr uint32_t kColorMemcpyH2D = 0xFF1E88E5;      // Blue
constexpr uint32_t kColorMemcpyD2H = 0xFF43A047;      // Green
constexpr uint32_t kColorKernelWMMA = 0xFFE53935;     // Red
constexpr uint32_t kColorKernelNaive = 0xFFFFA726;    // Orange
constexpr uint32_t kColorKernelWarmup = 0xFF8E24AA;   // Purple
constexpr uint32_t kColorMarker = 0xFFFF00FF;         // Magenta
constexpr uint32_t kColorRange = 0xFF00FFFF;          // Cyan

// WMMA tile dimensions
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

// NVTX Push/Pop RAII wrapper
class NvtxScopedRange {
 public:
  NvtxScopedRange(const char *name, uint32_t color) {
    nvtxEventAttributes_t attr{};
    attr.version = NVTX_VERSION;
    attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    attr.colorType = NVTX_COLOR_ARGB;
    attr.color = color;
    attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
    attr.message.ascii = name;
    nvtxRangePushEx(&attr);
  }

  ~NvtxScopedRange() {
    nvtxRangePop();
  }
};

// NVTX Marker helper
void nvtxMarker(const char *name, uint32_t color) {
  nvtxEventAttributes_t attr{};
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.colorType = NVTX_COLOR_ARGB;
  attr.color = color;
  attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
  attr.message.ascii = name;
  nvtxMarkEx(&attr);
}

}  // namespace

// Naive matrix multiplication for comparison
__global__ void matmulNaive(const half *a, const half *b, float *c, int M, int N, int K) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (row < M && col < N) {
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
      sum += __half2float(a[row * K + k]) * __half2float(b[k * N + col]);
    }
    c[row * N + col] = sum;
  }
}

// Tensor Core matrix multiplication using WMMA API
// Computes C = A * B where A is MxK, B is KxN, C is MxN
// Uses half precision (FP16) for inputs and float (FP32) for accumulation
__global__ void matmulWMMA(const half *a, const half *b, float *c, int M, int N, int K) {
  // Warp and lane identification
  int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
  int warpN = (blockIdx.y * blockDim.y + threadIdx.y);

  // Declare the fragments
  wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
  wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc_frag;

  // Initialize the output to zero
  wmma::fill_fragment(acc_frag, 0.0f);

  // Tile offsets
  int aRow = warpM * WMMA_M;
  int bCol = warpN * WMMA_N;

  // Bounds check
  if (aRow >= M || bCol >= N) return;

  // Loop over K dimension in WMMA_K-sized tiles
  for (int i = 0; i < K; i += WMMA_K) {
    int aCol = i;
    int bRow = i;

    // Bounds check
    if (aCol >= K) break;

    // Load the inputs
    wmma::load_matrix_sync(a_frag, a + aRow * K + aCol, K);
    wmma::load_matrix_sync(b_frag, b + bRow * N + bCol, N);

    // Perform the matrix multiplication using Tensor Cores
    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
  }

  // Store the output
  wmma::store_matrix_sync(c + aRow * N + bCol, acc_frag, N, wmma::mem_row_major);
}

// Check if GPU supports Tensor Cores
bool checkTensorCoreSupport() {
  int device;
  CHECK_CUDA(cudaGetDevice(&device));

  cudaDeviceProp prop;
  CHECK_CUDA(cudaGetDeviceProperties(&prop, device));

  // Tensor Cores are available on compute capability 7.0+ (Volta and later)
  // SM 7.0: Volta (V100)
  // SM 7.5: Turing (RTX 20xx, T4)
  // SM 8.0: Ampere (A100)
  // SM 8.6: Ampere (RTX 30xx)
  // SM 8.9: Ada Lovelace (RTX 40xx)
  // SM 9.0: Hopper (H100)
  bool hasTensorCores = (prop.major >= 7);

  std::cout << "Device: " << prop.name << "\n";
  std::cout << "Compute Capability: " << prop.major << "." << prop.minor << "\n";
  std::cout << "Tensor Core Support: " << (hasTensorCores ? "Yes" : "No") << "\n\n";

  return hasTensorCores;
}

double benchmarkWMMA(const half *d_a, const half *d_b, float *d_c,
                     int M, int N, int K, int iterations) {
  // Each warp handles a 16x16 tile
  dim3 blockDim(128);  // 4 warps per block
  dim3 gridDim((M + WMMA_M - 1) / WMMA_M, (N + WMMA_N - 1) / WMMA_N);

  // Warmup
  {
    NvtxScopedRange warmupRange("WMMA_Warmup", kColorKernelWarmup);
    for (int i = 0; i < 3; ++i) {
      matmulWMMA<<<gridDim, blockDim>>>(d_a, d_b, d_c, M, N, K);
    }
  }
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());

  nvtxMarker("WMMA Warmup Complete", kColorMarker);

  // Timed runs
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));

  CHECK_CUDA(cudaEventRecord(start));
  {
    NvtxScopedRange timedRange("WMMA_Timed_Runs", kColorKernelWMMA);
    for (int i = 0; i < iterations; ++i) {
      if (i % 10 == 0) {
        char markerName[64];
        snprintf(markerName, sizeof(markerName), "WMMA_iteration_%d", i);
        nvtxMarker(markerName, kColorMarker);
      }
      matmulWMMA<<<gridDim, blockDim>>>(d_a, d_b, d_c, M, N, K);
    }
  }
  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaEventSynchronize(stop));

  float elapsedMs = elapsed(start, stop);
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));

  return static_cast<double>(elapsedMs) / static_cast<double>(iterations);
}

double benchmarkNaive(const half *d_a, const half *d_b, float *d_c,
                      int M, int N, int K, int iterations) {
  dim3 blockDim(16, 16);
  dim3 gridDim((N + blockDim.x - 1) / blockDim.x, (M + blockDim.y - 1) / blockDim.y);

  // Warmup
  {
    NvtxScopedRange warmupRange("Naive_Warmup", kColorKernelWarmup);
    for (int i = 0; i < 3; ++i) {
      matmulNaive<<<gridDim, blockDim>>>(d_a, d_b, d_c, M, N, K);
    }
  }
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());

  // Timed runs
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));

  CHECK_CUDA(cudaEventRecord(start));
  {
    NvtxScopedRange timedRange("Naive_Timed_Runs", kColorKernelNaive);
    for (int i = 0; i < iterations; ++i) {
      matmulNaive<<<gridDim, blockDim>>>(d_a, d_b, d_c, M, N, K);
    }
  }
  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaEventSynchronize(stop));

  float elapsedMs = elapsed(start, stop);
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));

  return static_cast<double>(elapsedMs) / static_cast<double>(iterations);
}

double gflopsFromMs(int M, int N, int K, double avgMs) {
  double seconds = avgMs / 1e3;
  // 2*M*N*K operations for matrix multiplication
  return (2.0 * M * N * K) / (seconds * 1e9);
}

bool validateOutput(const std::vector<float> &out, float expected, float tolerance = 0.1f) {
  NvtxScopedRange validationRange("Output_Validation", kColorRange);

  int errors = 0;
  for (size_t i = 0; i < out.size(); ++i) {
    if (std::fabs(out[i] - expected) > tolerance) {
      if (errors < 10) {  // Only print first 10 errors
        std::cerr << "Validation error at index " << i
                  << ": got " << out[i]
                  << ", expected " << expected
                  << " (diff: " << std::fabs(out[i] - expected) << ")" << std::endl;
      }
      errors++;
    }
  }

  if (errors > 0) {
    std::cerr << "Total validation errors: " << errors << " / " << out.size() << std::endl;
    return false;
  }
  return true;
}

int main(int argc, char **argv) {
  nvtxMarker("Program Start", kColorMarker);

  NvtxScopedRange initRange("Program_Initialization", kColorRange);

  // Default matrix dimensions (must be multiples of 16 for WMMA)
  int M = 1024;
  int N = 1024;
  int K = 1024;
  int iterations = 50;

  if (argc > 1) M = std::atoi(argv[1]);
  if (argc > 2) N = std::atoi(argv[2]);
  if (argc > 3) K = std::atoi(argv[3]);
  if (argc > 4) iterations = std::atoi(argv[4]);

  // Round up to multiples of 16 for WMMA requirements
  M = ((M + WMMA_M - 1) / WMMA_M) * WMMA_M;
  N = ((N + WMMA_N - 1) / WMMA_N) * WMMA_N;
  K = ((K + WMMA_K - 1) / WMMA_K) * WMMA_K;

  if (M <= 0 || N <= 0 || K <= 0 || iterations <= 0) {
    std::cerr << "Usage: ./tensor_core_wmma [M] [N] [K] [iterations]" << std::endl;
    std::cerr << "Matrix dimensions will be rounded up to multiples of 16" << std::endl;
    return EXIT_FAILURE;
  }

  // Check Tensor Core support
  if (!checkTensorCoreSupport()) {
    std::cerr << "Warning: This GPU does not support Tensor Cores (requires compute capability >= 7.0)" << std::endl;
    std::cerr << "The WMMA example will still run but may not achieve peak performance." << std::endl;
  }

  size_t elements_a = static_cast<size_t>(M) * static_cast<size_t>(K);
  size_t elements_b = static_cast<size_t>(K) * static_cast<size_t>(N);
  size_t elements_c = static_cast<size_t>(M) * static_cast<size_t>(N);

  size_t bytes_a = elements_a * sizeof(half);
  size_t bytes_b = elements_b * sizeof(half);
  size_t bytes_c = elements_c * sizeof(float);

  // Initialize host data
  std::vector<half> h_a(elements_a);
  std::vector<half> h_b(elements_b);
  std::vector<float> h_c_wmma(elements_c, 0.0f);
  std::vector<float> h_c_naive(elements_c, 0.0f);

  // Fill with simple values for validation
  // A = 1.0, B = 2.0, so C should be 2.0 * K
  for (size_t i = 0; i < elements_a; ++i) {
    h_a[i] = __float2half(1.0f);
  }
  for (size_t i = 0; i < elements_b; ++i) {
    h_b[i] = __float2half(2.0f);
  }

  initRange.~NvtxScopedRange();
  nvtxMarker("Initialization Complete", kColorMarker);

  // Allocate device memory
  half *d_a = nullptr;
  half *d_b = nullptr;
  float *d_c = nullptr;

  {
    NvtxScopedRange allocRange("GPU_Memory_Allocation", kColorMemcpyH2D);
    CHECK_CUDA(cudaMalloc(&d_a, bytes_a));
    CHECK_CUDA(cudaMalloc(&d_b, bytes_b));
    CHECK_CUDA(cudaMalloc(&d_c, bytes_c));
  }

  nvtxMarker("GPU Memory Allocated", kColorMarker);

  // Copy data to device
  {
    NvtxScopedRange range("memcpy_h2d_a", kColorMemcpyH2D);
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), bytes_a, cudaMemcpyHostToDevice));
  }
  {
    NvtxScopedRange range("memcpy_h2d_b", kColorMemcpyH2D);
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), bytes_b, cudaMemcpyHostToDevice));
  }

  nvtxMarker("Host to Device Transfer Complete", kColorMarker);

  std::cout << "Matrix dimensions: A(" << M << "x" << K << ") x B("
            << K << "x" << N << ") = C(" << M << "x" << N << ")\n";
  std::cout << "Iterations: " << iterations << "\n\n";

  // Benchmark WMMA (Tensor Cores)
  std::cout << std::string(60, '=') << "\n";
  std::cout << "Tensor Core (WMMA) Benchmark\n";
  std::cout << std::string(60, '=') << "\n";

  double wmmaMs = benchmarkWMMA(d_a, d_b, d_c, M, N, K, iterations);
  double wmmaGflops = gflopsFromMs(M, N, K, wmmaMs);

  // Copy result back and validate
  {
    NvtxScopedRange range("memcpy_d2h_wmma", kColorMemcpyD2H);
    CHECK_CUDA(cudaMemcpy(h_c_wmma.data(), d_c, bytes_c, cudaMemcpyDeviceToHost));
  }

  float expectedValue = 2.0f * static_cast<float>(K);
  bool wmmaValid = validateOutput(h_c_wmma, expectedValue);

  std::cout << "WMMA Execution Time: " << std::fixed << std::setprecision(3)
            << wmmaMs << " ms\n";
  std::cout << "WMMA Performance: " << std::fixed << std::setprecision(2)
            << wmmaGflops << " GFLOPS\n";
  std::cout << "WMMA Validation: " << (wmmaValid ? "PASSED" : "FAILED") << "\n\n";

  // Benchmark naive kernel for comparison
  std::cout << std::string(60, '=') << "\n";
  std::cout << "Naive FP16 Benchmark (for comparison)\n";
  std::cout << std::string(60, '=') << "\n";

  // Clear output buffer
  CHECK_CUDA(cudaMemset(d_c, 0, bytes_c));

  double naiveMs = benchmarkNaive(d_a, d_b, d_c, M, N, K, iterations);
  double naiveGflops = gflopsFromMs(M, N, K, naiveMs);

  // Copy result back and validate
  {
    NvtxScopedRange range("memcpy_d2h_naive", kColorMemcpyD2H);
    CHECK_CUDA(cudaMemcpy(h_c_naive.data(), d_c, bytes_c, cudaMemcpyDeviceToHost));
  }

  bool naiveValid = validateOutput(h_c_naive, expectedValue);

  std::cout << "Naive Execution Time: " << std::fixed << std::setprecision(3)
            << naiveMs << " ms\n";
  std::cout << "Naive Performance: " << std::fixed << std::setprecision(2)
            << naiveGflops << " GFLOPS\n";
  std::cout << "Naive Validation: " << (naiveValid ? "PASSED" : "FAILED") << "\n\n";

  // Compare performance
  std::cout << std::string(60, '=') << "\n";
  std::cout << "Performance Comparison\n";
  std::cout << std::string(60, '=') << "\n";
  double speedup = naiveMs / wmmaMs;
  std::cout << "Tensor Core Speedup: " << std::fixed << std::setprecision(2)
            << speedup << "x faster than naive\n";
  std::cout << "GFLOPS Improvement: " << std::fixed << std::setprecision(2)
            << (wmmaGflops / naiveGflops) << "x\n\n";

  // Cleanup
  {
    NvtxScopedRange cleanupRange("GPU_Memory_Cleanup", kColorMemcpyD2H);
    CHECK_CUDA(cudaFree(d_a));
    CHECK_CUDA(cudaFree(d_b));
    CHECK_CUDA(cudaFree(d_c));
  }

  nvtxMarker("Program End", kColorMarker);

  return (wmmaValid && naiveValid) ? EXIT_SUCCESS : EXIT_FAILURE;
}
