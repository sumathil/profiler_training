#include <hip/hip_runtime.h>
#include <roctracer/roctx.h>

#include <cmath>
#include <iostream>
#include <vector>

// Error checking macro
#define CHECK_HIP(call)                                                        \
  do {                                                                         \
    hipError_t err = call;                                                     \
    if (err != hipSuccess) {                                                   \
      std::cerr << "HIP Error at " << __FILE__ << ":" << __LINE__ << " - "    \
                << hipGetErrorString(err) << std::endl;                        \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// RAII wrapper for roctx ranges with custom colors
class RoctxScopedRange {
  int id_;

public:
  // Constructor with name only (default color)
  explicit RoctxScopedRange(const char *name) {
    id_ = roctxRangePush(name);
  }

  // Destructor pops the range
  ~RoctxScopedRange() { roctxRangePop(); }

  // Delete copy/move to enforce RAII
  RoctxScopedRange(const RoctxScopedRange &) = delete;
  RoctxScopedRange &operator=(const RoctxScopedRange &) = delete;
};

// Manual marker (doesn't create a range, just marks a point in time)
inline void roctxMarker(const char *message) {
  roctxMark(message);
}

// Simple kernels for demonstration
__global__ void vectorAdd(const float *a, const float *b, float *c, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    c[idx] = a[idx] + b[idx];
  }
}

__global__ void vectorMul(const float *a, const float *b, float *c, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    c[idx] = a[idx] * b[idx];
  }
}

__global__ void vectorSqrt(const float *a, float *c, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    c[idx] = sqrtf(a[idx]);
  }
}

// Function to demonstrate nested profiling ranges
void performComputation(float *d_a, float *d_b, float *d_c, float *d_temp,
                        int n, dim3 grid, dim3 block) {
  RoctxScopedRange outerRange("Computation Pipeline");

  // Phase 1: Addition
  {
    RoctxScopedRange range("Phase 1: Vector Addition");
    roctxMarker("Launch vectorAdd");
    hipLaunchKernelGGL(vectorAdd, grid, block, 0, 0, d_a, d_b, d_temp, n);
    CHECK_HIP(hipGetLastError());
    CHECK_HIP(hipDeviceSynchronize());
  }

  // Phase 2: Multiplication
  {
    RoctxScopedRange range("Phase 2: Vector Multiplication");
    roctxMarker("Launch vectorMul");
    hipLaunchKernelGGL(vectorMul, grid, block, 0, 0, d_temp, d_a, d_c, n);
    CHECK_HIP(hipGetLastError());
    CHECK_HIP(hipDeviceSynchronize());
  }

  // Phase 3: Square root
  {
    RoctxScopedRange range("Phase 3: Vector Square Root");
    roctxMarker("Launch vectorSqrt");
    hipLaunchKernelGGL(vectorSqrt, grid, block, 0, 0, d_c, d_temp, n);
    CHECK_HIP(hipGetLastError());
    CHECK_HIP(hipDeviceSynchronize());
  }

  // Final copy
  {
    RoctxScopedRange range("Phase 4: Final Copy");
    CHECK_HIP(hipMemcpy(d_c, d_temp, n * sizeof(float),
                        hipMemcpyDeviceToDevice));
  }
}

int main(int argc, char **argv) {
  int n = 1 << 24; // 16M elements
  int iterations = 10;

  if (argc > 1) {
    n = std::atoi(argv[1]);
  }
  if (argc > 2) {
    iterations = std::atoi(argv[2]);
  }

  size_t bytes = n * sizeof(float);

  std::cout << "=============================================" << std::endl;
  std::cout << "ROCTX Profiling Annotations Demo (AMD HIP)" << std::endl;
  std::cout << "=============================================" << std::endl;
  std::cout << "Vector size: " << n << " elements" << std::endl;
  std::cout << "Memory: " << (bytes / 1024.0 / 1024.0) << " MB per vector"
            << std::endl;
  std::cout << "Iterations: " << iterations << std::endl;
  std::cout << std::endl;

  // Device info
  {
    RoctxScopedRange range("Device Query");
    int deviceId;
    CHECK_HIP(hipGetDevice(&deviceId));

    hipDeviceProp_t prop;
    CHECK_HIP(hipGetDeviceProperties(&prop, deviceId));

    std::cout << "Device: " << prop.name << std::endl;
    std::cout << "Compute capability: " << prop.major << "." << prop.minor
              << std::endl;
    std::cout << std::endl;
  }

  // Allocate host memory
  roctxMarker("Start host allocation");
  std::vector<float> h_a(n);
  std::vector<float> h_b(n);
  std::vector<float> h_c(n);
  roctxMarker("End host allocation");

  // Initialize data
  {
    RoctxScopedRange range("Initialize Host Data");
    for (int i = 0; i < n; ++i) {
      h_a[i] = static_cast<float>(i) / static_cast<float>(n);
      h_b[i] = static_cast<float>(i % 100) / 100.0f;
    }
  }

  // Allocate device memory
  float *d_a = nullptr;
  float *d_b = nullptr;
  float *d_c = nullptr;
  float *d_temp = nullptr;

  {
    RoctxScopedRange range("Allocate Device Memory");
    CHECK_HIP(hipMalloc(&d_a, bytes));
    CHECK_HIP(hipMalloc(&d_b, bytes));
    CHECK_HIP(hipMalloc(&d_c, bytes));
    CHECK_HIP(hipMalloc(&d_temp, bytes));
  }

  // Copy data to device
  {
    RoctxScopedRange range("Host to Device Transfer");

    roctxMarker("Copy vector A");
    CHECK_HIP(hipMemcpy(d_a, h_a.data(), bytes, hipMemcpyHostToDevice));

    roctxMarker("Copy vector B");
    CHECK_HIP(hipMemcpy(d_b, h_b.data(), bytes, hipMemcpyHostToDevice));
  }

  // Setup kernel launch parameters
  int blockSize = 256;
  int gridSize = (n + blockSize - 1) / blockSize;
  dim3 block(blockSize);
  dim3 grid(gridSize);

  std::cout << "Kernel configuration:" << std::endl;
  std::cout << "  Block size: " << blockSize << std::endl;
  std::cout << "  Grid size: " << gridSize << std::endl;
  std::cout << std::endl;

  // Warmup iteration
  {
    RoctxScopedRange range("Warmup Iteration");
    performComputation(d_a, d_b, d_c, d_temp, n, grid, block);
  }

  std::cout << "Running " << iterations << " iterations with profiling annotations..."
            << std::endl;

  // Create events for overall timing
  hipEvent_t start, stop;
  CHECK_HIP(hipEventCreate(&start));
  CHECK_HIP(hipEventCreate(&stop));

  // Main computation loop with annotations
  {
    RoctxScopedRange range("Main Computation Loop");

    CHECK_HIP(hipEventRecord(start));

    for (int iter = 0; iter < iterations; ++iter) {
      // Create a named range for this iteration
      char iterName[64];
      snprintf(iterName, sizeof(iterName), "Iteration %d", iter);
      RoctxScopedRange iterRange(iterName);

      performComputation(d_a, d_b, d_c, d_temp, n, grid, block);

      // Mark end of iteration
      snprintf(iterName, sizeof(iterName), "End Iteration %d", iter);
      roctxMarker(iterName);
    }

    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipEventSynchronize(stop));
  }

  // Calculate timing
  float elapsedMs = 0.0f;
  CHECK_HIP(hipEventElapsedTime(&elapsedMs, start, stop));
  double avgTime = elapsedMs / iterations;

  std::cout << "Total time: " << elapsedMs << " ms" << std::endl;
  std::cout << "Average time per iteration: " << avgTime << " ms" << std::endl;
  std::cout << std::endl;

  // Copy results back
  {
    RoctxScopedRange range("Device to Host Transfer");
    CHECK_HIP(hipMemcpy(h_c.data(), d_c, bytes, hipMemcpyDeviceToHost));
  }

  // Verification
  {
    RoctxScopedRange range("Verify Results");

    bool correct = true;
    for (int i = 0; i < std::min(1000, n); ++i) {
      // Calculate expected value: sqrt((a[i] + b[i]) * a[i])
      float expected = sqrtf((h_a[i] + h_b[i]) * h_a[i]);
      if (std::fabs(h_c[i] - expected) > 1e-5f) {
        correct = false;
        std::cerr << "Mismatch at index " << i << ": " << h_c[i]
                  << " != " << expected << std::endl;
        break;
      }
    }

    if (correct) {
      std::cout << "Verification: PASSED" << std::endl;
    } else {
      std::cout << "Verification: FAILED" << std::endl;
    }
  }

  // Cleanup
  {
    RoctxScopedRange range("Cleanup");
    CHECK_HIP(hipFree(d_a));
    CHECK_HIP(hipFree(d_b));
    CHECK_HIP(hipFree(d_c));
    CHECK_HIP(hipFree(d_temp));
    CHECK_HIP(hipEventDestroy(start));
    CHECK_HIP(hipEventDestroy(stop));
  }

  std::cout << std::endl;
  std::cout << "=============================================" << std::endl;
  std::cout << "Profiling Guide:" << std::endl;
  std::cout << "=============================================" << std::endl;
  std::cout << "This example demonstrates ROCTX annotations for profiling." << std::endl;
  std::cout << std::endl;
  std::cout << "ROCTX Features Demonstrated:" << std::endl;
  std::cout << "1. roctxRangePush/Pop - Named ranges (RAII wrapper)" << std::endl;
  std::cout << "2. roctxMark - Point-in-time markers" << std::endl;
  std::cout << "3. Nested ranges - Hierarchical profiling" << std::endl;
  std::cout << "4. Per-iteration annotations" << std::endl;
  std::cout << std::endl;
  std::cout << "To profile with rocprof:" << std::endl;
  std::cout << "  rocprof --sys-trace --hip-trace --roctx-trace ./profiling_annotations"
            << std::endl;
  std::cout << std::endl;
  std::cout << "To profile with rocprofiler-systems:" << std::endl;
  std::cout << "  rocprof-sys-sample -f 1000 -- ./profiling_annotations"
            << std::endl;
  std::cout << "  (View results in Perfetto: https://ui.perfetto.dev)"
            << std::endl;
  std::cout << std::endl;
  std::cout << "In the timeline view, you should see:" << std::endl;
  std::cout << "- Labeled regions for each computation phase" << std::endl;
  std::cout << "- Nested ranges showing call hierarchy" << std::endl;
  std::cout << "- Point markers at key events" << std::endl;
  std::cout << "- Per-iteration breakdown" << std::endl;
  std::cout << std::endl;
  std::cout << "This helps identify:" << std::endl;
  std::cout << "- Which phases take the most time" << std::endl;
  std::cout << "- GPU idle time between kernels" << std::endl;
  std::cout << "- Memory transfer overhead" << std::endl;
  std::cout << "- Synchronization bottlenecks" << std::endl;
  std::cout << std::endl;

  return EXIT_SUCCESS;
}
