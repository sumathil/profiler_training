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

// RAII wrapper for roctx ranges
class RoctxRange {
public:
  RoctxRange(const char *name) { roctxRangePush(name); }
  ~RoctxRange() { roctxRangePop(); }
};

// ============================================================================
// Memory-Bound Kernels (Low Arithmetic Intensity)
// ============================================================================

// Kernel 1: Simple copy (minimal computation, maximum bandwidth)
// Arithmetic Intensity: ~0 FLOPs/byte
__global__ void memoryBoundCopy(const float *in, float *out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = in[idx]; // 1 read + 1 write, 0 FLOPs
  }
}

// Kernel 2: SAXPY (single multiply-add per element)
// Arithmetic Intensity: ~0.25 FLOPs/byte (2 FLOPs / 12 bytes)
__global__ void memoryBoundSaxpy(const float *x, float *y, float a, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    y[idx] = a * x[idx] + y[idx]; // 2 reads + 1 write + 2 FLOPs
  }
}

// ============================================================================
// Balanced Kernels (Moderate Arithmetic Intensity)
// ============================================================================

// Kernel 3: Vector operations with moderate math
// Arithmetic Intensity: ~0.67 FLOPs/byte (8 FLOPs / 12 bytes)
__global__ void balancedKernel(const float *a, const float *b, float *c,
                               int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    float x = a[idx];
    float y = b[idx];
    // Perform some math: 8 FLOPs
    float result = x * y + x - y;           // 3 FLOPs
    result = result * result;                // 1 FLOP
    result = sqrtf(result);                  // 1 FLOP (approx)
    result = result + x * y;                 // 3 FLOPs
    c[idx] = result;
  }
}

// ============================================================================
// Compute-Bound Kernels (High Arithmetic Intensity)
// ============================================================================

// Kernel 4: Heavy computation with minimal memory access
// Arithmetic Intensity: ~6.25 FLOPs/byte (100 FLOPs / 16 bytes)
__global__ void computeBoundLight(const float *in, float *out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    float x = in[idx];
    // Perform 100 floating point operations
    #pragma unroll 10
    for (int i = 0; i < 10; ++i) {
      x = x * 1.01f + 0.01f;    // 2 FLOPs
      x = x * x;                 // 1 FLOP
      x = sqrtf(x);              // 1 FLOP (approx)
      x = x + 0.1f;              // 1 FLOP
      x = x * 0.99f;             // 1 FLOP
      x = sinf(x * 0.01f);       // 2 FLOPs + 1 FLOP = 3 FLOPs (approx)
      // Total per iteration: ~10 FLOPs
    }
    out[idx] = x;
  }
}

// Kernel 5: Very compute-intensive
// Arithmetic Intensity: ~25 FLOPs/byte (400 FLOPs / 16 bytes)
__global__ void computeBoundHeavy(const float *in, float *out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    float x = in[idx];
    // Perform 400 floating point operations
    #pragma unroll 20
    for (int i = 0; i < 20; ++i) {
      x = x * 1.001f + 0.001f;  // 2 FLOPs
      x = x * x;                 // 1 FLOP
      x = sqrtf(x);              // 1 FLOP
      x = x + 0.01f * i;         // 2 FLOPs
      x = x * 0.999f;            // 1 FLOP
      x = sinf(x * 0.01f);       // 3 FLOPs
      x = cosf(x);               // 1 FLOP
      x = x * x + x;             // 2 FLOPs
      x = logf(fabsf(x) + 1.0f); // 3 FLOPs
      x = expf(x * 0.01f);       // 2 FLOPs
      x = x + 0.1f;              // 1 FLOP
      x = x * 1.1f;              // 1 FLOP
      // Total per iteration: ~20 FLOPs
    }
    out[idx] = x;
  }
}

// Helper to get elapsed time
float elapsedMs(hipEvent_t start, hipEvent_t stop) {
  float ms = 0.0f;
  CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
  return ms;
}

// Benchmark kernel
template <typename Kernel, typename... Args>
void benchmarkKernel(const char *name, Kernel kernel, dim3 grid, dim3 block,
                     int iterations, Args... args) {
  RoctxRange range(name);

  // Warmup
  for (int i = 0; i < 5; ++i) {
    kernel<<<grid, block>>>(args...);
  }
  CHECK_HIP(hipDeviceSynchronize());

  // Timed run
  hipEvent_t start, stop;
  CHECK_HIP(hipEventCreate(&start));
  CHECK_HIP(hipEventCreate(&stop));

  CHECK_HIP(hipEventRecord(start));
  for (int i = 0; i < iterations; ++i) {
    kernel<<<grid, block>>>(args...);
  }
  CHECK_HIP(hipEventRecord(stop));
  CHECK_HIP(hipDeviceSynchronize());

  float elapsed = elapsedMs(start, stop);
  double avgTime = elapsed / iterations;

  std::cout << name << ":" << std::endl;
  std::cout << "  Time: " << avgTime << " ms" << std::endl;

  CHECK_HIP(hipEventDestroy(start));
  CHECK_HIP(hipEventDestroy(stop));
}

int main(int argc, char **argv) {
  int n = 1 << 26; // 64M elements
  int iterations = 100;

  if (argc > 1) n = std::atoi(argv[1]);
  if (argc > 2) iterations = std::atoi(argv[2]);

  size_t bytes = n * sizeof(float);

  std::cout << "=======================================" << std::endl;
  std::cout << "Roofline Model Demo (AMD HIP)" << std::endl;
  std::cout << "=======================================" << std::endl;
  std::cout << "Vector size: " << n << " elements" << std::endl;
  std::cout << "Memory: " << (bytes / 1024.0 / 1024.0) << " MB per vector"
            << std::endl;
  std::cout << "Iterations: " << iterations << std::endl;
  std::cout << std::endl;

  // Device info
  {
    RoctxRange range("Device Query");
    int deviceId;
    CHECK_HIP(hipGetDevice(&deviceId));

    hipDeviceProp_t prop;
    CHECK_HIP(hipGetDeviceProperties(&prop, deviceId));

    std::cout << "Device: " << prop.name << std::endl;
    std::cout << "Clock rate: " << (prop.clockRate / 1000.0) << " MHz"
              << std::endl;
    std::cout << "Compute Units: " << prop.multiProcessorCount << std::endl;
    std::cout << "Memory bandwidth: ~"
              << (2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) /
                  1.0e6)
              << " GB/s (theoretical)" << std::endl;
    std::cout << std::endl;
  }

  // Allocate memory
  float *d_in = nullptr;
  float *d_out = nullptr;
  float *d_temp = nullptr;

  {
    RoctxRange range("Allocate Memory");
    CHECK_HIP(hipMalloc(&d_in, bytes));
    CHECK_HIP(hipMalloc(&d_out, bytes));
    CHECK_HIP(hipMalloc(&d_temp, bytes));

    // Initialize with some data
    std::vector<float> h_in(n, 1.5f);
    CHECK_HIP(hipMemcpy(d_in, h_in.data(), bytes, hipMemcpyHostToDevice));
  }

  // Kernel launch configuration
  int blockSize = 256;
  int gridSize = (n + blockSize - 1) / blockSize;
  dim3 block(blockSize);
  dim3 grid(gridSize);

  std::cout << "Kernel configuration: grid=" << gridSize
            << ", block=" << blockSize << std::endl;
  std::cout << std::endl;

  std::cout << "Benchmarking kernels (lower to higher arithmetic intensity):"
            << std::endl;
  std::cout << "=======================================" << std::endl;

  // Memory-bound kernels
  benchmarkKernel("1. Memory Copy (AI~0)", memoryBoundCopy, grid, block,
                  iterations, d_in, d_out, n);

  benchmarkKernel("2. SAXPY (AI~0.25)", memoryBoundSaxpy, grid, block,
                  iterations, d_in, d_out, 2.5f, n);

  // Balanced kernel
  benchmarkKernel("3. Balanced (AI~0.67)", balancedKernel, grid, block,
                  iterations, d_in, d_temp, d_out, n);

  // Compute-bound kernels
  benchmarkKernel("4. Compute Light (AI~6.25)", computeBoundLight, grid, block,
                  iterations, d_in, d_out, n);

  benchmarkKernel("5. Compute Heavy (AI~25)", computeBoundHeavy, grid, block,
                  iterations, d_in, d_out, n);

  std::cout << std::endl;

  // Cleanup
  {
    RoctxRange range("Cleanup");
    CHECK_HIP(hipFree(d_in));
    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_temp));
  }

  std::cout << "=======================================" << std::endl;
  std::cout << "Roofline Analysis Guide:" << std::endl;
  std::cout << "=======================================" << std::endl;
  std::cout << std::endl;
  std::cout << "Arithmetic Intensity (AI) = FLOPs / Bytes Transferred" << std::endl;
  std::cout << std::endl;
  std::cout << "Kernel Classification:" << std::endl;
  std::cout << "1. Memory Copy     : AI~0     - Pure bandwidth test" << std::endl;
  std::cout << "2. SAXPY           : AI~0.25  - Memory-bound (typical)" << std::endl;
  std::cout << "3. Balanced        : AI~0.67  - Balanced compute/memory" << std::endl;
  std::cout << "4. Compute Light   : AI~6.25  - Compute-bound (light)" << std::endl;
  std::cout << "5. Compute Heavy   : AI~25    - Compute-bound (heavy)" << std::endl;
  std::cout << std::endl;
  std::cout << "Expected Performance Pattern:" << std::endl;
  std::cout << "- Low AI kernels (1-2): Limited by memory bandwidth" << std::endl;
  std::cout << "- High AI kernels (4-5): Limited by compute throughput" << std::endl;
  std::cout << std::endl;
  std::cout << "Profiling for Roofline:" << std::endl;
  std::cout << "=======================================" << std::endl;
  std::cout << std::endl;
  std::cout << "1. Using omniperf (rocprofiler-compute):" << std::endl;
  std::cout << "   omniperf profile -n roofline_analysis -- ./roofline_demo"
            << std::endl;
  std::cout << "   omniperf analyze -p workloads/roofline_analysis --gui"
            << std::endl;
  std::cout << std::endl;
  std::cout << "   In the web UI:" << std::endl;
  std::cout << "   - Check 'System Speed-of-Light' panel" << std::endl;
  std::cout << "   - View 'Roofline Analysis' section" << std::endl;
  std::cout << "   - Compare VALU utilization vs memory bandwidth" << std::endl;
  std::cout << std::endl;
  std::cout << "2. Using rocprof (basic metrics):" << std::endl;
  std::cout << "   rocprof --stats ./roofline_demo" << std::endl;
  std::cout << "   Look for: VALU utilization, memory bandwidth" << std::endl;
  std::cout << std::endl;
  std::cout << "Key Metrics to Check:" << std::endl;
  std::cout << "- VALU Utilization  : How well compute is utilized" << std::endl;
  std::cout << "- Memory Bandwidth  : Achieved vs peak bandwidth" << std::endl;
  std::cout << "- Wavefront Occupancy: Thread utilization" << std::endl;
  std::cout << "- Cache Hit Rates   : L1/L2 cache effectiveness" << std::endl;
  std::cout << std::endl;
  std::cout << "Optimization Insights:" << std::endl;
  std::cout << "- If memory-bound: Focus on data reuse, cache optimization" << std::endl;
  std::cout << "- If compute-bound: Increase parallelism, reduce instructions" << std::endl;
  std::cout << "- Use roofline plot to visualize performance ceiling" << std::endl;
  std::cout << std::endl;

  return EXIT_SUCCESS;
}
