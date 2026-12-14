#include <hip/hip_runtime.h>
#include <roctracer/roctx.h>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

// Error checking macro for HIP calls
#define CHECK_HIP(call)                                                        \
  do {                                                                         \
    hipError_t err = call;                                                     \
    if (err != hipSuccess) {                                                   \
      std::cerr << "HIP Error at " << __FILE__ << ":" << __LINE__ << " - "    \
                << hipGetErrorString(err) << std::endl;                        \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// Simple RAII wrapper for roctx ranges
class RoctxRange {
public:
  RoctxRange(const char *name) { roctxRangePush(name); }
  ~RoctxRange() { roctxRangePop(); }
};

// 5-point stencil kernel (naive global memory)
__global__ void stencil5PointKernel(const float *in, float *out, int nx,
                                     int ny) {
  // Map one thread to one grid cell
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= nx || y >= ny) {
    return;
  }

  int idx = y * nx + x;

  // Keep boundary unchanged (Dirichlet boundary conditions)
  if (x == 0 || y == 0 || x == nx - 1 || y == ny - 1) {
    out[idx] = in[idx];
    return;
  }

  // 5-point stencil: center + four direct neighbors
  // This is a typical diffusion/heat equation stencil
  float center = in[idx];
  float north = in[(y - 1) * nx + x];
  float south = in[(y + 1) * nx + x];
  float west = in[idx - 1];
  float east = in[idx + 1];

  // Weighted average: 50% center, 12.5% each neighbor
  out[idx] = 0.5f * center + 0.125f * (north + south + west + east);
}

// Helper function to get elapsed time between events
float elapsedMs(hipEvent_t start, hipEvent_t stop) {
  float ms = 0.0f;
  CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
  return ms;
}

// Benchmark the kernel with ping-pong buffers
double benchmarkKernel(float *d_in, float *d_out, int nx, int ny,
                       int blockDimXY, int iterations) {
  dim3 block(blockDimXY, blockDimXY);
  dim3 grid((nx + block.x - 1) / block.x, (ny + block.y - 1) / block.y);

  // Ping-pong buffer pointers
  float *inPtr = d_in;
  float *outPtr = d_out;

  // Warmup launches to avoid first-iteration timing artifacts
  {
    RoctxRange range("Warmup");
    for (int i = 0; i < 5; ++i) {
      hipLaunchKernelGGL(stencil5PointKernel, grid, block, 0, 0, inPtr, outPtr,
                         nx, ny);
      // Swap pointers for next iteration
      float *tmp = inPtr;
      inPtr = outPtr;
      outPtr = tmp;
    }
    CHECK_HIP(hipGetLastError());
    CHECK_HIP(hipDeviceSynchronize());
  }

  // Create events for timing
  hipEvent_t start, stop;
  CHECK_HIP(hipEventCreate(&start));
  CHECK_HIP(hipEventCreate(&stop));

  // Reset pointers for measured iterations
  inPtr = d_in;
  outPtr = d_out;

  // Timed kernel launches
  {
    RoctxRange range("Timed Iterations");
    CHECK_HIP(hipEventRecord(start));

    for (int i = 0; i < iterations; ++i) {
      hipLaunchKernelGGL(stencil5PointKernel, grid, block, 0, 0, inPtr, outPtr,
                         nx, ny);
      // Ping-pong pattern during measured iterations
      float *tmp = inPtr;
      inPtr = outPtr;
      outPtr = tmp;
    }

    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipGetLastError());
    CHECK_HIP(hipEventSynchronize(stop));
  }

  float elapsedTime = elapsedMs(start, stop);
  CHECK_HIP(hipEventDestroy(start));
  CHECK_HIP(hipEventDestroy(stop));

  return static_cast<double>(elapsedTime) /
         static_cast<double>(iterations);
}

int main(int argc, char **argv) {
  // Default problem size and iterations
  int nx = 4096;
  int ny = 4096;
  int iterations = 200;

  // Parse command line arguments
  if (argc > 1) {
    nx = std::atoi(argv[1]);
  }
  if (argc > 2) {
    ny = std::atoi(argv[2]);
  }
  if (argc > 3) {
    iterations = std::atoi(argv[3]);
  }

  if (nx < 3 || ny < 3 || iterations <= 0) {
    std::cerr
        << "Usage: ./stencil_2d_benchmark [width>=3] [height>=3] [iterations]"
        << std::endl;
    return EXIT_FAILURE;
  }

  size_t elements = static_cast<size_t>(nx) * static_cast<size_t>(ny);
  size_t bytes = elements * sizeof(float);

  std::cout << "==================================" << std::endl;
  std::cout << "2D Stencil Benchmark (AMD HIP)" << std::endl;
  std::cout << "==================================" << std::endl;
  std::cout << "Grid size: " << nx << " x " << ny << " = " << elements
            << " elements" << std::endl;
  std::cout << "Memory: " << (bytes / 1024.0 / 1024.0) << " MB per buffer"
            << std::endl;
  std::cout << "Iterations: " << iterations << std::endl;

  // Print device information
  {
    RoctxRange range("Device Query");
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
  std::vector<float> h_in(elements);
  std::vector<float> h_out(elements);

  // Initialize input data with a simple pattern
  {
    RoctxRange range("Initialize Host Data");
    for (size_t i = 0; i < elements; ++i) {
      h_in[i] = static_cast<float>(i % 100) / 100.0f;
    }
  }

  // Allocate device memory (two buffers for ping-pong)
  float *d_in = nullptr;
  float *d_out = nullptr;
  {
    RoctxRange range("Allocate Device Memory");
    CHECK_HIP(hipMalloc(&d_in, bytes));
    CHECK_HIP(hipMalloc(&d_out, bytes));
  }

  // Copy data to device
  {
    RoctxRange range("Host to Device");
    CHECK_HIP(
        hipMemcpy(d_in, h_in.data(), bytes, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(d_out, 0, bytes));
  }

  // Test different block sizes
  std::vector<int> blockSizes = {8, 16, 32};
  std::cout << "Testing block sizes:" << std::endl;
  std::cout << "----------------------------------" << std::endl;

  int bestBlockSize = blockSizes[0];
  double bestTime = 1e9;

  for (int blockSize : blockSizes) {
    double avgTime = benchmarkKernel(d_in, d_out, nx, ny, blockSize, iterations);

    // Calculate performance metrics
    double cellsPerSecond = (static_cast<double>(nx) * static_cast<double>(ny)) /
                            (avgTime / 1000.0);
    double gbytesPerSecond =
        (2.0 * bytes) / (avgTime / 1000.0) / 1e9; // Read + write

    std::cout << "Block size " << blockSize << "x" << blockSize << ": "
              << avgTime << " ms/iter" << std::endl;
    std::cout << "  Throughput: " << (cellsPerSecond / 1e9) << " Gcells/s"
              << std::endl;
    std::cout << "  Bandwidth: " << gbytesPerSecond << " GB/s" << std::endl;

    if (avgTime < bestTime) {
      bestTime = avgTime;
      bestBlockSize = blockSize;
    }
  }

  std::cout << std::endl;
  std::cout << "Best block size: " << bestBlockSize << "x" << bestBlockSize
            << std::endl;
  std::cout << "Best time: " << bestTime << " ms/iter" << std::endl;

  // Copy result back to host (for verification if needed)
  {
    RoctxRange range("Device to Host");
    CHECK_HIP(
        hipMemcpy(h_out.data(), d_out, bytes, hipMemcpyDeviceToHost));
  }

  // Verify a few results (simple sanity check)
  {
    RoctxRange range("Verify Results");
    bool allGood = true;
    for (int y = 1; y < std::min(ny, 10); ++y) {
      for (int x = 1; x < std::min(nx, 10); ++x) {
        int idx = y * nx + x;
        float center = h_in[idx];
        float north = h_in[(y - 1) * nx + x];
        float south = h_in[(y + 1) * nx + x];
        float west = h_in[idx - 1];
        float east = h_in[idx + 1];
        float expected =
            0.5f * center + 0.125f * (north + south + west + east);
        float result = h_out[idx];

        if (std::fabs(result - expected) > 1e-5f) {
          allGood = false;
          break;
        }
      }
      if (!allGood)
        break;
    }

    if (allGood) {
      std::cout << "Verification: PASSED (spot check)" << std::endl;
    } else {
      std::cout << "Verification: FAILED" << std::endl;
    }
  }

  // Cleanup
  {
    RoctxRange range("Cleanup");
    CHECK_HIP(hipFree(d_in));
    CHECK_HIP(hipFree(d_out));
  }

  std::cout << std::endl;
  std::cout << "==================================" << std::endl;
  std::cout << "Profiling Tips:" << std::endl;
  std::cout << "==================================" << std::endl;
  std::cout << "1. rocprof --stats ./stencil_2d_benchmark" << std::endl;
  std::cout << "2. rocprof --sys-trace --hip-trace ./stencil_2d_benchmark"
            << std::endl;
  std::cout << "3. rocprof-sys-sample -f 1000 -- ./stencil_2d_benchmark"
            << std::endl;
  std::cout << std::endl;
  std::cout << "Memory Access Pattern:" << std::endl;
  std::cout << "- Each thread reads 5 floats (20 bytes)" << std::endl;
  std::cout << "- Each thread writes 1 float (4 bytes)" << std::endl;
  std::cout << "- Memory-bound kernel (good for bandwidth analysis)"
            << std::endl;
  std::cout << std::endl;

  return EXIT_SUCCESS;
}
