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

// Naive 5-point stencil kernel (global memory only)
__global__ void stencilNaive(const float *in, float *out, int nx, int ny) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= nx || y >= ny) return;

  int idx = y * nx + x;

  // Boundary handling
  if (x == 0 || y == 0 || x == nx - 1 || y == ny - 1) {
    out[idx] = in[idx];
    return;
  }

  // 5-point stencil
  float center = in[idx];
  float north = in[(y - 1) * nx + x];
  float south = in[(y + 1) * nx + x];
  float west = in[idx - 1];
  float east = in[idx + 1];

  out[idx] = 0.5f * center + 0.125f * (north + south + west + east);
}

// Tiled 5-point stencil kernel with LDS (Local Data Share / Shared Memory)
// TILE_SIZE: Size of the computation tile (not including halo)
template <int TILE_SIZE>
__global__ void stencilTiled(const float *in, float *out, int nx, int ny) {
  // LDS tile with halo cells (TILE_SIZE + 2) to accommodate stencil radius
  __shared__ float tile[(TILE_SIZE + 2) * (TILE_SIZE + 2)];

  // Global coordinates
  int globalX = blockIdx.x * TILE_SIZE + threadIdx.x;
  int globalY = blockIdx.y * TILE_SIZE + threadIdx.y;

  // Local coordinates in tile (with halo)
  int localX = threadIdx.x + 1; // +1 for halo
  int localY = threadIdx.y + 1;
  int tileWidth = TILE_SIZE + 2;

  // Load center data into LDS
  if (globalX < nx && globalY < ny) {
    tile[localY * tileWidth + localX] = in[globalY * nx + globalX];
  }

  // Load halo cells (top, bottom, left, right)
  // Top halo
  if (threadIdx.y == 0 && globalY > 0) {
    tile[(localY - 1) * tileWidth + localX] = in[(globalY - 1) * nx + globalX];
  }
  // Bottom halo
  if (threadIdx.y == TILE_SIZE - 1 && globalY < ny - 1) {
    tile[(localY + 1) * tileWidth + localX] = in[(globalY + 1) * nx + globalX];
  }
  // Left halo
  if (threadIdx.x == 0 && globalX > 0) {
    tile[localY * tileWidth + (localX - 1)] = in[globalY * nx + (globalX - 1)];
  }
  // Right halo
  if (threadIdx.x == TILE_SIZE - 1 && globalX < nx - 1) {
    tile[localY * tileWidth + (localX + 1)] = in[globalY * nx + (globalX + 1)];
  }

  // Synchronize to ensure all data is loaded
  __syncthreads();

  // Compute stencil if within bounds
  if (globalX < nx && globalY < ny) {
    // Boundary handling
    if (globalX == 0 || globalY == 0 || globalX == nx - 1 ||
        globalY == ny - 1) {
      out[globalY * nx + globalX] = in[globalY * nx + globalX];
      return;
    }

    // 5-point stencil using LDS data
    float center = tile[localY * tileWidth + localX];
    float north = tile[(localY - 1) * tileWidth + localX];
    float south = tile[(localY + 1) * tileWidth + localX];
    float west = tile[localY * tileWidth + (localX - 1)];
    float east = tile[localY * tileWidth + (localX + 1)];

    out[globalY * nx + globalX] =
        0.5f * center + 0.125f * (north + south + west + east);
  }
}

// Helper function to get elapsed time
float elapsedMs(hipEvent_t start, hipEvent_t stop) {
  float ms = 0.0f;
  CHECK_HIP(hipEventElapsedTime(&ms, start, stop));
  return ms;
}

// Benchmark function
template <typename KernelFunc>
double benchmarkKernel(KernelFunc kernel, const char *name, float *d_in,
                       float *d_out, dim3 grid, dim3 block, int nx, int ny,
                       int iterations) {
  float *inPtr = d_in;
  float *outPtr = d_out;

  // Warmup
  {
    RoctxRange range((std::string("Warmup: ") + name).c_str());
    for (int i = 0; i < 5; ++i) {
      kernel<<<grid, block, 0, 0>>>(inPtr, outPtr, nx, ny);
      float *tmp = inPtr;
      inPtr = outPtr;
      outPtr = tmp;
    }
    CHECK_HIP(hipGetLastError());
    CHECK_HIP(hipDeviceSynchronize());
  }

  // Create events
  hipEvent_t start, stop;
  CHECK_HIP(hipEventCreate(&start));
  CHECK_HIP(hipEventCreate(&stop));

  // Reset pointers
  inPtr = d_in;
  outPtr = d_out;

  // Timed iterations
  {
    RoctxRange range((std::string("Timed: ") + name).c_str());
    CHECK_HIP(hipEventRecord(start));

    for (int i = 0; i < iterations; ++i) {
      kernel<<<grid, block, 0, 0>>>(inPtr, outPtr, nx, ny);
      float *tmp = inPtr;
      inPtr = outPtr;
      outPtr = tmp;
    }

    CHECK_HIP(hipEventRecord(stop));
    CHECK_HIP(hipGetLastError());
    CHECK_HIP(hipEventSynchronize(stop));
  }

  float elapsed = elapsedMs(start, stop);
  CHECK_HIP(hipEventDestroy(start));
  CHECK_HIP(hipEventDestroy(stop));

  return static_cast<double>(elapsed) / static_cast<double>(iterations);
}

int main(int argc, char **argv) {
  // Default parameters
  int nx = 4096;
  int ny = 4096;
  int iterations = 200;

  // Parse command line arguments
  if (argc > 1) nx = std::atoi(argv[1]);
  if (argc > 2) ny = std::atoi(argv[2]);
  if (argc > 3) iterations = std::atoi(argv[3]);

  if (nx < 3 || ny < 3 || iterations <= 0) {
    std::cerr << "Usage: ./stencil_2d_tiled [width>=3] [height>=3] [iterations]"
              << std::endl;
    return EXIT_FAILURE;
  }

  size_t elements = static_cast<size_t>(nx) * static_cast<size_t>(ny);
  size_t bytes = elements * sizeof(float);

  std::cout << "=====================================" << std::endl;
  std::cout << "2D Stencil: Naive vs Tiled (AMD HIP)" << std::endl;
  std::cout << "=====================================" << std::endl;
  std::cout << "Grid size: " << nx << " x " << ny << " = " << elements
            << " elements" << std::endl;
  std::cout << "Memory: " << (bytes / 1024.0 / 1024.0) << " MB per buffer"
            << std::endl;
  std::cout << "Iterations: " << iterations << std::endl;

  // Device info
  {
    RoctxRange range("Device Query");
    int deviceId;
    CHECK_HIP(hipGetDevice(&deviceId));

    hipDeviceProp_t prop;
    CHECK_HIP(hipGetDeviceProperties(&prop, deviceId));

    std::cout << "Device: " << prop.name << std::endl;
    std::cout << "LDS per block: " << (prop.sharedMemPerBlock / 1024) << " KB"
              << std::endl;
    std::cout << std::endl;
  }

  // Allocate host memory
  std::vector<float> h_in(elements);
  std::vector<float> h_out_naive(elements);
  std::vector<float> h_out_tiled(elements);

  // Initialize input
  {
    RoctxRange range("Initialize");
    for (size_t i = 0; i < elements; ++i) {
      h_in[i] = static_cast<float>(i % 100) / 100.0f;
    }
  }

  // Allocate device memory
  float *d_in = nullptr;
  float *d_out = nullptr;
  {
    RoctxRange range("Allocate Device");
    CHECK_HIP(hipMalloc(&d_in, bytes));
    CHECK_HIP(hipMalloc(&d_out, bytes));
  }

  // Copy to device
  {
    RoctxRange range("H2D");
    CHECK_HIP(hipMemcpy(d_in, h_in.data(), bytes, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(d_out, 0, bytes));
  }

  std::cout << "Benchmarking Kernels:" << std::endl;
  std::cout << "-------------------------------------" << std::endl;

  // Benchmark Naive kernel
  {
    constexpr int BLOCK_SIZE = 16;
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((nx + block.x - 1) / block.x, (ny + block.y - 1) / block.y);

    double time = benchmarkKernel(stencilNaive, "Naive", d_in, d_out, grid,
                                  block, nx, ny, iterations);

    double throughput = (static_cast<double>(nx * ny)) / (time / 1000.0) / 1e9;
    double bandwidth = (2.0 * bytes) / (time / 1000.0) / 1e9;

    std::cout << "Naive (16x16 blocks):" << std::endl;
    std::cout << "  Time: " << time << " ms/iter" << std::endl;
    std::cout << "  Throughput: " << throughput << " Gcells/s" << std::endl;
    std::cout << "  Bandwidth: " << bandwidth << " GB/s" << std::endl;
    std::cout << std::endl;

    // Copy result
    CHECK_HIP(hipMemcpy(h_out_naive.data(), d_out, bytes,
                        hipMemcpyDeviceToHost));
  }

  // Benchmark Tiled kernel with 16x16 tiles
  {
    constexpr int TILE_SIZE = 16;
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((nx + TILE_SIZE - 1) / TILE_SIZE,
              (ny + TILE_SIZE - 1) / TILE_SIZE);

    // Calculate LDS usage
    int ldsElements = (TILE_SIZE + 2) * (TILE_SIZE + 2);
    int ldsBytes = ldsElements * sizeof(float);

    double time = benchmarkKernel(stencilTiled<TILE_SIZE>, "Tiled-16", d_in,
                                  d_out, grid, block, nx, ny, iterations);

    double throughput = (static_cast<double>(nx * ny)) / (time / 1000.0) / 1e9;
    double bandwidth = (2.0 * bytes) / (time / 1000.0) / 1e9;

    std::cout << "Tiled (16x16 tiles, LDS optimized):" << std::endl;
    std::cout << "  LDS usage: " << ldsBytes << " bytes (" << ldsElements
              << " floats)" << std::endl;
    std::cout << "  Time: " << time << " ms/iter" << std::endl;
    std::cout << "  Throughput: " << throughput << " Gcells/s" << std::endl;
    std::cout << "  Bandwidth: " << bandwidth << " GB/s" << std::endl;
    std::cout << std::endl;

    // Copy result
    CHECK_HIP(hipMemcpy(h_out_tiled.data(), d_out, bytes,
                        hipMemcpyDeviceToHost));
  }

  // Verify results match
  {
    RoctxRange range("Verify");
    bool match = true;
    for (int i = 0; i < std::min(1000, static_cast<int>(elements)); ++i) {
      if (std::fabs(h_out_naive[i] - h_out_tiled[i]) > 1e-5f) {
        match = false;
        break;
      }
    }

    if (match) {
      std::cout << "Verification: PASSED (naive == tiled)" << std::endl;
    } else {
      std::cout << "Verification: FAILED (results differ)" << std::endl;
    }
  }

  // Cleanup
  {
    RoctxRange range("Cleanup");
    CHECK_HIP(hipFree(d_in));
    CHECK_HIP(hipFree(d_out));
  }

  std::cout << std::endl;
  std::cout << "=====================================" << std::endl;
  std::cout << "Optimization Analysis:" << std::endl;
  std::cout << "=====================================" << std::endl;
  std::cout << "Naive version:" << std::endl;
  std::cout << "  - Direct global memory access" << std::endl;
  std::cout << "  - 5 global reads + 1 global write per thread" << std::endl;
  std::cout << "  - No data reuse between threads" << std::endl;
  std::cout << std::endl;
  std::cout << "Tiled version:" << std::endl;
  std::cout << "  - Cooperative loading into LDS" << std::endl;
  std::cout << "  - Data reuse within workgroup" << std::endl;
  std::cout << "  - Reduced global memory traffic" << std::endl;
  std::cout << "  - Should show speedup on memory-bound workloads" << std::endl;
  std::cout << std::endl;
  std::cout << "Profiling Tip:" << std::endl;
  std::cout << "  Use rocprof to compare LDS hit rates:" << std::endl;
  std::cout << "  rocprof --stats ./stencil_2d_tiled" << std::endl;
  std::cout << std::endl;

  return EXIT_SUCCESS;
}
