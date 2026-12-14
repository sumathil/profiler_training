#include "kokkos_nvtx_connector.hpp"
#include <Kokkos_Core.hpp>

#include <cstdlib>
#include <iostream>
#include <iomanip>

// Simple matrix multiplication using Kokkos with automatic NVTX profiling
// All Kokkos operations are automatically annotated via the connector

using ViewMatrixType = Kokkos::View<float**>;

struct MatMulKernel {
  ViewMatrixType A;
  ViewMatrixType B;
  ViewMatrixType C;
  int N;

  MatMulKernel(ViewMatrixType A_, ViewMatrixType B_, ViewMatrixType C_, int N_)
      : A(A_), B(B_), C(C_), N(N_) {}

  KOKKOS_INLINE_FUNCTION
  void operator()(const int i, const int j) const {
    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
      sum += A(i, k) * B(k, j);
    }
    C(i, j) = sum;
  }
};

int main(int argc, char* argv[]) {
  // IMPORTANT: Initialize connector BEFORE Kokkos::initialize()
  initialize_kokkos_nvtx_connector();

  Kokkos::initialize(argc, argv);
  {
    int N = 1024;
    int iterations = 10;

    if (argc > 1) N = std::atoi(argv[1]);
    if (argc > 2) iterations = std::atoi(argv[2]);

    std::cout << "Kokkos Matrix Multiplication with NVTX Profiling\n";
    std::cout << "================================================\n";
    std::cout << "Matrix size: " << N << "x" << N << "\n";
    std::cout << "Iterations: " << iterations << "\n";
    std::cout << "Execution Space: " << typeid(Kokkos::DefaultExecutionSpace).name() << "\n\n";

    // Create a profiling region for initialization
    Kokkos::Profiling::pushRegion("Matrix Initialization");

    // Allocate matrices - automatically profiled
    ViewMatrixType A("A", N, N);
    ViewMatrixType B("B", N, N);
    ViewMatrixType C("C", N, N);

    // Initialize matrices
    Kokkos::parallel_for("Initialize_A",
                        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {N, N}),
                        KOKKOS_LAMBDA(const int i, const int j) {
                          A(i, j) = 1.0f;
                        });

    Kokkos::parallel_for("Initialize_B",
                        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {N, N}),
                        KOKKOS_LAMBDA(const int i, const int j) {
                          B(i, j) = 2.0f;
                        });

    Kokkos::fence("Init_Fence");
    Kokkos::Profiling::popRegion();

    // Warmup run
    Kokkos::Profiling::pushRegion("Warmup");
    Kokkos::parallel_for("MatMul_Warmup",
                        Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {N, N}),
                        MatMulKernel(A, B, C, N));
    Kokkos::fence("Warmup_Fence");
    Kokkos::Profiling::popRegion();

    // Timed runs
    Kokkos::Profiling::pushRegion("Timed Execution");

    Kokkos::Timer timer;
    for (int iter = 0; iter < iterations; ++iter) {
      // Each parallel_for is automatically annotated with NVTX
      Kokkos::parallel_for("MatMul_Timed",
                          Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {N, N}),
                          MatMulKernel(A, B, C, N));
    }
    Kokkos::fence("Timing_Fence");

    double elapsed = timer.seconds();
    Kokkos::Profiling::popRegion();

    // Calculate performance
    double avgTime = elapsed / iterations;
    double gflops = (2.0 * N * N * N) / (avgTime * 1e9);

    std::cout << "Results:\n";
    std::cout << "  Average time per iteration: " << std::fixed << std::setprecision(3)
              << avgTime * 1000.0 << " ms\n";
    std::cout << "  Performance: " << std::fixed << std::setprecision(2)
              << gflops << " GFLOPS\n\n";

    // Validation
    Kokkos::Profiling::pushRegion("Validation");

    auto C_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), C);

    float expected = 2.0f * N;
    bool valid = true;
    for (int i = 0; i < N && valid; ++i) {
      for (int j = 0; j < N && valid; ++j) {
        if (std::abs(C_host(i, j) - expected) > 1e-3f) {
          std::cerr << "Validation failed at (" << i << "," << j << "): "
                    << C_host(i, j) << " != " << expected << "\n";
          valid = false;
        }
      }
    }

    Kokkos::Profiling::popRegion();

    std::cout << "Validation: " << (valid ? "PASSED" : "FAILED") << "\n\n";

    std::cout << "Profiling Info:\n";
    std::cout << "  All Kokkos operations are automatically annotated with NVTX\n";
    std::cout << "  Run with: nsys profile -o matrix_kokkos ./matrix_kokkos_nvtx\n";
    std::cout << "  Look for colored regions in Nsight Systems:\n";
    std::cout << "    - Red: parallel_for operations\n";
    std::cout << "    - Orange: fence operations\n";
    std::cout << "    - Purple: memory allocations\n";
    std::cout << "    - Cyan: custom profiling regions\n";

  } // Kokkos views destroyed here

  Kokkos::finalize();
  return EXIT_SUCCESS;
}
