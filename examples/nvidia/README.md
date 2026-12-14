# NVIDIA GPU Profiling - Complete Guide

**Comprehensive guide to profiling NVIDIA CUDA applications.**

This document consolidates all NVIDIA profiling documentation into one place. Everything you need for NVIDIA GPU profiling is here.

---

## Table of Contents

1. [Quick Start (15 Minutes)](#quick-start-15-minutes)
2. [Understanding GPU Performance](#understanding-gpu-performance)
3. [NVIDIA Tools Reference](#nvidia-tools-reference)
4. [Examples in This Directory](#examples-in-this-directory)
5. [Training Workshop (1 Hour)](#training-workshop-1-hour)
6. [Common Workflows](#common-workflows)
7. [Tensor Core Programming](#tensor-core-programming)
8. [Kokkos with NVTX](#kokkos-with-nvtx)
9. [Troubleshooting](#troubleshooting)
10. [CLI Quick Reference](#cli-quick-reference)

---

## Quick Start (15 Minutes)

### Prerequisites Check

```bash
nvidia-smi              # See your GPU
nvcc --version          # Check CUDA
nsys --version          # Check Nsight Systems
ncu --version           # Check Nsight Compute
```

### Build Examples

```bash
# From repository root
cd ../..
cmake -S . -B build -DUSE_CUDA=ON -DENABLE_LINEINFO=ON
cmake --build build -j
```

### Your First Profile

```bash
# 1. Run without profiling
./build/matmul_cuda

# 2. Profile with timeline
nsys profile -o matmul ./build/matmul_cuda

# 3. View stats
nsys stats matmul.nsys-rep

# 4. Detailed kernel analysis
ncu --set full -o matmul_detail ./build/matmul_cuda
```

**What to look for**:
- Kernel execution time (from nsys stats)
- SM Throughput % (from ncu)
- Memory Throughput % (from ncu)

### Quick Comparison

```bash
# Profile naive
nsys profile -o naive ./build/matmul_cuda
nsys stats naive.nsys-rep | grep matmul

# Profile optimized
nsys profile -o optimized ./build/matmul_cuda_shared
nsys stats optimized.nsys-rep | grep matmul

# Should see 6-8x speedup
```

---

## Understanding GPU Performance

### The 3 Numbers That Matter

#### 1. SM Throughput (Compute Utilization)
**What**: % of GPU compute units actively working  
**Good**: >60%  
**Bad**: <40% → waiting on something (usually memory)

#### 2. Memory Throughput (Bandwidth)
**What**: % of memory bandwidth being used  
**Good**: >60%  
**Bad**: <40% → underutilizing memory

#### 3. Occupancy (Thread Utilization)
**What**: % of maximum threads running  
**Good**: >50%  
**Bad**: <25% → GPU mostly empty

### The 4 Performance Patterns

| Pattern | SM% | Memory% | Occupancy% | What to Do |
|---------|-----|---------|-----------|------------|
| **Memory-Bound** | <40% | >70% | >50% | Optimize memory (shared mem, coalescing) |
| **Compute-Bound** | >70% | <40% | >50% | Good! Or use Tensor Cores |
| **Balanced** | >60% | >60% | >50% | Well optimized |
| **Broken** | <40% | <40% | <30% | Fix occupancy, reduce divergence |

### Example Diagnosis

```
SM Throughput:     28%
Memory Throughput: 82%
Occupancy:         65%
```

**Diagnosis**: Memory-bound (SM low, Memory high, Occupancy OK)  
**Action**: Focus on memory optimizations (shared memory, coalescing)  
**Don't waste time on**: Compute optimizations

---

## NVIDIA Tools Reference

### Nsight Systems - Timeline Profiling

**Purpose**: See the big picture - what's taking time

**Basic usage**:
```bash
# Simple profile
nsys profile -o timeline ./app

# With specific traces
nsys profile -t cuda,nvtx,cublas -o timeline ./app

# View stats
nsys stats timeline.nsys-rep
nsys stats timeline.nsys-rep --report cuda_gpu_kern_sum
```

**What you get**:
- CPU/GPU timeline visualization
- Kernel launch times
- Memory copy times
- CUDA API overhead

**Common options**:
- `-t cuda,nvtx,cublas,osrt`: Trace types
- `-o filename`: Output file name
- `--duration=N`: Profile for N seconds
- `--capture-range=cudaProfilerApi`: Profile specific region

### Nsight Compute - Kernel Analysis

**Purpose**: Deep dive into why a kernel is slow

**Basic usage**:
```bash
# Full metrics
ncu --set full -o analysis ./app

# Specific kernel
ncu --set full --kernel-name "mykernel" -o analysis ./app

# View report
ncu --import analysis.ncu-rep --page SpeedOfLight
ncu --import analysis.ncu-rep --page details
```

**What you get**:
- SM and Memory throughput
- Occupancy metrics
- Cache hit rates
- Stall reasons
- Memory coalescing efficiency

**Common sections**:
- `SpeedOfLight`: High-level overview (SM%, Memory%)
- `MemoryWorkloadAnalysis`: Cache hits, coalescing
- `ComputeWorkloadAnalysis`: Instruction mix, pipeline usage
- `Occupancy`: Achieved vs theoretical, limiters

### NVTX - Custom Annotations

**Purpose**: Mark important code regions

**Usage in code**:
```cpp
#include <nvtx3/nvToolsExt.h>

// Simple range
nvtxRangePush("Forward Pass");
// ... your code ...
nvtxRangePop();

// With colors
nvtxEventAttributes_t eventAttrib = {0};
eventAttrib.version = NVTX_VERSION;
eventAttrib.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
eventAttrib.colorType = NVTX_COLOR_ARGB;
eventAttrib.color = 0xFF00FF00;  // Green
eventAttrib.messageType = NVTX_MESSAGE_TYPE_ASCII;
eventAttrib.message.ascii = "My Region";
nvtxRangePushEx(&eventAttrib);
// ... code ...
nvtxRangePop();
```

**Profile with NVTX**:
```bash
nsys profile -t cuda,nvtx -o timeline ./app
# View in nsys-ui to see annotated regions
```

---

## Examples in This Directory

### Matrix Multiplication

**[matrix_multiply.cu](matrix_multiply.cu)** - Naive baseline
- Global memory only
- No optimization
- ~260 GFLOPS on A100
- Use as baseline for comparison

**[matrix_multiply_shared.cu](matrix_multiply_shared.cu)** - Shared memory optimized
- Tiled algorithm
- Shared memory for data reuse
- ~1,700 GFLOPS on A100 (6-8x faster)
- Demonstrates memory hierarchy optimization

**[matrix_multiply_cublas.cu](matrix_multiply_cublas.cu)** - Library comparison
- Custom kernel vs cuBLAS GEMM
- ~26,000 GFLOPS with cuBLAS (100x faster)
- Shows performance ceiling

**Usage**:
```bash
# Build
cmake -S ../.. -B ../../build -DUSE_CUDA=ON -DENABLE_LINEINFO=ON
cmake --build ../../build -j

# Run
../../build/matmul_cuda
../../build/matmul_cuda_shared
../../build/matmul_cuda_cublas

# Profile
nsys profile -o naive ../../build/matmul_cuda
nsys profile -o shared ../../build/matmul_cuda_shared
ncu --set full -o analysis ../../build/matmul_cuda
```

### Tensor Cores

**[tensor_core_wmma.cu](tensor_core_wmma.cu)** - WMMA API example
- Mixed precision (FP16 input, FP32 accumulate)
- Requires sm_70+ (Volta, Ampere, Hopper)
- 10-15x speedup over naive FP16
- Demonstrates Tensor Core usage

**Usage**:
```bash
# Build
cmake -S ../.. -B ../../build -DUSE_CUDA=ON -DCUDA_ARCH_SM70=ON
cmake --build ../../build -j

# Run
../../build/tensor_core_wmma 2048 2048 2048 50

# Profile with Tensor Core metrics
ncu --kernel-name matmulWMMA \
    --metrics sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active \
    ../../build/tensor_core_wmma
```

### Stencil Operations

**[stencil_2d_benchmark.cu](stencil_2d_benchmark.cu)** - Basic 2D stencil
- Memory-bound pattern
- Global memory access
- Baseline performance

**[stencil_2d_tiled_benchmark.cu](stencil_2d_tiled_benchmark.cu)** - Tiled with shared memory
- Shared memory for data reuse
- Reduced global memory traffic
- 2-3x speedup

**[stencil_2d_compare.cu](stencil_2d_compare.cu)** - Multiple optimizations
- Compares different approaches
- Shows progressive improvements

### Kokkos Integration

**[matrix_kokkos.cpp](matrix_kokkos.cpp)** - Portable performance
- Kokkos parallel_for
- Portable across CUDA/HIP/OpenMP

**[matrix_kokkos_nvtx.cpp](matrix_kokkos_nvtx.cpp)** - Auto-profiling
- Uses [kokkos_nvtx_connector.hpp](kokkos_nvtx_connector.hpp)
- Automatic NVTX annotations
- Zero boilerplate profiling

---

## Training Workshop (1 Hour)

### Why Profile GPUs? (5 min)

**Problems profiling reveals**:
- Kernel uses only 20% of GPU → wasted compute
- Memory transfers dominate → PCIe bottleneck
- Threads sit idle → low occupancy
- 10x slower than cuBLAS → algorithm problem

**Real example**:
```
Naive:        8.0 ms  →    260 GFLOPS
Shared mem:   1.2 ms  →  1,700 GFLOPS (6.6x)
cuBLAS:       0.08 ms → 26,000 GFLOPS (100x!)
```

### Quick Win (15 min)

Compare implementations:
```bash
# Profile naive
nsys profile -o naive ./build/matmul_cuda
nsys stats naive.nsys-rep | grep matmul

# Profile optimized
nsys profile -o shared ./build/matmul_cuda_shared
nsys stats shared.nsys-rep | grep matmul

# Profile cuBLAS
nsys profile -o cublas ./build/matmul_cuda_cublas
nsys stats cublas.nsys-rep | grep matmul
```

**Expected results**:
- Naive: ~50ms
- Shared: ~8ms (6x faster)
- cuBLAS: ~0.5ms (100x faster)

### Understanding Metrics (10 min)

Use ncu for detailed analysis:
```bash
ncu --set full -o analysis ./build/matmul_cuda
ncu --import analysis.ncu-rep --page SpeedOfLight
```

**Key metrics**:
- **GPU Speed of Light**: SM% and Memory% - tells you the bottleneck
- **Memory Workload Analysis**: Cache hits, coalescing
- **Occupancy**: Theoretical vs achieved

**Example output**:
```
GPU Speed of Light Throughput
  SM Throughput         : 45.2%
  Memory Throughput     : 78.5%
```
→ Memory-bound (Memory high, SM low)

### Hands-On Exercises (20 min)

**Exercise 1**: Compare all three matrix multiply versions
```bash
# Naive
nsys profile -o naive ./build/matmul_cuda
ncu --set full -o naive_detail ./build/matmul_cuda

# Shared memory
nsys profile -o shared ./build/matmul_cuda_shared
ncu --set full -o shared_detail ./build/matmul_cuda_shared

# cuBLAS
nsys profile -o cublas ./build/matmul_cuda_cublas
```

**Questions to answer**:
1. What's the speedup from naive → shared memory?
2. Is the naive kernel memory-bound or compute-bound?
3. How does shared memory improve cache hit rate?

**Exercise 2**: Find the bottleneck
```bash
ncu --import naive_detail.ncu-rep --page SpeedOfLight
```

Look for:
- SM Throughput %
- Memory Throughput %
- Which is the bottleneck?

### Tool Selection (5 min)

| Task | Tool | Command |
|------|------|---------|
| Find slow code | nsys | `nsys profile -o out ./app` |
| Analyze kernel | ncu | `ncu --set full -o out ./app` |
| Memory problems | ncu | `ncu --section MemoryWorkloadAnalysis` |
| Compare versions | nsys + ncu | Profile both, compare side-by-side |

**Decision tree**:
1. App slow? → nsys timeline to find hot kernel
2. Know which kernel? → ncu for detailed metrics
3. Memory or compute? → Check SM% vs Memory%

### Your Workflow (10 min)

**5-step recipe**:

1. **Baseline**: `nsys profile -o v1 ./myapp`
2. **Deep dive**: `ncu --set full --kernel-name "hot_kernel" -o analysis ./myapp`
3. **Diagnose**: SM% high or low? Memory% high or low?
4. **Optimize**: Based on diagnosis
5. **Verify**: Profile v2, compare to v1

### Takeaways (5 min)

**Commands to remember**:
```bash
# Timeline
nsys profile -o output ./myapp
nsys stats output.nsys-rep

# Detailed
ncu --set full -o analysis ./myapp
ncu --import analysis.ncu-rep --page SpeedOfLight
```

**Decision framework**:
1. App slow? → nsys
2. Found hot kernel? → ncu
3. Low SM, high Memory? → Memory-bound, optimize memory
4. High SM, low Memory? → Compute-bound, well optimized
5. Both low? → Fix occupancy

---

## Common Workflows

### Workflow 1: Find Bottleneck

```bash
# Step 1: Overview
nsys profile -o app ./application

# Step 2: Identify hot kernel from timeline
nsys stats app.nsys-rep --report cuda_gpu_kern_sum

# Step 3: Deep dive
ncu --set full --kernel-name "hot_kernel" -o analysis ./application

# Step 4: Check if memory or compute bound
ncu --import analysis.ncu-rep --page SpeedOfLight
```

### Workflow 2: Memory Access Pattern

```bash
# Analyze memory patterns
ncu --set full \
    --section MemoryWorkloadAnalysis \
    --section SpeedOfLight \
    -o mem_analysis ./application

# Check cache hit rates
ncu --import mem_analysis.ncu-rep --page raw | grep cache

# Check coalescing
ncu --import mem_analysis.ncu-rep --page raw | grep efficiency
```

### Workflow 3: Optimization Iteration

```bash
# Baseline
ncu --set full -o v1 ./app_v1

# After optimization
ncu --set full -o v2 ./app_v2

# Compare (in GUI or generate reports)
ncu --import v1.ncu-rep --page details > v1.txt
ncu --import v2.ncu-rep --page details > v2.txt
diff v1.txt v2.txt
```

### Workflow 4: PyTorch Profiling

```bash
# Profile PyTorch with NVTX
nsys profile -t cuda,nvtx,cudnn \
    --capture-range=cudaProfilerApi \
    -o pytorch_profile \
    python train.py

# View timeline with NVTX ranges
nsys-ui pytorch_profile.nsys-rep
```

---

## Tensor Core Programming

### What are Tensor Cores?

Specialized hardware for matrix operations:
- **Volta (sm_70)**: FP16 Tensor Cores
- **Ampere (sm_80)**: FP16, TF32, BF16, INT8, INT4
- **Hopper (sm_90)**: FP8, FP16, BF16, TF32, INT8

### WMMA API Example

**Basic usage**:
```cpp
#include <mma.h>
using namespace nvcuda;

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

__global__ void matmul_wmma(half* A, half* B, float* C, int M, int N, int K) {
    // Declare fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    
    // Initialize accumulator
    wmma::fill_fragment(c_frag, 0.0f);
    
    // Load matrices into fragments
    wmma::load_matrix_sync(a_frag, A, K);
    wmma::load_matrix_sync(b_frag, B, K);
    
    // Perform matrix multiplication
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    
    // Store result
    wmma::store_matrix_sync(C, c_frag, N, wmma::mem_row_major);
}
```

### Building with Tensor Cores

```bash
# Volta (V100)
cmake -S . -B build -DUSE_CUDA=ON -DCUDA_ARCH_SM70=ON
cmake --build build -j

# Ampere (A100)
cmake -S . -B build -DUSE_CUDA=ON -DCUDA_ARCH_SM80=ON
cmake --build build -j

# Hopper (H100)
cmake -S . -B build -DUSE_CUDA=ON -DCUDA_ARCH_SM90=ON
cmake --build build -j
```

### Profiling Tensor Cores

```bash
# Timeline
nsys profile -o tensor_core ./build/tensor_core_wmma

# Detailed with Tensor Core metrics
ncu --kernel-name matmulWMMA \
    --metrics sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active \
    ./build/tensor_core_wmma
```

**Key metrics**:
- `sm__pipe_tensor_cycles_active`: % time Tensor Cores used
- Look for >50% utilization for good Tensor Core usage

### Expected Performance

**1024x1024 matrix on A100**:
- Naive FP16: ~8.0 ms (~260 GFLOPS)
- WMMA Tensor Core: ~0.8 ms (~2600 GFLOPS)
- **Speedup: 10x**

### Best Practices

1. **Use FP16/BF16 inputs** for best performance
2. **Matrix dimensions** should be multiples of 16
3. **Use mixed precision**: FP16 compute, FP32 accumulate
4. **Profile** to verify Tensor Core utilization

---

## Kokkos with NVTX

### Automatic Profiling with Kokkos

The [kokkos_nvtx_connector.hpp](kokkos_nvtx_connector.hpp) provides automatic NVTX profiling for all Kokkos operations.

### Setup

**1. Include the connector**:
```cpp
#include "kokkos_nvtx_connector.hpp"

int main(int argc, char* argv[]) {
    // Initialize connector BEFORE Kokkos::initialize()
    initialize_kokkos_nvtx_connector();
    
    Kokkos::initialize(argc, argv);
    
    // All Kokkos operations now automatically profiled!
    Kokkos::parallel_for("MyKernel", N, KOKKOS_LAMBDA(int i) {
        // ...
    });
    
    Kokkos::finalize();
    return 0;
}
```

**2. Build**:
```bash
cmake -S . -B build -DUSE_CUDA=ON -DENABLE_KOKKOS=ON
cmake --build build -j
```

**3. Profile**:
```bash
nsys profile -t cuda,nvtx -o kokkos_profile ./build/matmul_kokkos_nvtx
nsys-ui kokkos_profile.nsys-rep
```

### What Gets Annotated

Automatically annotates:
- `parallel_for` - Green
- `parallel_reduce` - Blue
- `parallel_scan` - Cyan
- `fence` - Yellow
- `deep_copy` - Orange
- Spaces (Cuda, Host, etc.) - Magenta
- Views - Red
- Regions - Custom color

### Benefits

- **Zero boilerplate**: No manual NVTX calls needed
- **Automatic**: All Kokkos operations profiled
- **Color-coded**: Easy to identify operation types
- **Low overhead**: <1% performance impact

### Example Output

In Nsight Systems timeline, you'll see:
```
[parallel_for: MyKernel     ] (Green bar)
[deep_copy: host->device    ] (Orange bar)
[parallel_reduce: Sum       ] (Blue bar)
[fence                      ] (Yellow bar)
```

---

## Troubleshooting

### "nsys: command not found"

Add CUDA toolkit to PATH:
```bash
export PATH=/usr/local/cuda/bin:$PATH
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
```

### "Permission denied" on profiling

Enable profiling permissions:
```bash
# Temporary (until reboot)
sudo sh -c 'echo 1 >/proc/sys/kernel/perf_event_paranoid'

# Permanent
echo 'kernel.perf_event_paranoid=1' | sudo tee -a /etc/sysctl.conf
```

### Large .nsys-rep files

Filter traces:
```bash
# Only CUDA and NVTX
nsys profile -t cuda,nvtx ./app

# Shorter duration
nsys profile --duration=10 ./app
```

### ncu collects too much data

Use targeted sections:
```bash
# Only speed of light
ncu --section SpeedOfLight -o quick ./app

# Skip expensive metrics
ncu --set full --section '!Regex' ./app
```

### Kernel not showing in profile

**Solutions**:
- Build with `-lineinfo` flag
- Check kernel actually runs
- Filter by kernel name: `--kernel-name "mykernel"`
- Use `--import-source on` with ncu

### Application crashes during profiling

**Solutions**:
1. Run without profiler to verify app works
2. Reduce problem size for profiling
3. Check for race conditions (profiling may change timing)
4. Try without optimizations: `-O0`

### NVTX markers not visible

**Solutions**:
1. Include NVTX: `#include <nvtx3/nvToolsExt.h>`
2. Link NVTX library: `-lnvToolsExt`
3. Profile with: `nsys profile -t cuda,nvtx`
4. For Kokkos connector: Call `initialize_kokkos_nvtx_connector()` before `Kokkos::initialize()`

---

## CLI Quick Reference

### Essential Commands

```bash
# Check environment
nvidia-smi
nvcc --version
nsys --version
ncu --version

# Timeline profile
nsys profile -o out ./app
nsys stats out.nsys-rep

# Kernel analysis
ncu --set full -o out ./app
ncu --import out.ncu-rep --page SpeedOfLight

# Filter specific kernel
ncu --kernel-name "mykernel" ./app

# Profile with NVTX
nsys profile -t cuda,nvtx -o out ./app
```

### Build Commands

```bash
# From repo root
cmake -S . -B build -DUSE_CUDA=ON -DENABLE_LINEINFO=ON
cmake --build build -j

# Specific architecture
cmake -S . -B build -DUSE_CUDA=ON -DCUDA_ARCH_SM70=ON  # V100
cmake -S . -B build -DUSE_CUDA=ON -DCUDA_ARCH_SM80=ON  # A100
cmake -S . -B build -DUSE_CUDA=ON -DCUDA_ARCH_SM90=ON  # H100

# With Kokkos
cmake -S . -B build -DUSE_CUDA=ON -DENABLE_KOKKOS=ON \
    -DKOKKOS_INSTALL_DIR=/path/to/kokkos
```

### nsys Options

```bash
# Common traces
-t cuda,nvtx,cublas,osrt

# Capture specific region
--capture-range=cudaProfilerApi

# Duration limit
--duration=30

# Output format
--stats=true

# Multiple processes
--trace-fork-before-exec=true
```

### ncu Options

```bash
# Metric sets
--set full              # All metrics
--set detailed          # Detailed metrics
--set roofline          # Roofline analysis

# Specific sections
--section SpeedOfLight
--section MemoryWorkloadAnalysis
--section ComputeWorkloadAnalysis
--section Occupancy

# Kernel filtering
--kernel-name "mykernel"
--kernel-regex ".*gemm.*"
--kernel-name-base demangled

# Multiple runs
--launch-count 10       # Profile 10 kernel launches
```

### Key Metrics

| Metric | Good | Bad | Meaning |
|--------|------|-----|---------|
| SM Throughput | >60% | <40% | Compute utilization |
| Memory Throughput | >60% | <40% | Bandwidth usage |
| Occupancy | >50% | <25% | Thread utilization |
| L1 Cache Hit | >80% | <50% | Cache locality |
| Load Efficiency | >80% | <50% | Memory coalescing |

---

## GPU Architecture Support

| GPU | Architecture | Compute Capability | Build Flag | Tensor Cores |
|-----|--------------|-------------------|------------|--------------|
| P100 | Pascal | 6.0 | - | No |
| V100 | Volta | 7.0 | `-DCUDA_ARCH_SM70=ON` | FP16 |
| T4 | Turing | 7.5 | `-DCUDA_ARCH_SM75=ON` | FP16, INT8 |
| A100 | Ampere | 8.0 | `-DCUDA_ARCH_SM80=ON` | FP64, TF32, BF16, FP16, INT8 |
| RTX 3090 | Ampere | 8.6 | `-DCUDA_ARCH_SM86=ON` | TF32, BF16, FP16, INT8 |
| H100 | Hopper | 9.0 | `-DCUDA_ARCH_SM90=ON` | FP8, FP16, BF16, TF32, INT8 |

---

## Best Practices

1. **Always build with `-lineinfo`** for source-level profiling
2. **Start with nsys** for overview, then ncu for details
3. **Filter kernels** to reduce profiling overhead
4. **Use NVTX** to mark important code regions
5. **Profile representative workloads** - not toy sizes
6. **Compare to cuBLAS** as baseline
7. **Check both SM% and Memory%** to identify bottleneck
8. **Use Tensor Cores** for matrix operations when available

---

## External Resources

- [Nsight Systems Documentation](https://docs.nvidia.com/nsight-systems/)
- [Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA Samples](https://github.com/NVIDIA/cuda-samples)
- [Tensor Core Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#wmma)

---

**Last Updated**: 2026-12-14  
**Primary Tools**: nsys (timeline), ncu (kernel analysis), NVTX (annotations)  
**Location**: examples/nvidia/

**Start profiling**: `nsys profile -o out ./your_app`
