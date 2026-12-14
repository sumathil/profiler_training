# AMD GPU Profiling - Complete Guide

**Comprehensive guide to profiling AMD ROCm/HIP applications.**

This document consolidates all AMD profiling documentation into one place. Everything you need for AMD GPU profiling is here.

---

## Table of Contents

1. [Quick Start (15 Minutes)](#quick-start-15-minutes)
2. [Understanding GPU Performance](#understanding-gpu-performance)
3. [AMD Tools Reference](#amd-tools-reference)
4. [Examples in This Directory](#examples-in-this-directory)
5. [Training Workshop (1 Hour)](#training-workshop-1-hour)
6. [Optimization Patterns](#optimization-patterns)
7. [Advanced Workflows](#advanced-workflows)
8. [NVIDIA to AMD Comparison](#nvidia-to-amd-comparison)
9. [Troubleshooting](#troubleshooting)
10. [CLI Quick Reference](#cli-quick-reference)

---

## Quick Start (15 Minutes)

### Prerequisites Check

```bash
rocm-smi              # See your GPU
hipcc --version       # Check ROCm compiler
rocprofv3 --version   # Check profiler (always available with ROCm 6.x+)
```

### Build Examples

```bash
# From repository root
cd ../..
cmake -S . -B build_amd -DUSE_AMD=ON -DENABLE_LINEINFO=ON
cmake --build build_amd -j

# Or use convenience script
./scripts/build_amd.sh
```

### Your First Profile

```bash
# 1. Run without profiling
./build_amd/matmul_hip

# 2. Profile with rocprofv3
rocprofv3 --stats ./build_amd/matmul_hip

# 3. View results
cat results.csv

# 4. Timeline trace (for visualization)
rocprofv3 --sys-trace --hip-trace ./build_amd/matmul_hip
# View results.json in chrome://tracing or https://ui.perfetto.dev
```

**What to look for**:
- Kernel execution time (TotalDuration column in results.csv)
- Number of kernel calls (Calls column)
- Compare naive vs optimized versions

### Quick Comparison

```bash
# Profile naive version
rocprofv3 --stats ./build_amd/matmul_hip
mv results.csv naive_results.csv

# Profile optimized version
rocprofv3 --stats ./build_amd/matmul_rocblas
mv results.csv rocblas_results.csv

# Compare kernel times
grep "matmul\|gemm" naive_results.csv rocblas_results.csv
```

---

## Understanding GPU Performance

### The 3 Numbers That Matter

#### 1. VALU Utilization (Compute)
**What**: % of vector ALU units actively working  
**Good**: >60%  
**Bad**: <40% → waiting on memory

#### 2. Memory Bandwidth (HBM)
**What**: % of HBM bandwidth being used  
**Good**: >60%  
**Bad**: <40% → underutilizing memory

#### 3. Wavefront Occupancy (Threads)
**What**: % of maximum wavefronts running  
**Good**: >50%  
**Bad**: <25% → GPU mostly empty

### The 4 Performance Patterns

| Pattern | Compute% | Memory% | Occupancy% | What to Do |
|---------|----------|---------|-----------|------------|
| **Memory-Bound** | <40% | >70% | >50% | Optimize memory (LDS, coalescing) |
| **Compute-Bound** | >70% | <40% | >50% | Well optimized |
| **Balanced** | >60% | >60% | >50% | Excellent |
| **Broken** | <40% | <40% | <30% | Fix occupancy |

**Note**: rocprofv3 provides basic timing. For detailed hardware metrics, use optional rocprofiler-compute.

---

## AMD Tools Reference

### rocprofv3 (Primary Tool)

**Always available** with ROCm 6.x+. One tool for both timeline and kernel stats.

#### Basic Profiling
```bash
# Kernel statistics
rocprofv3 --stats ./myapp
cat results.csv
```

**CSV columns**:
- `Name`: Kernel or operation name
- `Calls`: Number of launches
- `TotalDuration`: Total time (ns)
- `AverageTime`: Average per call
- `Percentage`: % of total time

#### Timeline Tracing
```bash
# Generate timeline
rocprofv3 --sys-trace --hip-trace ./myapp

# View results.json in:
# - Chrome: chrome://tracing
# - Perfetto: https://ui.perfetto.dev
```

#### With Timestamps
```bash
rocprofv3 --stats --timestamp on ./myapp
```

#### With ROCTx Annotations
```bash
# In your code:
#include <roctx.h>
roctxRangePush("Region Name");
// code
roctxRangePop();

# Profile with roctx
rocprofv3 --sys-trace --roctx-trace ./myapp
```

### Advanced Tools (Optional)

**rocprofiler-compute** (formerly Omniperf)
- Detailed hardware metrics (like NVIDIA's ncu)
- Requires separate installation
- Use after rocprofv3 identifies bottleneck

**rocprofiler-systems** (formerly Omnitrace)
- System-wide tracing
- Requires separate installation
- For application-level profiling

**For training**: rocprofv3 is sufficient!

### Tool Comparison

| Task | NVIDIA | AMD |
|------|--------|-----|
| Timeline | nsys | rocprofv3 --sys-trace |
| Kernel stats | ncu | rocprofv3 --stats |
| Detailed metrics | ncu --set full | rocprofiler-compute (optional) |

**Key difference**: AMD uses one tool (rocprofv3) for both timeline and kernel stats!

---

## Examples in This Directory

### Matrix Multiplication

**[matrix_multiply.hip](matrix_multiply.hip)** - HIP kernel
- Global memory only
- Baseline performance
- Use for comparison

**[matrix_multiply_rocblas.hip](matrix_multiply_rocblas.hip)** - Library comparison
- Custom kernel vs rocBLAS GEMM
- Shows performance ceiling
- 50-100x speedup typical

**Usage**:
```bash
# Build
./scripts/build_amd.sh

# Run
./build_amd/matmul_hip
./build_amd/matmul_rocblas

# Profile and compare
rocprofv3 --stats ./build_amd/matmul_hip
mv results.csv hip_results.csv

rocprofv3 --stats ./build_amd/matmul_rocblas
mv results.csv rocblas_results.csv

diff hip_results.csv rocblas_results.csv
```

### Stencil Operations

**[stencil_2d_benchmark.hip](stencil_2d_benchmark.hip)** - Basic 2D stencil
- Memory-bound pattern
- Global memory access

**[stencil_2d_tiled.hip](stencil_2d_tiled.hip)** - LDS optimized
- Uses Local Data Share (AMD's shared memory)
- Reduced global memory traffic
- 2-3x speedup

### Roofline Analysis

**[roofline_demo.hip](roofline_demo.hip)** - Performance bounds
- Demonstrates compute vs memory bounds
- Shows theoretical limits

### Profiling Annotations

**[profiling_annotations.hip](profiling_annotations.hip)** - roctx usage
- Custom annotations for regions
- Better timeline visualization

---

## Training Workshop (1 Hour)

### Why Profile GPUs? (5 min)

GPUs fail invisibly:
- Kernel uses only 20% of GPU
- Memory transfers dominate
- Threads sit idle
- Much slower than rocBLAS

**Real example**:
```
Naive HIP:    8.0 ms  →    260 GFLOPS
rocBLAS:      0.08 ms → 26,000 GFLOPS (100x faster!)
```

### Quick Win (15 min)

Compare implementations:
```bash
# Profile naive
rocprofv3 --stats ./build_amd/matmul_hip
mv results.csv naive_results.csv

# Profile rocBLAS
rocprofv3 --stats ./build_amd/matmul_rocblas
mv results.csv rocblas_results.csv

# Compare
grep "matmul\|gemm" naive_results.csv
grep "matmul\|gemm" rocblas_results.csv
```

### Understanding rocprofv3 Output (10 min)

**Example results.csv**:
```
Name,Calls,TotalDuration(ns),AverageTime(ns),Percentage
matmul_kernel,1,50234567,50234567,99.5
hipMemcpy HtoD,2,145234,72617,0.3
hipMemcpy DtoH,1,98123,98123,0.2
```

**What it tells you**:
- Kernel takes 50ms (99.5% of time)
- Memory copies are fast (0.5%) - not the bottleneck
- Only 1 kernel launch - no overhead problem

### Hands-On Exercises (20 min)

**Exercise 1**: Compare implementations
```bash
# HIP kernel
rocprofv3 --stats ./build_amd/matmul_hip
cp results.csv hip_results.csv

# rocBLAS
rocprofv3 --stats ./build_amd/matmul_rocblas
cp results.csv rocblas_results.csv

# Calculate speedup from TotalDuration values
```

**Exercise 2**: Timeline visualization
```bash
# Generate trace
rocprofv3 --sys-trace --hip-trace ./build_amd/matmul_hip

# Upload results.json to chrome://tracing
# Look for:
# - Kernel execution on GPU timeline
# - Memory copy operations
# - CPU/GPU overlap
```

### Tool Selection (5 min)

| Task | Command |
|------|---------|
| Find slow code | `rocprofv3 --sys-trace ./app` |
| Kernel timing | `rocprofv3 --stats ./app` |
| Compare versions | rocprofv3 both, compare CSV |

### Your Workflow (10 min)

**5-step recipe**:

1. **Baseline**: `rocprofv3 --stats ./myapp`
2. **Identify hot kernel**: Check TotalDuration column
3. **Timeline** (if needed): `rocprofv3 --sys-trace ./myapp`
4. **Optimize**: Based on profiling data
5. **Verify**: Profile v2, compare CSV results

### Takeaways (5 min)

**Commands to remember**:
```bash
# Basic profiling
rocprofv3 --stats ./myapp
cat results.csv

# Timeline
rocprofv3 --sys-trace --hip-trace ./myapp
# View results.json in chrome://tracing
```

---

## Optimization Patterns

### Memory Optimization

#### Pattern 1: Non-Coalesced Memory Access

**Problem**: Low memory bandwidth despite high traffic

**Identify**:
```bash
rocprofv3 --stats ./app
# Look for high kernel time with memory-bound pattern
```

**Bad Code** (strided access):
```cpp
// Column-major access (non-coalesced)
__global__ void transpose_bad(float* in, float* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        out[x * height + y] = in[y * width + x];  // Strided write!
    }
}
```

**Good Code** (use LDS):
```cpp
// Use shared memory for coalesced access
__global__ void transpose_good(float* in, float* out, int width, int height) {
    __shared__ float tile[32][33];  // +1 to avoid bank conflicts
    
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    
    // Coalesced read
    if (x < width && y < height) {
        tile[threadIdx.y][threadIdx.x] = in[y * width + x];
    }
    __syncthreads();
    
    // Swap coordinates for transpose
    x = blockIdx.y * 32 + threadIdx.x;
    y = blockIdx.x * 32 + threadIdx.y;
    
    // Coalesced write
    if (x < height && y < width) {
        out[y * height + x] = tile[threadIdx.x][threadIdx.y];
    }
}
```

**Verification**: Expect 6-8x speedup

#### Pattern 2: Excessive Global Memory Traffic

**Problem**: Reloading same data from global memory

**Solution**: Use LDS (Local Data Share - AMD's shared memory)

**Example** (matrix multiply):
```cpp
__global__ void matmul_lds(float* A, float* B, float* C, int N) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE_SIZE + ty;
    int col = blockIdx.x * TILE_SIZE + tx;
    
    float sum = 0.0f;
    
    for (int tile = 0; tile < N/TILE_SIZE; ++tile) {
        // Load tile into LDS
        As[ty][tx] = A[row * N + tile * TILE_SIZE + tx];
        Bs[ty][tx] = B[(tile * TILE_SIZE + ty) * N + col];
        __syncthreads();
        
        // Compute with LDS data
        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }
    
    C[row * N + col] = sum;
}
```

### Compute Optimization

#### Pattern 3: Expensive Operations

**Problem**: Using slow math operations

**Identify**: High compute time, low memory usage

**Solutions**:
```cpp
// Use fast math intrinsics
__global__ void optimize_math(float* data, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // Slow
        float x = sqrt(data[i]);
        
        // Fast (use built-in)
        float y = __fsqrt_rn(data[i]);  // Fast square root
        
        // For division
        float z = __fdividef(1.0f, data[i]);  // Fast reciprocal
    }
}
```

### Occupancy Optimization

#### Pattern 4: Low Occupancy

**Problem**: Too few wavefronts per CU

**Identify**:
```bash
# Low kernel performance despite good memory/compute
# Likely: using too many resources per thread
```

**Solutions**:
1. **Reduce register usage**
   ```cpp
   // Reuse variables instead of declaring many
   ```

2. **Reduce LDS usage**
   ```cpp
   // Use smaller tiles or dynamic allocation
   ```

3. **Adjust block size**
   ```cpp
   // Try 256 threads per block instead of 1024
   dim3 block(16, 16);  // 256 threads
   dim3 grid((N+15)/16, (N+15)/16);
   ```

### Launch Configuration

#### Pattern 5: Poor Block Size

**Problem**: Suboptimal thread block dimensions

**Guidelines**:
- **Minimum**: 64 threads per block (1 wavefront)
- **Recommended**: 256 threads per block (4 wavefronts)
- **Maximum**: 1024 threads per block

**Examples**:
```cpp
// Good for 2D problems
dim3 block(16, 16);  // 256 threads
dim3 grid((width+15)/16, (height+15)/16);

// Good for 1D problems
int threads = 256;
int blocks = (n + threads - 1) / threads;
```

---

## Advanced Workflows

### Workflow 1: Find Bottleneck

```bash
# Profile
rocprofv3 --stats ./myapp

# Check results, sort by duration
cat results.csv | sort -t',' -k3 -nr | head -10

# Identify slowest kernel
# Compare to library baseline
rocprofv3 --stats ./myapp_with_rocblas
```

### Workflow 2: Timeline Analysis

```bash
# Generate trace
rocprofv3 --sys-trace --hip-trace ./myapp

# View in browser (chrome://tracing)
# Look for:
# - Kernel execution time
# - CPU/GPU overlap (or lack of)
# - Memory copy operations
# - Idle time
```

### Workflow 3: Optimization Iteration

```bash
# Baseline
rocprofv3 --stats ./app_v1
cp results.csv v1.csv

# After optimization
rocprofv3 --stats ./app_v2
cp results.csv v2.csv

# Compare
grep "my_kernel" v1.csv v2.csv
# Calculate speedup
```

### Workflow 4: Multi-Version Comparison

```bash
# Profile all versions
for version in v1 v2 v3; do
    rocprofv3 --stats ./app_${version}
    mv results.csv ${version}_results.csv
done

# Extract and compare
for version in v1 v2 v3; do
    echo "=== $version ==="
    grep "my_kernel" ${version}_results.csv
done
```

### Workflow 5: Roofline Analysis

Build performance model:

```bash
# Profile with detailed metrics (requires rocprofiler-compute)
omniperf profile -n myapp -- ./myapp
omniperf analyze -p workload/myapp --roof-only

# Or manual roofline:
# 1. Measure peak bandwidth: Run memory benchmark
# 2. Measure peak compute: Run compute benchmark
# 3. Measure your kernel: Get FLOPs and bytes transferred
# 4. Plot operational intensity vs performance
```

---

## NVIDIA to AMD Comparison

### Terminology

| Concept | NVIDIA | AMD |
|---------|--------|-----|
| Compute unit | SM (Streaming Multiprocessor) | CU (Compute Unit) |
| Thread group | Warp (32 threads) | Wavefront (64 threads) |
| Shared memory | Shared memory | LDS (Local Data Share) |
| Memory | GDDR6/HBM2 | HBM2/HBM2e/HBM3 |
| Math instruction | CUDA core | VALU (Vector ALU) |

### Profiling Tools

| Task | NVIDIA | AMD |
|------|--------|-----|
| Timeline profiling | `nsys profile` | `rocprofv3 --sys-trace` |
| Kernel analysis | `ncu --set full` | `rocprofv3 --stats` |
| Detailed metrics | `ncu` | `rocprofiler-compute` |
| View timeline | nsys-ui | chrome://tracing |

### Code Conversion

**CUDA to HIP**:
```cpp
// CUDA
#include <cuda_runtime.h>
cudaMalloc(&d_data, size);
cudaMemcpy(d_data, h_data, size, cudaMemcpyHostToDevice);
kernel<<<grid, block>>>(d_data);
cudaDeviceSynchronize();
cudaFree(d_data);

// HIP (almost identical)
#include <hip/hip_runtime.h>
hipMalloc(&d_data, size);
hipMemcpy(d_data, h_data, size, hipMemcpyHostToDevice);
hipLaunchKernelGGL(kernel, grid, block, 0, 0, d_data);
hipDeviceSynchronize();
hipFree(d_data);
```

**Shared Memory**:
```cpp
// CUDA
__shared__ float sdata[256];

// HIP (identical)
__shared__ float sdata[256];
```

### GPU Architecture

| GPU | Architecture | Target | Build Flag |
|-----|-------------|--------|------------|
| MI100 | CDNA1 | gfx908 | `-DAMD_ARCH_GFX908=ON` |
| MI210/MI250 | CDNA2 | gfx90a | `-DAMD_ARCH_GFX90A=ON` |
| MI300 | CDNA3 | gfx942 | `-DAMD_ARCH_GFX942=ON` |

---

## Troubleshooting

### "rocprofv3: command not found"

**Check ROCm version**:
```bash
rocm-smi --version
```

**If ROCm >= 6.0**: Add to PATH
```bash
export PATH=$ROCM_PATH/bin:$PATH
echo 'export PATH=$ROCM_PATH/bin:$PATH' >> ~/.bashrc
```

**If ROCm < 6.0**: Use legacy rocprof
```bash
rocprof --stats ./app
```

### "results.csv is empty"

**Solutions**:
1. Check kernel actually runs: `./app` without profiler first
2. Try with timestamp: `rocprofv3 --stats --timestamp on ./app`
3. Check stderr for errors
4. Verify app runs without crashes

### "Permission denied" errors

Adjust perf_event_paranoid:
```bash
# Check current setting
cat /proc/sys/kernel/perf_event_paranoid

# If > 1, may need to lower (requires sudo)
sudo sysctl -w kernel.perf_event_paranoid=1
```

### Timeline not showing kernels

**Solutions**:
1. Build with debug info: `-g` flag
2. Use both flags: `--sys-trace --hip-trace`
3. Check results.json exists and not empty
4. Try different viewer (chrome://tracing vs Perfetto)

### Application crashes during profiling

**Solutions**:
1. Run without profiler to verify app works
2. Reduce problem size for profiling
3. Check for race conditions (profiling may change timing)
4. Disable optimizations temporarily: `-O0`

### Slow profiling

**Solutions**:
1. Use `--stats` only (faster than `--sys-trace`)
2. Profile shorter runs
3. Filter specific kernels if possible

### Missing symbols in trace

**Solutions**:
1. Build with `-g` for debug symbols
2. Use `-DENABLE_LINEINFO=ON` in CMake
3. Don't strip binaries

---

## CLI Quick Reference

### Basic Commands

```bash
# Check GPU
rocm-smi

# Check tools
rocprofv3 --version
hipcc --version

# Basic profiling
rocprofv3 --stats ./app
cat results.csv

# Timeline trace
rocprofv3 --sys-trace --hip-trace ./app
# View results.json in chrome://tracing

# With timestamps
rocprofv3 --stats --timestamp on ./app

# With ROCTx annotations
rocprofv3 --sys-trace --roctx-trace ./app
```

### Build Commands

```bash
# From repo root
cmake -S . -B build_amd -DUSE_AMD=ON -DENABLE_LINEINFO=ON
cmake --build build_amd -j

# Specific architecture
cmake -S . -B build_amd -DUSE_AMD=ON -DAMD_ARCH_GFX908=ON  # MI100
cmake -S . -B build_amd -DUSE_AMD=ON -DAMD_ARCH_GFX90A=ON  # MI210/MI250
cmake -S . -B build_amd -DUSE_AMD=ON -DAMD_ARCH_GFX942=ON  # MI300
```

### Comparison Workflow

```bash
# Profile two versions
rocprofv3 --stats ./app_v1
mv results.csv v1.csv

rocprofv3 --stats ./app_v2
mv results.csv v2.csv

# Compare
diff v1.csv v2.csv
grep "kernel_name" v1.csv v2.csv
```

### Useful rocm-smi Commands

```bash
# GPU info
rocm-smi --showproductname

# Temperature and power
rocm-smi --showtemp --showpower

# Memory usage
rocm-smi --showmeminfo VRAM

# Reset GPU (if needed)
rocm-smi --gpureset
```

---

## Best Practices

1. **Use rocprofv3** (not legacy rocprof) on ROCm 6.x+
2. **Start with --stats** to find hot kernels
3. **Compare to rocBLAS** as baseline
4. **Use --sys-trace** for visual understanding
5. **Build with debug info** (-g) for better traces
6. **Profile representative workloads** - not toy sizes
7. **Verify without profiler** before profiling
8. **Use ROCTx** to mark important regions

---

## External Resources

- [ROCm Documentation](https://rocm.docs.amd.com/)
- [rocprofv3 Guide](https://rocm.docs.amd.com/projects/rocprofiler/)
- [rocprofiler-compute](https://rocm.docs.amd.com/projects/rocprofiler-compute/) (optional)
- [HIP Programming Guide](https://rocm.docs.amd.com/projects/HIP/)
- [AMD GPU Architecture](https://www.amd.com/en/products/server-accelerators.html)

---

**Last Updated**: 2026-12-14  
**Primary Tool**: rocprofv3 (ROCm 6.x+)  
**Location**: examples/amd/

**Start profiling**: `rocprofv3 --stats ./your_app`
