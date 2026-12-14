# NVIDIA and AMD Example Parity

This document shows the complete parity between NVIDIA and AMD examples for training purposes.

## File-by-File Comparison

### Documentation

| File Type | NVIDIA | AMD | Status |
|-----------|--------|-----|--------|
| Main Guide | `nvidia/README.md` (15 KB) | `amd/README.md` (10 KB) |  Complete |
| Quick Start | `nvidia/QUICKSTART.md` (6 KB) | `amd/QUICKSTART.md` (7 KB) |  Complete |
| File Index | `nvidia/INDEX.md` (11 KB) | `amd/INDEX.md` (7 KB) |  Complete |
| Comparison Guide | `amd/NVIDIA_AMD_COMPARISON.md` (11 KB) | Same file |  Shared |

### Code Examples

| Example Type | NVIDIA | AMD | Purpose |
|--------------|--------|-----|---------|
| **Matrix Multiply (Naive)** | `nvidia/matrix_multiply.cu` | `amd/matrix_multiply.hip` | Baseline implementation |
| **Matrix Multiply (Optimized)** | `nvidia/matrix_multiply_shared.cu` | `amd/matrix_multiply.hip` (includes tiled) | Shared memory/LDS optimization |
| **Matrix Multiply (Library)** | `nvidia/matrix_multiply_cublas.cu` | `amd/matrix_multiply_rocblas.hip` | Library comparison |
| **PyTorch Training** | `nvidia/mnist_cuda.py` | `amd/mnist_rocm.py` | ML framework profiling |

### Configuration Files

| File Type | NVIDIA | AMD | Purpose |
|-----------|--------|-----|---------|
| Build Config | `nvidia/CMakeLists.txt` | `amd/CMakeLists.txt` | CMake build setup |
| Metrics Config | `nvidia/metrics.txt` | `amd/metrics.txt` | Profiler metrics |
| Git Ignore | `nvidia/.gitignore` | `amd/.gitignore` | Version control |

### Automation Scripts

| Script Type | NVIDIA | AMD | Purpose |
|-------------|--------|-----|---------|
| Profiling Automation | `nvidia/profile_all.sh` | `amd/profile_all.sh` | Automated profiling |

## Feature Parity Matrix

### Documentation Features

| Feature | NVIDIA | AMD |
|---------|--------|-----|
| Installation instructions |  |  |
| Tool overview |  |  |
| Basic usage examples |  |  |
| Advanced features |  |  |
| Profiling workflows |  |  |
| Troubleshooting guide |  |  |
| Quick start guide |  |  |
| File index |  |  |

### Code Example Features

| Feature | NVIDIA | AMD |
|---------|--------|-----|
| Naive matrix multiply |  |  |
| Shared memory optimization |  |  (LDS) |
| Library comparison (BLAS) |  (cuBLAS) |  (rocBLAS) |
| PyTorch ML example |  |  |
| Profiling annotations |  (NVTX) |  (roctx) |
| Source comments |  |  |
| Result verification |  |  |

### Profiling Tool Coverage

| Profiling Aspect | NVIDIA | AMD |
|------------------|--------|-----|
| **Timeline Profiling** | Nsight Systems | rocprof + rocprofiler-systems |
| **Kernel Analysis** | Nsight Compute | rocprofiler-compute (Omniperf) |
| **Code Annotations** | NVTX | roctx |
| **Basic Stats** | nsys stats | rocprof --stats |
| **Custom Metrics** | ncu --metrics-file | rocprof -i metrics.txt |
| **Timeline Visualization** | Nsight Systems GUI | Chrome Tracing / Perfetto |
| **Kernel Visualization** | Nsight Compute GUI | Omniperf Web UI |

### Automation Features

| Feature | NVIDIA | AMD |
|---------|--------|-----|
| Tool detection |  |  |
| Executable finding |  |  |
| Timeline profiling |  |  |
| Kernel analysis |  |  |
| Report generation |  |  |
| CSV export |  |  |
| Color-coded output |  |  |
| Error handling |  |  |

## Directory Structure Comparison

### NVIDIA Structure
```
examples/nvidia/
├── README.md              # Main guide (15 KB)
├── QUICKSTART.md          # Quick start (6 KB)
├── INDEX.md               # File index (11 KB)
├── CMakeLists.txt         # Build config
├── metrics.txt            # Profiler metrics
├── .gitignore             # Version control
├── matrix_multiply.cu     # Naive implementation
├── matrix_multiply_shared.cu  # Shared memory
├── matrix_multiply_cublas.cu  # cuBLAS comparison
├── mnist_cuda.py          # PyTorch example
├── profile_all.sh         # Automation script
└── utils.h                # Helper utilities
```

### AMD Structure
```
examples/amd/
├── README.md              # Main guide (10 KB)
├── QUICKSTART.md          # Quick start (7 KB)
├── INDEX.md               # File index (7 KB)
├── NVIDIA_AMD_COMPARISON.md  # Cross-platform guide
├── CMakeLists.txt         # Build config
├── metrics.txt            # Profiler metrics
├── .gitignore             # Version control
├── matrix_multiply.hip    # HIP implementation (all versions)
├── matrix_multiply_rocblas.hip  # rocBLAS comparison
├── mnist_rocm.py          # PyTorch example
└── profile_all.sh         # Automation script
```

## Equivalent Tool Commands

### Timeline Profiling

| Task | NVIDIA | AMD |
|------|--------|-----|
| Basic timeline | `nsys profile -o out ./app` | `rocprof --sys-trace --hip-trace ./app` |
| With API trace | `nsys profile -t cuda,nvtx ./app` | `rocprof --hip-trace --hsa-trace ./app` |
| Python profiling | `nsys profile python script.py` | `rocprof --hip-trace python script.py` |

### Kernel Analysis

| Task | NVIDIA | AMD |
|------|--------|-----|
| Full metrics | `ncu --set full -o out ./app` | `rocprof-compute profile -n out -- ./app` |
| Quick stats | `ncu --set basic ./app` | `rocprof --stats ./app` |
| Custom metrics | `ncu --metrics-file metrics.txt ./app` | `rocprof -i metrics.txt ./app` |

### Viewing Results

| Task | NVIDIA | AMD |
|------|--------|-----|
| GUI timeline | `nsys-ui out.nsys-rep` | Upload .proto to perfetto.dev |
| GUI kernel | `ncu-ui out.ncu-rep` | `rocprof-compute analyze --gui` |
| CLI stats | `nsys stats out.nsys-rep` | `cat results.stats.csv` |

## Training Exercise Parity

### Beginner Exercises

| Exercise | NVIDIA Version | AMD Version |
|----------|---------------|-------------|
| Build and run example |  `cmake + make + run` |  `cmake + make + run` |
| First profile |  `nsys profile` |  `rocprof --stats` |
| View timeline |  Nsight Systems GUI |  Chrome Tracing |
| Understand metrics |  Check SM % |  Check VALU % |

### Intermediate Exercises

| Exercise | NVIDIA Version | AMD Version |
|----------|---------------|-------------|
| Compare implementations |  Naive vs Shared |  Naive vs Tiled |
| Kernel deep dive |  Nsight Compute |  rocprofiler-compute |
| Memory analysis |  MemoryWorkloadAnalysis |  FetchSize/WriteSize |
| Library comparison |  vs cuBLAS |  vs rocBLAS |

### Advanced Exercises

| Exercise | NVIDIA Version | AMD Version |
|----------|---------------|-------------|
| Code annotations |  NVTX ranges |  roctx ranges |
| PyTorch profiling |  mnist_cuda.py |  mnist_rocm.py |
| Automated profiling |  profile_all.sh |  profile_all.sh |
| Custom metrics |  metrics.txt |  metrics.txt |

## Build Command Parity

### NVIDIA Build
```bash
# Basic build
cmake -S . -B build -DUSE_CUDA=ON -DENABLE_LINEINFO=ON
cmake --build build -j

# Architecture-specific (A100)
cmake -S . -B build -DUSE_CUDA=ON -DCUDA_ARCH_SM80=ON

# Outputs
build/matmul_cuda
build/matmul_cuda_shared
build/matmul_cuda_cublas
```

### AMD Build
```bash
# Basic build
cmake -S . -B build_amd -DUSE_AMD=ON -DENABLE_LINEINFO=ON
cmake --build build_amd -j

# Architecture-specific (MI250)
cmake -S . -B build_amd -DUSE_AMD=ON -DAMD_ARCH_GFX90A=ON

# Outputs
build_amd/matmul_hip
build_amd/matmul_rocblas
```

## Profiling Command Parity

### Quick Stats
```bash
# NVIDIA
nsys profile -o profile ./build/matmul_cuda

# AMD
rocprof --stats ./build_amd/matmul_hip
```

### Detailed Analysis
```bash
# NVIDIA
ncu --set full -o analysis ./build/matmul_cuda

# AMD
rocprof-compute profile -n analysis -- ./build_amd/matmul_hip
```

### Python Profiling
```bash
# NVIDIA
nsys profile -t cuda,nvtx,cudnn \
  --capture-range=cudaProfilerApi \
  -o mnist python nvidia/mnist_cuda.py

# AMD
rocprof --stats --hip-trace \
  python amd/mnist_rocm.py
```

## Content Size Comparison

| Category | NVIDIA | AMD | Difference |
|----------|--------|-----|------------|
| **Documentation** | ~32 KB | ~24 KB | NVIDIA +33% (more detailed) |
| **Code Examples** | ~47 KB | ~15 KB | NVIDIA +213% (separate files) |
| **Automation** | ~12 KB | ~8 KB | NVIDIA +50% (more features) |
| **Total** | ~91 KB | ~47 KB | NVIDIA +94% |

**Note:** NVIDIA examples are larger because:
- Separate files for each optimization level (AMD combines them)
- More detailed documentation for each tool
- NVTX annotations add code
- More comprehensive automation script

## Key Differences

### Architecture Differences
- **Warp vs Wavefront**: NVIDIA uses 32 threads, AMD uses 64 threads
- **Shared Memory vs LDS**: Same concept, different names
- **SM vs CU**: Streaming Multiprocessor vs Compute Unit

### Tool Differences
- **NVIDIA**: Separate tools for timeline (Nsight Systems) and kernel analysis (Nsight Compute)
- **AMD**: rocprof does both basic and advanced profiling, with optional tools for detailed analysis

### Workflow Differences
- **NVIDIA**: GUI-heavy workflow with dedicated applications
- **AMD**: Command-line first with browser-based visualization (Perfetto, Chrome Tracing)

## Using Both Platforms Together

For comprehensive training covering both platforms:

1. **Start with NVIDIA** (if available) - GUI tools are more intuitive for beginners
2. **Learn concepts** - Occupancy, memory bandwidth, cache utilization
3. **Transfer to AMD** - Apply same concepts with different tools
4. **Compare results** - Understand architectural differences
5. **Use comparison guide** - `amd/NVIDIA_AMD_COMPARISON.md`

## Verification Checklist

- [x] Both platforms have comprehensive README
- [x] Both platforms have QUICKSTART guide
- [x] Both platforms have INDEX documentation
- [x] Both platforms have matrix multiply examples
- [x] Both platforms have library comparison examples
- [x] Both platforms have PyTorch/ML examples
- [x] Both platforms have profiling automation scripts
- [x] Both platforms have metrics configuration files
- [x] Both platforms have build configuration (CMake)
- [x] Both platforms integrate with main build system
- [x] Both platforms have equivalent documentation quality
- [x] Cross-platform comparison guide exists

## Future Enhancements

Potential additions to maintain parity:

1. **Stencil operations** - AMD could add 2D stencil examples to match NVIDIA
2. **Kokkos examples** - Both platforms support Kokkos (already in project)
3. **Advanced optimization** - More optimization levels for both platforms
4. **Multi-GPU examples** - Parallel execution across multiple GPUs
5. **Mixed precision** - FP16/BF16 examples for both platforms

---

**Status**:  Example parity complete for training purposes
**Last Updated**: 2026-11-10
**Maintained by**: Training materials team
