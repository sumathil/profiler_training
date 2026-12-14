# GPU Profiler Training Examples

This directory contains comprehensive training examples for GPU profiling on both NVIDIA and AMD platforms.

## Directory Structure

```
examples/
├── README.md                   # This file
├── EXAMPLE_PARITY.md          # Cross-platform comparison
├── nvidia/                     # All NVIDIA/CUDA examples
│   ├── README.md              # Complete NVIDIA profiling guide
│   ├── QUICKSTART.md          # Fast-track beginner guide
│   ├── INDEX.md               # Detailed file index
│   ├── Matrix multiply examples (naive, shared, cuBLAS)
│   ├── Stencil operation examples (2D)
│   ├── PyTorch/ML examples (MNIST, transformer)
│   ├── profile_all.sh         # Automated profiling
│   └── Configuration files
└── amd/                        # All AMD/ROCm examples
    ├── README.md              # Complete AMD profiling guide
    ├── QUICKSTART.md          # Fast-track beginner guide
    ├── INDEX.md               # Detailed file index
    ├── NVIDIA_AMD_COMPARISON.md  # Cross-platform guide
    ├── Matrix multiply examples (HIP, rocBLAS)
    ├── PyTorch/ML examples (MNIST)
    ├── profile_all.sh         # Automated profiling
    └── Configuration files
```

## Platform-Specific Examples

### NVIDIA Examples (`nvidia/`)

**Matrix Multiplication:**
- `matrix_multiply.cu` - Naive baseline implementation
- `matrix_multiply_shared.cu` - Shared memory optimized
- `matrix_multiply_cublas.cu` - cuBLAS library comparison

**Stencil Operations:**
- `stencil_2d_benchmark.cu` - Basic 2D 5-point stencil
- `stencil_2d_tiled_benchmark.cu` - Tiled/shared memory version
- `stencil_2d_tiled_optimized.cu` - Optimized variants comparison

**PyTorch/ML:**
- `mnist_cuda.py` - MNIST training with NVTX annotations
- `pytorch_profiler_cudart.py` - PyTorch profiler integration
- `cuda_profile_matmul.py` - Matrix multiply benchmarking
- `transformer_lm_amp.py` - Transformer with mixed precision

**Tools Covered:**
- Nsight Systems (timeline profiling)
- Nsight Compute (kernel analysis)
- NVTX (code annotations)
- CUDA Profiler API

### AMD Examples (`amd/`)

**Matrix Multiplication:**
- `matrix_multiply.hip` - HIP implementations (naive, tiled, vectorized)
- `matrix_multiply_rocblas.hip` - rocBLAS library comparison

**PyTorch/ML:**
- `mnist_rocm.py` - MNIST training on ROCm

**Tools Covered:**
- rocprof (basic profiling and metrics)
- rocprofiler-systems (timeline profiling)
- rocprofiler-compute (kernel analysis)
- roctx (code annotations)

## Quick Start

### For NVIDIA Training

```bash
# Build
cmake -S . -B build -DUSE_CUDA=ON -DENABLE_LINEINFO=ON
cmake --build build -j

# Run examples
./build/matmul_cuda
./build/stencil_2d_benchmark
cd examples/nvidia && python mnist_cuda.py

# Profile
cd examples/nvidia
./profile_all.sh
```

See `nvidia/QUICKSTART.md` for detailed instructions.

### For AMD Training

```bash
# Build
cmake -S . -B build_amd -DUSE_AMD=ON -DENABLE_LINEINFO=ON
cmake --build build_amd -j

# Run examples
./build_amd/matmul_hip
cd examples/amd && python mnist_rocm.py

# Profile
cd examples/amd
./profile_all.sh
```

See `amd/QUICKSTART.md` for detailed instructions.

## Cross-Platform Training

For training that covers both platforms:

1. **Start with concepts** - Read `EXAMPLE_PARITY.md` for overview
2. **Learn NVIDIA tools** - Follow `nvidia/QUICKSTART.md`
3. **Learn AMD tools** - Follow `amd/QUICKSTART.md`
4. **Compare approaches** - Review `amd/NVIDIA_AMD_COMPARISON.md`
5. **Practice profiling** - Run automated scripts on both platforms

## Example Equivalents

| Example Type | NVIDIA | AMD |
|--------------|--------|-----|
| Naive matrix multiply | `matrix_multiply.cu` | `matrix_multiply.hip` |
| Optimized matrix multiply | `matrix_multiply_shared.cu` | `matrix_multiply.hip` (tiled) |
| Library comparison | `matrix_multiply_cublas.cu` | `matrix_multiply_rocblas.hip` |
| PyTorch training | `mnist_cuda.py` | `mnist_rocm.py` |
| Automated profiling | `profile_all.sh` | `profile_all.sh` |

## Tool Equivalents

| Function | NVIDIA | AMD |
|----------|--------|-----|
| **Timeline Profiling** | Nsight Systems | rocprof + rocprofiler-systems |
| **Kernel Analysis** | Nsight Compute | rocprofiler-compute (Omniperf) |
| **Code Annotations** | NVTX | roctx |
| **Basic Stats** | `nsys stats` | `rocprof --stats` |
| **Visualization** | Nsight Systems GUI | Perfetto / Chrome Tracing |

## Documentation

Each platform has comprehensive documentation:

### NVIDIA Documentation
- `nvidia/README.md` - Complete guide (15 KB)
- `nvidia/QUICKSTART.md` - Beginner guide (6 KB)
- `nvidia/INDEX.md` - File index (11 KB)

### AMD Documentation
- `amd/README.md` - Complete guide (10 KB)
- `amd/QUICKSTART.md` - Beginner guide (7 KB)
- `amd/INDEX.md` - File index (7 KB)
- `amd/NVIDIA_AMD_COMPARISON.md` - Cross-platform (11 KB)

### Cross-Platform Documentation
- `EXAMPLE_PARITY.md` - Feature comparison (11 KB)

## Training Paths

### Beginner Path
1. Choose platform (NVIDIA or AMD)
2. Read platform QUICKSTART.md
3. Build and run first example
4. Profile with automated script
5. View results in GUI/browser

### Intermediate Path
1. Complete beginner path
2. Read platform README.md
3. Compare naive vs optimized implementations
4. Use profiler to understand differences
5. Try PyTorch examples

### Advanced Path
1. Complete intermediate path
2. Learn both platforms
3. Compare architectures and tools
4. Write custom profiling workflows
5. Optimize real applications

## Getting Help

- **NVIDIA issues**: See `nvidia/README.md` troubleshooting section
- **AMD issues**: See `amd/README.md` troubleshooting section
- **Build issues**: Check main project `README.md`
- **Cross-platform questions**: See `amd/NVIDIA_AMD_COMPARISON.md`

## Contributing Examples

To add new examples:
1. Follow existing code structure
2. Add to appropriate platform directory
3. Update platform CMakeLists.txt
4. Document in platform README.md
5. Update INDEX.md
6. Test with automated profiling script

## Resources

### NVIDIA Resources
- [Nsight Systems Documentation](https://docs.nvidia.com/nsight-systems/)
- [Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)

### AMD Resources
- [ROCm Documentation](https://rocm.docs.amd.com/)
- [rocprofiler-systems](https://github.com/ROCm/rocprofiler-systems)
- [rocprofiler-compute](https://github.com/ROCm/rocm-systems)
- [HIP Programming Guide](https://rocm.docs.amd.com/projects/HIP/en/latest/)

---

**Status**:  Complete - Both platforms fully documented with example parity  
**Last Updated**: 2026-11-10  
**Maintained by**: Profiler training team
