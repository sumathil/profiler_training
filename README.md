# GPU Profiler Training Materials

**Learn to find and fix GPU performance bottlenecks through hands-on examples.**

---

## Quick Start

### For NVIDIA GPU Users
```bash
# 1. Read the training guide
cat examples/nvidia/TRAINING_GUIDE.md

# 2. Build examples
cmake -S . -B build -DUSE_CUDA=ON -DENABLE_LINEINFO=ON
cmake --build build -j

# 3. Run demo
./scripts/quick_demo.sh

# 4. Profile your first example
nsys profile -o test ./build/matmul_cuda
nsys stats test.nsys-rep
```

### For AMD GPU Users
```bash
# 1. Read the training guide
cat examples/amd/TRAINING_GUIDE.md

# 2. Build examples
cmake -S . -B build_amd -DUSE_AMD=ON -DENABLE_LINEINFO=ON
cmake --build build_amd -j

# 3. Run demo
./scripts/quick_demo.sh

# 4. Profile your first example
rocprofv3 --stats ./build_amd/matmul_hip
cat results.csv
```

---

## Repository Structure

```
profiler_training/
├── README.md                           # This file
│
├── examples/                           # Training examples
│   ├── nvidia/
│   │   ├── TRAINING_GUIDE.md          # Complete NVIDIA guide 
│   │   ├── matrix_multiply*.cu        # Matrix mult examples
│   │   ├── tensor_core_wmma.cu        # Tensor Core example
│   │   ├── stencil_*.cu               # Stencil operations
│   │   └── ...
│   │
│   └── amd/
│       ├── TRAINING_GUIDE.md          # Complete AMD guide 
│       ├── matrix_multiply*.hip       # Matrix mult examples
│       ├── stencil_*.hip              # Stencil operations
│       └── ...
│
├── scripts/                            # Automation scripts
│   ├── README.md                      # Scripts documentation 
│   ├── quick_demo.sh                  # 5-minute demo
│   ├── build_*.sh                     # Build scripts
│   └── profile_*.sh                   # Profiling scripts
│
└── CMakeLists.txt                     # Build configuration
```

---

## Training Guides

### Complete Training Documentation

**Everything you need is in these 3 guides:**

1. **[examples/nvidia/TRAINING_GUIDE.md](examples/nvidia/TRAINING_GUIDE.md)** - NVIDIA GPU Profiling
   - 15-minute quick start
   - 1-hour workshop
   - Tool reference (nsys, ncu, NVTX)
   - All NVIDIA examples explained
   - Common workflows and troubleshooting

2. **[examples/amd/TRAINING_GUIDE.md](examples/amd/TRAINING_GUIDE.md)** - AMD GPU Profiling
   - 15-minute quick start
   - 1-hour workshop
   - Tool reference (rocprofv3)
   - All AMD examples explained
   - Common workflows and troubleshooting

3. **[scripts/README.md](scripts/README.md)** - Scripts Reference
   - Build scripts
   - Profiling scripts
   - Training scripts
   - Usage examples

---

## What You'll Learn

After working through these materials:

- **Understand why** GPUs run slow (memory vs compute vs occupancy)
- **Profile your code** using industry-standard tools
- **Identify bottlenecks** with the "3 numbers that matter"
- **Apply optimizations** based on profiling data
- **Measure improvement** with concrete metrics

**Time commitment**: 1-2 hours for basics

---

## Learning Paths

### Path 1: Complete Beginner (1-2 hours)

1. Run the demo: `./scripts/quick_demo.sh`
2. Read your platform's training guide (15-min quick start section)
3. Build and profile one example
4. Read the "3 numbers that matter" section

**Success**: You can explain SM%, Memory%, and Occupancy%

### Path 2: Optimization Engineer (3-5 hours)

1. Complete Beginner path
2. Work through the 1-hour workshop in training guide
3. Compare naive vs optimized implementations
4. Profile with detailed metrics
5. Apply one optimization to your code

**Success**: You improved one of your kernels with profiler guidance

### Path 3: Advanced User (5-10 hours)

1. Complete Optimization Engineer path
2. Study all examples in your platform directory
3. Advanced topics:
   - NVIDIA: Tensor Cores, Kokkos profiling
   - AMD: Roofline analysis, LDS optimization
4. Create custom profiling workflows

**Success**: You can profile and optimize any GPU application

---

## Build Examples

### NVIDIA
```bash
# Basic build (V100/sm_70)
cmake -S . -B build -DUSE_CUDA=ON -DENABLE_LINEINFO=ON
cmake --build build -j

# For specific architecture
cmake -S . -B build -DUSE_CUDA=ON -DCUDA_ARCH_SM80=ON -DENABLE_LINEINFO=ON  # A100
cmake -S . -B build -DUSE_CUDA=ON -DCUDA_ARCH_SM90=ON -DENABLE_LINEINFO=ON  # H100
```

### AMD
```bash
# Basic build (MI210/MI250 - gfx90a)
cmake -S . -B build_amd -DUSE_AMD=ON -DENABLE_LINEINFO=ON
cmake --build build_amd -j

# Or use convenience script
./scripts/build_amd.sh

# For specific architecture
cmake -S . -B build_amd -DUSE_AMD=ON -DAMD_ARCH_GFX908=ON -DENABLE_LINEINFO=ON  # MI100
cmake -S . -B build_amd -DUSE_AMD=ON -DAMD_ARCH_GFX942=ON -DENABLE_LINEINFO=ON  # MI300
```

---

## Quick Profiling

### NVIDIA
```bash
# Timeline profiling
nsys profile -o timeline ./build/matmul_cuda
nsys stats timeline.nsys-rep

# Kernel analysis
ncu --set full -o analysis ./build/matmul_cuda
ncu --import analysis.ncu-rep --page SpeedOfLight
```

### AMD
```bash
# Basic profiling
rocprofv3 --stats ./build_amd/matmul_hip
cat results.csv

# Timeline trace
rocprofv3 --sys-trace --hip-trace ./build_amd/matmul_hip
# View results.json in chrome://tracing
```

---

## Available Examples

### Matrix Multiplication
- Naive implementation (baseline)
- Shared memory/LDS optimized (6-8x speedup)
- Library comparison - cuBLAS/rocBLAS (50-100x speedup)
- Tensor Cores (NVIDIA only) - 10-15x speedup

### Stencil Operations
- Basic 2D stencil (memory-bound)
- Tiled with shared memory/LDS (2-3x speedup)

### Advanced
- Tensor Core WMMA (NVIDIA)
- Kokkos integration (NVIDIA)
- Roofline analysis (AMD)
- Custom profiling annotations

---

## FAQ

**Q: Which profiling tool should I use?**  
A: 
- NVIDIA: nsys for timeline, ncu for kernel details
- AMD: rocprofv3 for both timeline and kernel stats

**Q: What's a "good" occupancy/bandwidth?**  
A: See training guides - generally >60% is good, <40% needs attention

**Q: My kernel looks fine but is still slow?**  
A: Compare to library baseline (cuBLAS/rocBLAS). If 10x+ slower, check algorithm.

**Q: I don't have GUI access, can I still profile?**  
A: Yes! All tools have command-line output. See training guides for CLI workflows.

**Q: Can I profile Python/PyTorch code?**  
A: Yes! Both platforms support it. See examples in respective directories.

---

## External Resources

### NVIDIA
- [Nsight Systems](https://docs.nvidia.com/nsight-systems/)
- [Nsight Compute](https://docs.nvidia.com/nsight-compute/)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)

### AMD
- [rocprofv3 Documentation](https://rocm.docs.amd.com/projects/rocprofiler/)
- [ROCm Documentation](https://rocm.docs.amd.com/)
- [HIP Programming Guide](https://rocm.docs.amd.com/projects/HIP/)

---

## Contributing

Found improvements? Contributions welcome!
- Test on actual hardware
- Update relevant training guide
- Follow existing code style

---

## Requirements

### NVIDIA
- NVIDIA GPU (Volta, Ampere, Hopper)
- CUDA Toolkit 12.0+
- Nsight Systems and Nsight Compute
- CMake 3.18+

### AMD
- AMD GPU (MI100, MI210, MI250, MI300)
- ROCm 6.0+
- rocprofv3 (included with ROCm)
- CMake 3.18+

---

**Last Updated**: 2026-12-14  
**Repository**: profiler_training  
**Maintainer**: Sumathi Lakshmiranganatha

**Start here**: Read your platform's training guide in `examples/nvidia/` or `examples/amd/`
