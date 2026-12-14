# Scripts Directory

**7 essential scripts for building, profiling, and training.**

---

## Quick Reference

```bash
# Build
./scripts/build_reg.sh                      # NVIDIA
./scripts/build_amd.sh                      # AMD

# Profile
./scripts/profile_nsys.sh ./build/app       # NVIDIA timeline
./scripts/profile_ncu.sh ./build/app        # NVIDIA kernel
./scripts/profile_amd.sh ./build_amd/app    # AMD

# Training
./scripts/quick_demo.sh                     # Demo
./scripts/test_quick_win.sh                 # Validate
```

---

## Build Scripts

### build_reg.sh - Build NVIDIA Examples

```bash
./scripts/build_reg.sh
```

**What it does**: Builds all NVIDIA CUDA examples with profiling support

**Output**: `build/` directory with executables

**Manual equivalent**:
```bash
cmake -S . -B build -DUSE_CUDA=ON -DENABLE_LINEINFO=ON
cmake --build build -j
```

### build_amd.sh - Build AMD Examples

```bash
./scripts/build_amd.sh
```

**What it does**: Builds all AMD ROCm/HIP examples with profiling support

**Output**: `build_amd/` directory with executables

**Manual equivalent**:
```bash
cmake -S . -B build_amd -DUSE_AMD=ON -DENABLE_LINEINFO=ON
cmake --build build_amd -j
```

---

## Profiling Scripts

### profile_nsys.sh - NVIDIA Timeline Profiling

```bash
./scripts/profile_nsys.sh [nsys-options] <executable> [app-args]
```

**What it does**: Profiles with Nsight Systems for timeline analysis

**Examples**:
```bash
# Basic profiling
./scripts/profile_nsys.sh ./build/matmul_cuda

# Custom output name
./scripts/profile_nsys.sh -o matmul_profile ./build/matmul_cuda

# With duration limit
./scripts/profile_nsys.sh --duration=30 ./build/app

# Profile app with arguments
./scripts/profile_nsys.sh ./build/app --size 2048 --iterations 100
```

**Output**: `.nsys-rep` file

**View results**:
```bash
nsys-ui output.nsys-rep                 # GUI
nsys stats output.nsys-rep              # Terminal stats
```

### profile_ncu.sh - NVIDIA Kernel Analysis

```bash
./scripts/profile_ncu.sh [ncu-options] <executable> [app-args]
```

**What it does**: Profiles with Nsight Compute for detailed kernel metrics

**Examples**:
```bash
# Full metrics
./scripts/profile_ncu.sh ./build/matmul_cuda

# Specific kernel only
./scripts/profile_ncu.sh --kernel-name "mykernel" ./build/app

# Custom output
./scripts/profile_ncu.sh -o analysis ./build/app

# Specific metrics
./scripts/profile_ncu.sh --section SpeedOfLight ./build/app
```

**Output**: `.ncu-rep` file

**View results**:
```bash
ncu-ui output.ncu-rep                   # GUI
ncu --import output.ncu-rep --page SpeedOfLight  # Terminal
```

### profile_amd.sh - AMD Profiling

```bash
./scripts/profile_amd.sh [rocprofv3-options] <executable> [app-args]
```

**What it does**: Profiles with rocprofv3 for AMD GPUs

**Examples**:
```bash
# Basic stats
./scripts/profile_amd.sh ./build_amd/matmul_hip

# Timeline trace
./scripts/profile_amd.sh --sys-trace ./build_amd/app

# With timestamps
./scripts/profile_amd.sh --timestamp ./build_amd/app

# Profile app with arguments
./scripts/profile_amd.sh ./build_amd/app --size 2048
```

**Output**: 
- `results.csv` - Kernel statistics
- `results.json` - Timeline trace (if `--sys-trace`)

**View results**:
```bash
cat results.csv                         # Terminal
# Upload results.json to chrome://tracing
```

---

## Training Scripts

### quick_demo.sh - Automated Demo

```bash
./scripts/quick_demo.sh
```

**What it does**:
- Detects GPU platform (NVIDIA or AMD)
- Builds examples if needed
- Runs naive vs optimized comparison
- Profiles both versions
- Shows performance comparison

**Time**: ~5 minutes

**Output**: `demo_results_<timestamp>/` with profiles

**Use for**: First-time introduction to profiling

### test_quick_win.sh - Validate Workflow

```bash
./scripts/test_quick_win.sh
```

**What it does**:
- Checks prerequisites (GPU, compilers, profilers)
- Builds examples
- Runs basic profiling
- Times each step
- Validates <15 minute completion

**Time**: ~5-15 minutes

**Output**: Terminal report with timing

**Use for**: Pre-training environment validation

---

## Complete Workflows

### NVIDIA Workflow
```bash
# 1. Build examples
./scripts/build_reg.sh

# 2. Run demo
./scripts/quick_demo.sh

# 3. Profile specific app
./scripts/profile_nsys.sh -o timeline ./build/matmul_cuda
./scripts/profile_ncu.sh -o kernel_detail ./build/matmul_cuda

# 4. View results
nsys-ui timeline.nsys-rep
ncu-ui kernel_detail.ncu-rep
```

### AMD Workflow
```bash
# 1. Build examples
./scripts/build_amd.sh

# 2. Run demo
./scripts/quick_demo.sh

# 3. Profile specific app
./scripts/profile_amd.sh ./build_amd/matmul_hip
cat results.csv

# 4. Timeline trace
./scripts/profile_amd.sh --sys-trace ./build_amd/matmul_hip
# Upload results.json to chrome://tracing
```

### Training Setup
```bash
# Validate environment before training
./scripts/test_quick_win.sh

# Run demo during training
./scripts/quick_demo.sh
```

---

## Script Summary

| Script | Purpose | Time | Output |
|--------|---------|------|--------|
| build_reg.sh | Build NVIDIA | ~1 min | build/ |
| build_amd.sh | Build AMD | ~1 min | build_amd/ |
| profile_nsys.sh | NVIDIA timeline | ~30 sec | .nsys-rep |
| profile_ncu.sh | NVIDIA kernel | ~1 min | .ncu-rep |
| profile_amd.sh | AMD profiling | ~30 sec | results.csv/.json |
| quick_demo.sh | Automated demo | ~5 min | demo_results_*/ |
| test_quick_win.sh | Validation | ~5-15 min | Terminal |

---

## Tips

**All profiling scripts are generic** - they work with ANY executable:
```bash
./scripts/profile_nsys.sh ./build/my_custom_app --my-args
./scripts/profile_ncu.sh ./build/another_app
./scripts/profile_amd.sh ./build_amd/my_hip_app
```

**Pass through options**:
```bash
# nsys options go first, then executable
./scripts/profile_nsys.sh --duration=10 -o myprofile ./build/app

# Same for ncu
./scripts/profile_ncu.sh --kernel-name "mykernel" ./build/app

# Same for rocprofv3
./scripts/profile_amd.sh --sys-trace ./build_amd/app
```

**Common issues**:

"Script not found":
```bash
cd /path/to/profiler_training    # Must be in repo root
./scripts/quick_demo.sh
```

"Permission denied":
```bash
chmod +x scripts/*.sh
```

"Command not found":
```bash
# NVIDIA
nvcc --version && nsys --version && ncu --version

# AMD
hipcc --version && rocprofv3 --version
```

---

## Installing Optional AMD Tools

Installation scripts removed (rarely used). Install manually if needed:

**rocprofiler-compute** (detailed metrics, formerly Omniperf):
```bash
# See AMD documentation
# https://rocm.docs.amd.com/projects/rocprofiler-compute/
```

**rocprofiler-systems** (system tracing, formerly Omnitrace):
```bash
# See AMD documentation  
# https://rocm.docs.amd.com/projects/rocprofiler-systems/
```

**Note**: Training uses rocprofv3 (always available). These tools are optional.

---

**Back to**: [Main README](../README.md) | [NVIDIA Examples](../examples/nvidia/) | [AMD Examples](../examples/amd/)
