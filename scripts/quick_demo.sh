#!/bin/bash

# GPU Profiling Quick Demo
# Shows the "aha moment" - visual difference between naive and optimized code
# Run time: ~5 minutes

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_header() {
    echo -e "\n${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}\n"
}

print_success() {
    echo -e "${GREEN}✓${NC} $1"
}

print_info() {
    echo -e "${YELLOW}ℹ${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

# Detect platform
if command -v nvidia-smi &> /dev/null; then
    PLATFORM="nvidia"
    BUILD_DIR="build"
elif command -v rocm-smi &> /dev/null; then
    PLATFORM="amd"
    BUILD_DIR="build_amd"
else
    print_error "No NVIDIA or AMD GPU detected"
    exit 1
fi

print_header "GPU Profiling Quick Demo - ${PLATFORM^^}"

# Check if examples are built
if [ "$PLATFORM" = "nvidia" ]; then
    if [ ! -f "$BUILD_DIR/matmul_cuda" ]; then
        print_error "Examples not built. Run: cmake -S . -B $BUILD_DIR -DUSE_CUDA=ON && cmake --build $BUILD_DIR -j"
        exit 1
    fi
else
    if [ ! -f "$BUILD_DIR/matmul_hip" ]; then
        print_error "Examples not built. Run: cmake -S . -B $BUILD_DIR -DUSE_AMD=ON && cmake --build $BUILD_DIR -j"
        exit 1
    fi
fi

# Create results directory
RESULTS_DIR="demo_results_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RESULTS_DIR"
cd "$RESULTS_DIR"

print_header "Step 1: Run WITHOUT Profiling (baseline)"

if [ "$PLATFORM" = "nvidia" ]; then
    print_info "Running naive matrix multiply..."
    ../$BUILD_DIR/matmul_cuda

    print_info "Running optimized (shared memory) version..."
    ../$BUILD_DIR/matmul_cuda_shared

    if [ -f "../$BUILD_DIR/matmul_cuda_cublas" ]; then
        print_info "Running cuBLAS version..."
        ../$BUILD_DIR/matmul_cuda_cublas
    fi
else
    print_info "Running HIP matrix multiply..."
    ../$BUILD_DIR/matmul_hip

    if [ -f "../$BUILD_DIR/matmul_rocblas" ]; then
        print_info "Running rocBLAS version..."
        ../$BUILD_DIR/matmul_rocblas
    fi
fi

print_success "Baseline runs complete"

print_header "Step 2: Profile with Timeline (find hot spots)"

if [ "$PLATFORM" = "nvidia" ]; then
    print_info "Profiling naive version..."
    nsys profile -o naive_timeline ../$BUILD_DIR/matmul_cuda 2>&1 | tail -5

    print_info "Profiling optimized version..."
    nsys profile -o optimized_timeline ../$BUILD_DIR/matmul_cuda_shared 2>&1 | tail -5

    print_success "Timeline profiles complete"

    print_header "Step 3: Extract Statistics"

    echo -e "\n${YELLOW}=== NAIVE VERSION ===${NC}"
    nsys stats naive_timeline.nsys-rep --report cuda_gpu_kern_sum | head -20

    echo -e "\n${YELLOW}=== OPTIMIZED VERSION ===${NC}"
    nsys stats optimized_timeline.nsys-rep --report cuda_gpu_kern_sum | head -20

    print_header "Step 4: Detailed Kernel Analysis (this takes longer)"

    print_info "Analyzing naive kernel..."
    ncu --set full -o naive_detail ../$BUILD_DIR/matmul_cuda 2>&1 | grep -E "(Kernel|Duration|INST|MEM)" || true

    print_info "Analyzing optimized kernel..."
    ncu --set full -o optimized_detail ../$BUILD_DIR/matmul_cuda_shared 2>&1 | grep -E "(Kernel|Duration|INST|MEM)" || true

    print_success "Detailed analysis complete"

else
    # AMD
    print_info "Profiling HIP version..."
    rocprofv3 --stats ../$BUILD_DIR/matmul_hip
    mv results.csv naive_results.csv

    if [ -f "../$BUILD_DIR/matmul_rocblas" ]; then
        print_info "Profiling rocBLAS version..."
        rocprofv3 --stats ../$BUILD_DIR/matmul_rocblas
        mv results.csv rocblas_results.csv
    fi

    print_success "Profiling complete"

    print_header "Step 3: View Statistics"

    echo -e "\n${YELLOW}=== HIP VERSION ===${NC}"
    cat naive_results.csv

    if [ -f "rocblas_results.csv" ]; then
        echo -e "\n${YELLOW}=== rocBLAS VERSION ===${NC}"
        cat rocblas_results.csv
    fi
fi

print_header "Demo Complete! 🎉"

echo -e "Results saved in: ${GREEN}$RESULTS_DIR${NC}\n"

if [ "$PLATFORM" = "nvidia" ]; then
    echo "Next steps:"
    echo "  1. View timeline in GUI: ${BLUE}nsys-ui $RESULTS_DIR/naive_timeline.nsys-rep${NC}"
    echo "  2. View kernel details:  ${BLUE}ncu-ui $RESULTS_DIR/naive_detail.ncu-rep${NC}"
    echo "  3. Compare side-by-side in the GUI"
    echo ""
    echo "Key observations to look for:"
    echo "  • How much faster is the optimized version?"
    echo "  • What % of time is spent in kernels vs memory copies?"
    echo "  • In ncu: Is SM or Memory throughput the bottleneck?"
else
    echo "Next steps:"
    echo "  1. Compare kernel times in the CSV files"
    echo "  2. Look at TotalDuration column"
    echo "  3. Calculate speedup: naive / optimized"
    echo ""
    echo "Key observations to look for:"
    echo "  • How much faster is rocBLAS?"
    echo "  • What is the kernel execution time?"
fi

echo ""
echo "For detailed interpretation, see:"
echo "  • ${BLUE}TRAINING_SESSION.md${NC} - Full training guide"
echo "  • ${BLUE}METRICS_GUIDE.md${NC} - Understanding metrics"
echo "  • ${BLUE}examples/$PLATFORM/README.md${NC} - Platform-specific guide"
echo ""

print_success "Demo finished successfully"
