#!/bin/bash
# Build script for AMD/ROCm platform

set -e

# Check if ROCm is available
if ! command -v hipcc &> /dev/null; then
    echo "Error: hipcc not found. Please ensure ROCm is installed and loaded."
    exit 1
fi

# Create build directory
BUILD_DIR="build_amd"
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Configure with CMake for AMD
cmake .. \
    -DUSE_AMD=ON \
    -DUSE_CUDA=OFF \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DAMD_ARCH_GFX90A=ON \
    -DENABLE_LINEINFO=ON

# Build
cmake --build . -j$(nproc)

echo ""
echo "Build complete! AMD executables:"
ls -lh matmul_hip matmul_rocblas 2>/dev/null || echo "Note: Check build output for any errors"
