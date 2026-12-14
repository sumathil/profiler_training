#!/bin/bash

# Test the "15-minute quick win" workflow for trainees
# This validates that a beginner can build, run, and profile in 15 minutes

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Color output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}=====================================${NC}"
echo -e "${BLUE}Testing 15-Minute Quick Win Workflow${NC}"
echo -e "${BLUE}=====================================${NC}\n"

START_TIME=$(date +%s)

# Detect platform
if command -v nvidia-smi &> /dev/null; then
    PLATFORM="nvidia"
    BUILD_DIR="build"
    echo -e "${GREEN}✓${NC} Platform: NVIDIA detected"
elif command -v rocm-smi &> /dev/null; then
    PLATFORM="amd"
    BUILD_DIR="build_amd"
    echo -e "${GREEN}✓${NC} Platform: AMD detected"
else
    echo -e "${RED}✗${NC} No GPU detected"
    exit 1
fi

# Step 1: Check prerequisites (should be instant)
echo -e "\n${YELLOW}Step 1/5: Prerequisites Check${NC}"

if [ "$PLATFORM" = "nvidia" ]; then
    if ! command -v nvcc &> /dev/null; then
        echo -e "${RED}✗${NC} nvcc not found"
        exit 1
    fi
    if ! command -v nsys &> /dev/null; then
        echo -e "${RED}✗${NC} nsys not found"
        exit 1
    fi
    if ! command -v ncu &> /dev/null; then
        echo -e "${RED}✗${NC} ncu not found (warning: needed for detailed analysis)"
    fi
    echo -e "${GREEN}✓${NC} CUDA toolkit found"
    echo -e "${GREEN}✓${NC} Nsight Systems found"
else
    if ! command -v hipcc &> /dev/null; then
        echo -e "${RED}✗${NC} hipcc not found"
        exit 1
    fi
    if ! command -v rocprofv3 &> /dev/null; then
        echo -e "${RED}✗${NC} rocprofv3 not found"
        exit 1
    fi
    echo -e "${GREEN}✓${NC} ROCm toolkit found"
    echo -e "${GREEN}✓${NC} rocprofv3 found"
fi

STEP1_TIME=$(date +%s)
echo "Time: $((STEP1_TIME - START_TIME))s"

# Step 2: Build examples (should be <2 min if already built)
echo -e "\n${YELLOW}Step 2/5: Build Examples${NC}"

if [ ! -d "$BUILD_DIR" ]; then
    echo "Building for first time..."
    if [ "$PLATFORM" = "nvidia" ]; then
        cmake -S . -B $BUILD_DIR -DUSE_CUDA=ON -DENABLE_LINEINFO=ON
        cmake --build $BUILD_DIR -j
    else
        cmake -S . -B $BUILD_DIR -DUSE_AMD=ON -DENABLE_LINEINFO=ON
        cmake --build $BUILD_DIR -j
    fi
else
    echo "Build directory exists, using existing build"
fi

if [ "$PLATFORM" = "nvidia" ]; then
    if [ ! -f "$BUILD_DIR/matmul_cuda" ]; then
        echo -e "${RED}✗${NC} matmul_cuda not built"
        exit 1
    fi
    echo -e "${GREEN}✓${NC} Examples built: matmul_cuda"
else
    if [ ! -f "$BUILD_DIR/matmul_hip" ]; then
        echo -e "${RED}✗${NC} matmul_hip not built"
        exit 1
    fi
    echo -e "${GREEN}✓${NC} Examples built: matmul_hip"
fi

STEP2_TIME=$(date +%s)
echo "Time: $((STEP2_TIME - STEP1_TIME))s (cumulative: $((STEP2_TIME - START_TIME))s)"

# Step 3: Run without profiling (should be <30s)
echo -e "\n${YELLOW}Step 3/5: Run Without Profiling${NC}"

if [ "$PLATFORM" = "nvidia" ]; then
    timeout 30s ./$BUILD_DIR/matmul_cuda > /dev/null 2>&1
    echo -e "${GREEN}✓${NC} matmul_cuda runs successfully"
else
    timeout 30s ./$BUILD_DIR/matmul_hip > /dev/null 2>&1
    echo -e "${GREEN}✓${NC} matmul_hip runs successfully"
fi

STEP3_TIME=$(date +%s)
echo "Time: $((STEP3_TIME - STEP2_TIME))s (cumulative: $((STEP3_TIME - START_TIME))s)"

# Step 4: Profile with basic tool (should be <1 min)
echo -e "\n${YELLOW}Step 4/5: Profile With Timeline Tool${NC}"

TEST_DIR="/tmp/quickwin_test_$$"
mkdir -p "$TEST_DIR"
cd "$TEST_DIR"

if [ "$PLATFORM" = "nvidia" ]; then
    timeout 60s nsys profile -o test_profile "$SCRIPT_DIR/$BUILD_DIR/matmul_cuda" > /dev/null 2>&1
    if [ ! -f "test_profile.nsys-rep" ]; then
        echo -e "${RED}✗${NC} Profiling failed - no output file"
        exit 1
    fi
    echo -e "${GREEN}✓${NC} Profiling successful: test_profile.nsys-rep created"

    # Can we extract stats?
    if nsys stats test_profile.nsys-rep > /dev/null 2>&1; then
        echo -e "${GREEN}✓${NC} Stats extraction works"
    else
        echo -e "${YELLOW}!${NC} Stats extraction failed (non-critical)"
    fi
else
    timeout 60s rocprofv3 --stats "$SCRIPT_DIR/$BUILD_DIR/matmul_hip" > /dev/null 2>&1
    if [ ! -f "results.csv" ]; then
        echo -e "${RED}✗${NC} Profiling failed - no results.csv"
        exit 1
    fi
    echo -e "${GREEN}✓${NC} Profiling successful: results.csv created"
fi

STEP4_TIME=$(date +%s)
echo "Time: $((STEP4_TIME - STEP3_TIME))s (cumulative: $((STEP4_TIME - START_TIME))s)"

# Step 5: View results (should be instant)
echo -e "\n${YELLOW}Step 5/5: View Results${NC}"

if [ "$PLATFORM" = "nvidia" ]; then
    # Check if we can get kernel stats
    KERN_STATS=$(nsys stats test_profile.nsys-rep --report cuda_gpu_kern_sum 2>/dev/null | grep -c "matmul" || echo "0")
    if [ "$KERN_STATS" -gt 0 ]; then
        echo -e "${GREEN}✓${NC} Kernel statistics extracted successfully"
    else
        echo -e "${YELLOW}!${NC} Could not find kernel in stats (may be normal for small examples)"
    fi
else
    # Check if CSV has content
    if grep -q "matmul" results.csv; then
        echo -e "${GREEN}✓${NC} Results contain kernel information"
    else
        echo -e "${YELLOW}!${NC} Results may not contain expected kernel info"
    fi
fi

STEP5_TIME=$(date +%s)
echo "Time: $((STEP5_TIME - STEP4_TIME))s (cumulative: $((STEP5_TIME - START_TIME))s)"

# Cleanup
cd "$SCRIPT_DIR"
rm -rf "$TEST_DIR"

# Final summary
TOTAL_TIME=$((STEP5_TIME - START_TIME))

echo -e "\n${BLUE}=====================================${NC}"
echo -e "${BLUE}Quick Win Test Results${NC}"
echo -e "${BLUE}=====================================${NC}"

echo -e "\n${GREEN}✓ All steps completed successfully!${NC}\n"

echo "Timing breakdown:"
echo "  Prerequisites:     $((STEP1_TIME - START_TIME))s"
echo "  Build:             $((STEP2_TIME - STEP1_TIME))s"
echo "  Run:               $((STEP3_TIME - STEP2_TIME))s"
echo "  Profile:           $((STEP4_TIME - STEP3_TIME))s"
echo "  View results:      $((STEP5_TIME - STEP4_TIME))s"
echo "  --------------------------------"
echo "  TOTAL:             ${TOTAL_TIME}s"

if [ $TOTAL_TIME -le 900 ]; then  # 15 minutes
    echo -e "\n${GREEN}✓ Under 15 minutes! Quick win achievable.${NC}"
elif [ $TOTAL_TIME -le 1200 ]; then  # 20 minutes
    echo -e "\n${YELLOW}! Slightly over 15 minutes (${TOTAL_TIME}s) but acceptable${NC}"
else
    echo -e "\n${RED}✗ Over 20 minutes - may be too slow for training${NC}"
fi

echo -e "\nWhat a trainee would have learned:"
echo "  1. How to run a GPU program"
echo "  2. How to profile it with one command"
echo "  3. Where to find the profiling output"
if [ "$PLATFORM" = "nvidia" ]; then
    echo "  4. How to view statistics (nsys stats)"
else
    echo "  4. How to view statistics (CSV file)"
fi

echo -e "\nNext steps for trainee:"
echo "  • Read TRAINING_SESSION.md for interpretation"
echo "  • Run ./quick_demo.sh for comparison examples"
echo "  • Read METRICS_GUIDE.md to understand the numbers"

echo -e "\n${GREEN}Quick win workflow validated!${NC}"
