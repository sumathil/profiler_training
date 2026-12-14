#!/bin/bash
# ROCm Profiling Examples Script
# Demonstrates common rocprof commands for AMD GPU profiling

set -e

# Check if rocprof is available
if ! command -v rocprof &> /dev/null; then
    echo "Error: rocprof not found. Please ensure ROCm is installed and loaded."
    exit 1
fi

# Check if executables exist
if [ ! -f "./build_amd/matmul_hip" ]; then
    echo "Error: AMD executables not found. Please run ./build_amd.sh first."
    exit 1
fi

APP="${1:-./build_amd/matmul_hip}"
OUTPUT_DIR="profile_results_amd"

echo "======================================"
echo "ROCm Profiling Examples"
echo "======================================"
echo "Application: $APP"
echo "Output directory: $OUTPUT_DIR"
echo ""

mkdir -p "$OUTPUT_DIR"

# 1. Basic Stats
echo "1. Collecting basic kernel statistics..."
rocprof --stats "$APP" > "$OUTPUT_DIR/stats.txt" 2>&1
echo "   Output: $OUTPUT_DIR/stats.txt"
echo ""

# 2. Timeline Trace
echo "2. Generating timeline trace..."
rocprof --sys-trace --hip-trace -d "$OUTPUT_DIR/timeline" -o timeline "$APP" > /dev/null 2>&1
echo "   Output: $OUTPUT_DIR/timeline/timeline_results.json"
echo "   View in: chrome://tracing or https://ui.perfetto.dev"
echo ""

# 3. Detailed Metrics
echo "3. Collecting detailed hardware metrics..."
cat > "$OUTPUT_DIR/metrics.txt" << 'EOF'
# Compute metrics
pmc: SQ_WAVES
pmc: SQ_INSTS_VALU
pmc: SQ_INSTS_SALU

# Memory metrics
pmc: TCC_HIT
pmc: TCC_MISS
pmc: FETCH_SIZE
pmc: WRITE_SIZE
EOF

rocprof -i "$OUTPUT_DIR/metrics.txt" -d "$OUTPUT_DIR/metrics" -o detailed "$APP" > /dev/null 2>&1
echo "   Output: $OUTPUT_DIR/metrics/detailed_results.csv"
echo "   Metrics: $OUTPUT_DIR/metrics.txt"
echo ""

# 4. HIP Trace Only (faster)
echo "4. Generating HIP API trace (no system trace)..."
rocprof --hip-trace -d "$OUTPUT_DIR/hip_trace" -o hip_only "$APP" > /dev/null 2>&1
echo "   Output: $OUTPUT_DIR/hip_trace/hip_only_results.json"
echo ""

echo "======================================"
echo "Profiling Complete!"
echo "======================================"
echo ""
echo "Results summary:"
echo "  Basic stats:     $OUTPUT_DIR/stats.txt"
echo "  Timeline:        $OUTPUT_DIR/timeline/timeline_results.json"
echo "  Metrics:         $OUTPUT_DIR/metrics/detailed_results.csv"
echo "  HIP trace:       $OUTPUT_DIR/hip_trace/hip_only_results.json"
echo ""
echo "To view timeline traces:"
echo "  1. Chrome: Navigate to chrome://tracing and load the .json file"
echo "  2. Perfetto: Go to https://ui.perfetto.dev and upload the .json file"
echo ""
echo "To analyze metrics:"
echo "  cat $OUTPUT_DIR/metrics/detailed_results.csv"
echo ""

# Optional: If omniperf is available
if command -v omniperf &> /dev/null; then
    echo "Omniperf is available. To run detailed analysis:"
    echo "  omniperf profile -n matmul_analysis -- $APP"
    echo "  omniperf analyze -p workloads/matmul_analysis --gui"
fi
