#!/usr/bin/env python3
"""
Advanced PyTorch Profiling with ROCm and ROCTX Annotations

This example demonstrates:
1. ROCTX annotations for custom profiling ranges
2. Context managers for timing regions
3. PyTorch profiler integration
4. Memory profiling
5. Integration with rocprofiler-systems

Profile with:
  rocprof --hip-trace python pytorch_advanced_profiling.py
  rocprof-sys-python -- pytorch_advanced_profiling.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import time
import sys
from contextlib import contextmanager

# Check if ROCm is available
if not torch.cuda.is_available():
    print("Error: ROCm/HIP not available in this PyTorch build")
    sys.exit(1)

device = torch.device("cuda")

# Try to import roctx for annotations
try:
    import roctx
    ROCTX_AVAILABLE = True
    print("ROCTX available for profiling annotations")
except ImportError:
    ROCTX_AVAILABLE = False
    print("Warning: ROCTX not available. Install python3-roctx for annotations.")
    # Define dummy roctx functions
    class roctx:
        @staticmethod
        def range_push(name):
            pass
        @staticmethod
        def range_pop():
            pass
        @staticmethod
        def mark(name):
            pass

# ============================================================================
# Profiling Context Managers
# ============================================================================

@contextmanager
def profiling_range(name):
    """Context manager for ROCTX profiling ranges"""
    roctx.range_push(name)
    try:
        yield
    finally:
        roctx.range_pop()

@contextmanager
def timed_range(name, verbose=True):
    """Context manager that times a range and optionally prints duration"""
    roctx.range_push(name)
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        if verbose:
            print(f"  {name}: {elapsed*1000:.2f} ms")
        roctx.range_pop()

# ============================================================================
# Neural Network Model
# ============================================================================

class SimpleNN(nn.Module):
    """Simple neural network for demonstration"""
    def __init__(self, input_size=784, hidden_sizes=[512, 256, 128], num_classes=10):
        super(SimpleNN, self).__init__()

        layers = []
        prev_size = input_size

        # Hidden layers with ReLU and dropout
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_size = hidden_size

        # Output layer
        layers.append(nn.Linear(prev_size, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        with profiling_range("Forward Pass"):
            return self.network(x)

# ============================================================================
# Training Functions
# ============================================================================

def train_epoch(model, dataloader, criterion, optimizer, epoch):
    """Train for one epoch with profiling annotations"""
    model.train()

    with profiling_range(f"Epoch {epoch}"):
        total_loss = 0.0
        num_batches = 0

        for batch_idx, (data, target) in enumerate(dataloader):
            with profiling_range(f"Batch {batch_idx}"):
                # Data transfer
                with timed_range("Data Transfer H2D", verbose=False):
                    data = data.to(device)
                    target = target.to(device)

                # Zero gradients
                with timed_range("Zero Grad", verbose=False):
                    optimizer.zero_grad()

                # Forward pass
                with timed_range("Forward", verbose=False):
                    output = model(data)

                # Compute loss
                with timed_range("Loss Computation", verbose=False):
                    loss = criterion(output, target)

                # Backward pass
                with timed_range("Backward", verbose=False):
                    loss.backward()

                # Optimizer step
                with timed_range("Optimizer Step", verbose=False):
                    optimizer.step()

                total_loss += loss.item()
                num_batches += 1

                # Mark progress
                if batch_idx % 10 == 0:
                    roctx.mark(f"Epoch {epoch}, Batch {batch_idx}")

        avg_loss = total_loss / num_batches
        return avg_loss

def validate(model, dataloader, criterion):
    """Validate model with profiling"""
    model.eval()

    with profiling_range("Validation"):
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in dataloader:
                with profiling_range("Validation Batch"):
                    # Transfer data
                    with timed_range("Val Data Transfer", verbose=False):
                        data = data.to(device)
                        target = target.to(device)

                    # Forward pass
                    with timed_range("Val Forward", verbose=False):
                        output = model(data)
                        loss = criterion(output, target)

                    total_loss += loss.item()

                    # Calculate accuracy
                    _, predicted = torch.max(output.data, 1)
                    total += target.size(0)
                    correct += (predicted == target).sum().item()

        avg_loss = total_loss / len(dataloader)
        accuracy = 100.0 * correct / total

        return avg_loss, accuracy

# ============================================================================
# Memory Profiling
# ============================================================================

def print_memory_stats(phase=""):
    """Print GPU memory statistics"""
    if phase:
        print(f"\n[Memory Stats - {phase}]")

    allocated = torch.cuda.memory_allocated() / 1024**2
    reserved = torch.cuda.memory_reserved() / 1024**2
    max_allocated = torch.cuda.max_memory_allocated() / 1024**2

    print(f"  Allocated: {allocated:.2f} MB")
    print(f"  Reserved:  {reserved:.2f} MB")
    print(f"  Peak:      {max_allocated:.2f} MB")

# ============================================================================
# Main Training Loop
# ============================================================================

def main():
    print("=" * 60)
    print("Advanced PyTorch Profiling with ROCm")
    print("=" * 60)
    print()

    # Print device info
    with profiling_range("Device Query"):
        print(f"Device: {torch.cuda.get_device_name(0)}")
        print(f"ROCm Version: {torch.version.hip}")
        print(f"PyTorch Version: {torch.__version__}")
        print()

    # Hyperparameters
    input_size = 784
    hidden_sizes = [512, 256, 128]
    num_classes = 10
    batch_size = 128
    num_samples = 10000
    num_epochs = 5
    learning_rate = 0.001

    print("Configuration:")
    print(f"  Input size: {input_size}")
    print(f"  Hidden layers: {hidden_sizes}")
    print(f"  Output classes: {num_classes}")
    print(f"  Batch size: {batch_size}")
    print(f"  Training samples: {num_samples}")
    print(f"  Epochs: {num_epochs}")
    print()

    # Create synthetic dataset
    with profiling_range("Dataset Creation"):
        print("Creating synthetic dataset...")
        X_train = torch.randn(num_samples, input_size)
        y_train = torch.randint(0, num_classes, (num_samples,))

        X_val = torch.randn(num_samples // 5, input_size)
        y_val = torch.randint(0, num_classes, (num_samples // 5,))

        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)

        train_loader = DataLoader(train_dataset, batch_size=batch_size,
                                 shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size,
                               shuffle=False, num_workers=0, pin_memory=True)

    # Create model
    with profiling_range("Model Creation"):
        print("Creating model...")
        model = SimpleNN(input_size, hidden_sizes, num_classes).to(device)

        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        print(f"  Total parameters: {num_params:,}")
        print()

    print_memory_stats("After Model Creation")

    # Loss and optimizer
    with profiling_range("Setup Training"):
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60)
    print()

    for epoch in range(num_epochs):
        with timed_range(f"Full Epoch {epoch+1}"):
            print(f"Epoch {epoch+1}/{num_epochs}")

            # Train
            train_loss = train_epoch(model, train_loader, criterion, optimizer, epoch+1)

            # Validate
            val_loss, val_acc = validate(model, val_loader, criterion)

            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_loss:.4f}")
            print(f"  Val Acc:    {val_acc:.2f}%")
            print()

            # Memory stats every epoch
            if epoch % 2 == 0:
                print_memory_stats(f"After Epoch {epoch+1}")

    # Final memory stats
    print("\n" + "=" * 60)
    print("Training Complete")
    print("=" * 60)
    print_memory_stats("Final")

    # Inference benchmark
    print("\n" + "=" * 60)
    print("Inference Benchmark")
    print("=" * 60)

    model.eval()
    dummy_input = torch.randn(batch_size, input_size).to(device)

    # Warmup
    with profiling_range("Inference Warmup"):
        for _ in range(10):
            _ = model(dummy_input)
        torch.cuda.synchronize()

    # Timed inference
    num_iterations = 100
    with profiling_range("Inference Benchmark"):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        for _ in range(num_iterations):
            _ = model(dummy_input)
        end_event.record()

        torch.cuda.synchronize()
        elapsed_ms = start_event.elapsed_time(end_event)

    avg_time = elapsed_ms / num_iterations
    throughput = batch_size / (avg_time / 1000.0)

    print(f"  Average inference time: {avg_time:.3f} ms")
    print(f"  Throughput: {throughput:.0f} samples/sec")
    print()

    # Profiling instructions
    print("=" * 60)
    print("Profiling Instructions")
    print("=" * 60)
    print()
    print("This script includes ROCTX annotations for profiling.")
    print()
    print("To profile with rocprof:")
    print("  rocprof --hip-trace --roctx-trace python pytorch_advanced_profiling.py")
    print()
    print("To profile with rocprofiler-systems:")
    print("  rocprof-sys-python -- pytorch_advanced_profiling.py")
    print()
    print("View results:")
    print("  - rocprof: Load results.json in chrome://tracing")
    print("  - rocprofiler-systems: Upload .proto file to https://ui.perfetto.dev")
    print()
    print("What to look for in timeline:")
    print("  - Data transfer overhead (H2D/D2H)")
    print("  - GPU idle time between kernels")
    print("  - Kernel execution time distribution")
    print("  - Memory allocation patterns")
    print("  - Forward vs backward pass time")
    print()
    print("Optimization opportunities:")
    print("  - Overlap data transfer with computation")
    print("  - Increase batch size if memory permits")
    print("  - Use mixed precision (torch.cuda.amp)")
    print("  - Enable gradient accumulation for larger effective batch size")
    print()

if __name__ == "__main__":
    main()
