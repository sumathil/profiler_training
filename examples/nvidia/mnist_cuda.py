import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.cuda.profiler as profiler
import torch.cuda.nvtx as nvtx
import time
import sys

# Check if CUDA is available
if not torch.cuda.is_available():
    print("Error: CUDA not available. Please check your PyTorch installation.")
    print("For CUDA: pip install torch torchvision")
    sys.exit(1)

# Print device information
device = torch.device('cuda')
print(f"Using device: {device}")
print(f"Device name: {torch.cuda.get_device_name(0)}")
print(f"CUDA capability: {torch.cuda.get_device_capability(0)}")
print(f"Device properties: {torch.cuda.get_device_properties(0)}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA version: {torch.version.cuda}")

# Simple neural network for MNIST
class MNISTNet(nn.Module):
    def __init__(self):
        super(MNISTNet, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 512)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(512, 256)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.2)
        self.fc3 = nn.Linear(256, 128)
        self.relu3 = nn.ReLU()
        self.fc4 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        x = self.fc3(x)
        x = self.relu3(x)
        x = self.fc4(x)
        return x


def load_data(batch_size=64):
    """Load MNIST dataset"""
    nvtx.range_push("load_data")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = torchvision.datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = torchvision.datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    nvtx.range_pop()
    return train_loader, test_loader


def train_epoch(model, device, train_loader, criterion, optimizer, epoch):
    """Train for one epoch"""
    nvtx.range_push(f"train_epoch_{epoch}")

    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        nvtx.range_push(f"batch_{batch_idx}")

        # Data transfer
        nvtx.range_push("data_to_device")
        data, target = data.to(device), target.to(device)
        nvtx.range_pop()

        # Forward pass
        nvtx.range_push("forward")
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        nvtx.range_pop()

        # Backward pass
        nvtx.range_push("backward")
        loss.backward()
        nvtx.range_pop()

        # Optimizer step
        nvtx.range_push("optimizer_step")
        optimizer.step()
        nvtx.range_pop()

        # Statistics
        total_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

        if batch_idx % 100 == 0:
            print(f'Epoch: {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} '
                  f'({100. * batch_idx / len(train_loader):.0f}%)]\t'
                  f'Loss: {loss.item():.6f}\t'
                  f'Acc: {100. * correct / total:.2f}%')

        nvtx.range_pop()  # batch

    avg_loss = total_loss / len(train_loader)
    accuracy = 100. * correct / total

    nvtx.range_pop()  # train_epoch
    return avg_loss, accuracy


def test(model, device, test_loader, criterion):
    """Evaluate on test set"""
    nvtx.range_push("test")

    model.eval()
    test_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(test_loader):
            nvtx.range_push(f"test_batch_{batch_idx}")

            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            nvtx.range_pop()

    test_loss /= len(test_loader)
    accuracy = 100. * correct / total

    print(f'\nTest set: Average loss: {test_loss:.4f}, '
          f'Accuracy: {correct}/{total} ({accuracy:.2f}%)\n')

    nvtx.range_pop()  # test
    return test_loss, accuracy


def profile_model(model, device, sample_input, num_iterations=100):
    """Profile model inference"""
    nvtx.range_push("profile_model")

    model.eval()
    sample_input = sample_input.to(device)

    # Warmup
    nvtx.range_push("warmup")
    with torch.no_grad():
        for _ in range(10):
            _ = model(sample_input)
    torch.cuda.synchronize()
    nvtx.range_pop()

    # Measure time
    nvtx.range_push("inference_timing")
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_iterations)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_iterations)]

    with torch.no_grad():
        for i in range(num_iterations):
            start_events[i].record()
            _ = model(sample_input)
            end_events[i].record()

    torch.cuda.synchronize()

    times = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    avg_time = sum(times) / len(times)

    print(f"\nInference profiling ({num_iterations} iterations):")
    print(f"  Average time: {avg_time:.3f} ms")
    print(f"  Throughput: {1000.0 / avg_time:.1f} samples/sec (batch_size=1)")

    nvtx.range_pop()  # inference_timing
    nvtx.range_pop()  # profile_model


def main():
    # Hyperparameters
    batch_size = 64
    learning_rate = 0.001
    epochs = 5

    print("\n=== MNIST Training on NVIDIA CUDA ===\n")

    # Load data
    print("Loading MNIST dataset...")
    train_loader, test_loader = load_data(batch_size)

    # Create model
    nvtx.range_push("model_creation")
    model = MNISTNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    nvtx.range_pop()

    print(f"\nModel architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")

    # Enable profiling
    print("\n=== Starting Profiling ===")
    print("Note: NVTX ranges are enabled for timeline visualization")

    # Start CUDA profiler (used with cudaProfilerApi capture range)
    profiler.start()

    # Training loop
    print("\n=== Starting Training ===\n")
    nvtx.range_push("training_loop")

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        train_loss, train_acc = train_epoch(model, device, train_loader,
                                           criterion, optimizer, epoch)
        test_loss, test_acc = test(model, device, test_loader, criterion)
        epoch_time = time.time() - epoch_start

        print(f"Epoch {epoch} completed in {epoch_time:.2f}s")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")
        print("-" * 60)

    nvtx.range_pop()  # training_loop

    # Profile inference
    print("\n=== Profiling Inference ===")
    sample_input = torch.randn(1, 1, 28, 28)
    profile_model(model, device, sample_input)

    # Stop profiler
    profiler.stop()

    # Save model
    nvtx.range_push("save_model")
    model_path = 'mnist_cuda_model.pth'
    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved to {model_path}")
    nvtx.range_pop()

    print("\n=== Training Complete ===")
    print("\nTo profile this script with Nsight Systems:")
    print("  nsys profile -t cuda,nvtx,cudnn --capture-range=cudaProfilerApi \\")
    print("    -o mnist_profile python mnist_cuda.py")
    print("\nTo view the profile:")
    print("  nsys-ui mnist_profile.nsys-rep")
    print("\nTo profile with Nsight Compute (kernel-level):")
    print("  ncu --set full -o mnist_kernel python mnist_cuda.py")


if __name__ == '__main__':
    main()
