import subprocess
import sys
import importlib

DEFAULT_SIZE = 8000

def install_and_import(package):
    try:
        importlib.import_module(package)
    except ImportError:
        print(f"{package} not found. Installing...")
        # Use sys.executable to target the current python environment
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    finally:
        globals()[package] = importlib.import_module(package)

install_and_import('torch')

import argparse
import torch
import time

def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark matrix multiplication across devices.")
    parser.add_argument(
        "size",
        nargs="?",
        type=int,
        default=DEFAULT_SIZE,
        help=f"Matrix dimension to benchmark. Defaults to {DEFAULT_SIZE}.",
    )
    return parser.parse_args()


def benchmark(device_name, size):
    device = torch.device(device_name)
    
    # Initialize large matrices directly on the target device
    A = torch.randn(size, size, device=device)
    B = torch.randn(size, size, device=device)
    
    # WARMUP: The first GPU call is always slow due to initialization
    _ = torch.matmul(A, B)
    if device_name == "cuda":
        torch.cuda.synchronize() # Wait for GPU to finish
    elif device_name == "mps":
        torch.mps.synchronize() # Wait for MPS to finish
        
    # START BENCHMARK
    start = time.time()
    for _ in range(10):
        _ = torch.matmul(A, B)
    
    if device_name == "cuda":
        torch.cuda.synchronize() # Wait for final GPU results
    elif device_name == "mps":
        torch.mps.synchronize() # Wait for final MPS results

    duration = time.time() - start
    return duration

def main():
    args = parse_args()
    size = args.size

    print(f"Benchmark matrix size: {size} x {size}")

    # Run CPU test
    print("Running CPU benchmark...")
    cpu_time = benchmark("cpu", size)
    print(f"CPU Time: {cpu_time:.4f} seconds")

    # Run CUDA GPU test
    if torch.cuda.is_available():
        print("\nRunning CUDA benchmark...")
        cuda_time = benchmark("cuda", size)
        if (cuda_time == 0):
            print("CUDA benchmark completed too quickly to measure accurately.")
        else:
            print(f"CUDA Time: {cuda_time:.4f} seconds")
            print(f"\n🚀 Speedup: {cpu_time / cuda_time:.2f}x faster on GPU")

    # Run MPS GPU test (Apple Silicon)
    if torch.mps.is_available():
        print("\nRunning MPS benchmark...")
        mps_time = benchmark("mps", size)
        if (mps_time == 0):
            print("MPS benchmark completed too quickly to measure accurately.")
        else:
            print(f"MPS Time: {mps_time:.4f} seconds")
            print(f"\n🚀 Speedup: {cpu_time / mps_time:.2f}x faster on GPU")

    if not torch.cuda.is_available() and not torch.mps.is_available():
        print("\nCUDA and MPS are not available on this machine.")


if __name__ == "__main__":
    main()
