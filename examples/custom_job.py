import torch
import os
import sys

def main():
    print("=== Custom Kaggle Job Execution ===")
    print(f"Python Version: {sys.version}")
    
    # Check for GPU
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    
    if cuda_available:
        print(f"GPU Count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
    else:
        print("Running on CPU only.")

    print("\nEnvironment Variables (subset):")
    for key in ['KAGGLE_KERNEL_RUN_TYPE', 'KAGGLE_CONTAINER_NAME']:
        print(f"{key}: {os.environ.get(key, 'N/A')}")
    
    print("\nListing current directory:")
    print(os.listdir("."))

if __name__ == "__main__":
    main()
