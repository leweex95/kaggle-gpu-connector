import os
import tempfile
import logging
from pathlib import Path
from kaggle_connector import JobManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def run_custom_deploy(gpu_type="nvidia-t4-x2"):
    # Configuration
    kernel_id = f"leventecsibi/custom-py-test-{gpu_type.replace('-', '')}"
    py_file = "kaggle_gpu_connector/examples/custom_job.py"
    
    manager = JobManager(kernel_id)
    
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_dir_path = Path(tmp_dir)
        
        # 1. Create metadata and specify accelerator
        manager.create_metadata(
            dest_dir=str(tmp_dir_path),
            kernel_id=kernel_id,
            code_file="custom_job.ipynb",
            kernel_type="notebook",
            enable_gpu=True,
            accelerator=gpu_type
        )
        
        # Print the metadata to verify
        with open(tmp_dir_path / "kernel-metadata.json", "r") as f:
            import json
            logging.info(f"Metadata created: {json.load(f)}")
        
        # 2. Deploy
        logging.info(f"Deploying {py_file} to {kernel_id} with {gpu_type}...")
        manager.deploy(
            kernel_path=str(tmp_dir_path),
            python_file=py_file,
            wait=True
        )
        
        # 3. Poll for results
        status = manager.poll_until_complete()
        logging.info(f"Job finished with status: {status}")

if __name__ == "__main__":
    import sys
    g_type = sys.argv[1] if len(sys.argv) > 1 else "nvidia-t4-x2"
    run_custom_deploy(g_type)
