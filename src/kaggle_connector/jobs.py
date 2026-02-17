import re
import time
import logging
import shutil
import json
import os
from pathlib import Path
from typing import Optional, List, Dict, Any
from .utils.cli import run_kaggle_cli

logger = logging.getLogger(__name__)

class JobManager:
    """Manages Kaggle kernel jobs: deployment, status polling, and resource management."""
    
    def __init__(self, kernel_id: Optional[str] = None):
        self.kernel_id = kernel_id
        
    def get_status(self, kernel_id: Optional[str] = None) -> str:
        """Fetch current kernel status."""
        target_id = kernel_id or self.kernel_id
        if not target_id:
            raise ValueError("No kernel_id provided.")
            
        try:
            result = run_kaggle_cli(["kernels", "status", target_id])
            if result.returncode != 0:
                logger.warning(f"Error fetching status for {target_id}: {result.stderr.strip()}")
                return "unknown"
            
            match = re.search(r'has status "(.*)"', result.stdout)
            return match.group(1).lower() if match else "unknown"
        except Exception as e:
            logger.error(f"Failed to check status for {target_id}: {e}")
            return "unknown"
            
    def count_running_jobs(self, recent_only_hours: int = 12) -> int:
        """
        Count running jobs for the authenticated user.
        As Kaggle CLI list doesn't show status, we list recently run kernels.
        """
        try:
            # We list our own kernels.
            result = run_kaggle_cli(["kernels", "list", "--mine", "--csv"])
            if result.returncode != 0:
                logger.error(f"Failed to list kernels: {result.stderr}")
                return 0
            
            output = result.stdout.strip()
            lines = output.split("\n")
            
            # Skip non-csv lines like 'Warning: ...'
            start_index = 0
            for i, line in enumerate(lines):
                if line.startswith("ref,"):
                    start_index = i + 1
                    break
            
            from datetime import datetime, timedelta, timezone
            now = datetime.now(timezone.utc)
            threshold = now - timedelta(hours=recent_only_hours)

            running_count = 0
            # Header is ref,title,author,lastRunTime,totalVotes
            for line in lines[start_index:]:
                if not line.strip():
                    continue
                parts = line.split(",")
                if len(parts) < 4:
                    continue
                ref = parts[0]
                last_run_str = parts[3]
                
                try:
                    # Format: 2020-12-12 17:07:24.463000
                    # Python 3.11's fromisoformat might need a better format if it has Z or spaces
                    # Standard Kaggle date seems to be 'YYYY-MM-DD HH:MM:SS.mmmmmm'
                    if " " in last_run_str:
                         dt_part, time_part = last_run_str.split(" ")
                         last_run_time = datetime.fromisoformat(f"{dt_part}T{time_part}").replace(tzinfo=timezone.utc)
                    else:
                         last_run_time = datetime.fromisoformat(last_run_str).replace(tzinfo=timezone.utc)
                         
                    if last_run_time < threshold:
                        # Skip old kernels
                        continue
                except Exception as e:
                    # If date parsing fails, we check it anyway as fallback
                    logger.debug(f"Date parsing failed for {last_run_str}: {e}")
                    pass

                # Check status only for recent ones
                status = self.get_status(ref)
                if "running" in status.lower():
                    running_count += 1
            
            return running_count
        except Exception as e:
            logger.error(f"Error counting running jobs: {e}")
            return 0

    def wait_for_resource(self, max_concurrent: int = 2, timeout_min: int = 10, recent_only_hours: int = 12) -> bool:
        """
        Wait until there are fewer than max_concurrent jobs running.
        """
        start_time = time.time()
        timeout_sec = timeout_min * 60
        
        while time.time() - start_time < timeout_sec:
            running_count = self.count_running_jobs(recent_only_hours=recent_only_hours)
            if running_count < max_concurrent:
                logger.info(f"Resources available ({running_count}/{max_concurrent} jobs running).")
                return True
            
            logger.warning(f"Max concurrent jobs reached ({running_count}/{max_concurrent}). Retrying in 30s...")
            time.sleep(30)
            
        logger.error(f"Timed out after {timeout_min} minutes waiting for Kaggle resources.")
        return False

    def poll_until_complete(self, pool_interval: int = 60) -> str:
        """Poll until status is complete or error."""
        if not self.kernel_id:
            raise ValueError("No kernel_id set for polling.")
            
        while True:
            status = self.get_status()
            logger.info(f"Kernel {self.kernel_id} status: {status}")
            
            if "complete" in status or "error" in status:
                return status
                
            time.sleep(pool_interval)
            
    def python_to_notebook(self, py_path: str, nb_path: Optional[str] = None) -> str:
        """Convert a local Python script to a Jupyter Notebook format."""
        import json
        py_path = Path(py_path)
        nb_path = Path(nb_path or py_path.with_suffix(".ipynb"))
        
        with open(py_path, "r", encoding="utf-8") as f:
            code = f.read()
            
        nb = {
            "cells": [
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": code.splitlines(True)
                }
            ],
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3"
                },
                "language_info": {
                    "codemirror_mode": {
                        "name": "ipython",
                        "version": 3
                    },
                    "file_extension": ".py",
                    "mimetype": "text/x-python",
                    "name": "python",
                    "nbconvert_exporter": "python",
                    "pygments_lexer": "ipython3",
                    "version": "3.11.0"
                }
            },
            "nbformat": 4,
            "nbformat_minor": 5
        }
        
        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2)
            
        logger.info(f"Converted {py_path} to {nb_path}")
        return str(nb_path)

    def edit_notebook_params(self, nb_path: str, params: Dict[str, Any]):
        """Inject parameters into a Jupyter Notebook."""
        import json
        nb_path = Path(nb_path)
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)

        def _update_param(source_lines, param_name, value):
            is_list = isinstance(value, list)
            for i, line in enumerate(source_lines):
                if line.strip().startswith(f"{param_name} ="):
                    if is_list:
                        source_lines[i] = f"{param_name} = {json.dumps(value)}\n"
                    elif isinstance(value, str):
                        source_lines[i] = f"{param_name} = \"{value}\"\n"
                    elif isinstance(value, bool):
                        source_lines[i] = f"{param_name} = {str(value)}\n"
                    else:
                        source_lines[i] = f"{param_name} = {value}\n"
                    break
            return source_lines

        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                source = cell["source"] if isinstance(cell["source"], list) else [cell["source"]]
                for name, val in params.items():
                    source = _update_param(source, name, val)
                cell["source"] = source

        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2)
        logger.info(f"Updated parameters in {nb_path}")

    def deploy(self, kernel_path: str, wait: bool = True, max_concurrent: int = 2, 
               timeout_min: int = 10, recent_only_hours: int = 12, 
               python_file: Optional[str] = None, notebook_file: Optional[str] = None):
        """
        Deploy kernel based on a folder.
        
        Args:
            kernel_path: Path to folder containing kernel-metadata.json.
            wait: Whether to wait for a free GPU slot.
            python_file: If provided, converts this .py to .ipynb first.
            notebook_file: If provided, copies this .ipynb to the deployment folder.
        """
        dest_path = Path(kernel_path)
        
        # Auto-handle script conversion if requested
        if python_file:
            nb_filename = Path(python_file).with_suffix(".ipynb").name
            dest_nb_path = dest_path / nb_filename
            self.python_to_notebook(python_file, str(dest_nb_path))
            self._update_metadata_code_file(kernel_path, nb_filename)
        elif notebook_file:
            nb_filename = Path(notebook_file).name
            shutil.copy2(notebook_file, dest_path / nb_filename)
            self._update_metadata_code_file(kernel_path, nb_filename)
        
        # Check metadata existence
        meta_path = dest_path / "kernel-metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"kernel-metadata.json not found in {kernel_path}. Call create_metadata first.")

        if wait:
            if not self.wait_for_resource(max_concurrent=max_concurrent, timeout_min=timeout_min, recent_only_hours=recent_only_hours):
                raise RuntimeError("Kaggle resources not available.")
                
        result = run_kaggle_cli(["kernels", "push", "-p", kernel_path])
        if result.returncode != 0:
            raise RuntimeError(f"Failed to deploy kernel: {result.stderr}")
        
        # Extract kernel ID from metadata for status tracking if not set
        if not self.kernel_id:
            with open(meta_path, "r") as f:
                meta = json.load(f)
                self.kernel_id = meta.get("id")
        
        logger.info(f"Successfully pushed kernel {self.kernel_id} from {kernel_path}")
        return True

    def _update_metadata_code_file(self, kernel_path: str, code_file: str):
        """Update code_file attribute in kernel-metadata.json."""
        import json
        meta_path = Path(kernel_path) / "kernel-metadata.json"
        if meta_path.exists():
            with open(meta_path, "r") as f:
                meta = json.load(f)
            meta["code_file"] = code_file
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=4)

    def create_metadata(self, dest_dir: str, kernel_id: str, code_file: str, 
                        language: str = "python", kernel_type: str = "script",
                        is_private: bool = True, enable_gpu: bool = True,
                        enable_internet: bool = True, dataset_sources: List[str] = None,
                        accelerator: Optional[str] = None):
        """Helper to create kernel-metadata.json for generic jobs.
        
        Args:
            accelerator: Specific GPU type ('nvidia-t4-x2', 'nvidia-p100', or None).
        """
        import json
        metadata = {
            "id": kernel_id,
            "title": kernel_id.split("/")[-1],
            "code_file": code_file,
            "language": language,
            "kernel_type": kernel_type,
            "is_private": is_private,
            "enable_gpu": enable_gpu,
            "enable_tpu": False,
            "enable_internet": enable_internet,
            "dataset_sources": dataset_sources or [],
            "competition_sources": [],
            "kernel_sources": []
        }
        
        if accelerator:
            metadata["accelerator"] = accelerator
            # If accelerator is set, enable_gpu should usually be True
            metadata["enable_gpu"] = (accelerator != "none")
        
        dest_path = Path(dest_dir)
        dest_path.mkdir(parents=True, exist_ok=True)
        with open(dest_path / "kernel-metadata.json", "w") as f:
            json.dump(metadata, f, indent=4)
        
        logger.info(f"Created metadata in {dest_dir}")
        return metadata
