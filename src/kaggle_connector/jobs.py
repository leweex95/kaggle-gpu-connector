import re
import time
import logging
import shutil
import json
import os
import asyncio
import ast
import tempfile
import uuid
from enum import Enum
from pathlib import Path
from typing import Optional, List, Dict, Any, Callable, Iterable, Union
from .utils.cli import run_kaggle_cli
from .downloader import SelectiveDownloader
from .auth import get_kaggle_username
from .errors import KaggleJobError, KernelBusyError, KernelQueuedTimeout

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES = {"complete", "error", "cancel_acknowledged", "cancelled"}
_SELECTABLE_STATUSES = _TERMINAL_STATUSES | {"unknown"}


def _status_name(status: str) -> str:
    """Normalize Kaggle's ``KernelWorkerStatus.X`` values to ``x``."""
    return (status or "unknown").lower().rsplit(".", 1)[-1]


class ParamTransformer(ast.NodeTransformer):
    """AST transformer to find and replace parameter assignments."""
    def __init__(self, params: Dict[str, Any]):
        self.params = params
        self.modified = False

    def visit_Assign(self, node):
        # We only care about simple assignments like 'var = value'
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            if target_name in self.params:
                new_value = self.params[target_name]
                node.value = ast.parse(repr(new_value)).body[0].value
                self.modified = True
        return node

class Accelerator(Enum):
    """Supported Kaggle accelerator types."""
    NONE = "none"
    NVIDIA_T4_X2 = "nvidia-t4-x2"
    NVIDIA_P100 = "nvidia-p100"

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

    def select_available_kernel(self, kernel_ids: Iterable[str]) -> str:
        """Select a terminal or unknown kernel that can be deployed again."""
        busy_statuses = {}
        for kernel_id in kernel_ids:
            status = _status_name(self.get_status(kernel_id))
            if status in _SELECTABLE_STATUSES:
                self.kernel_id = kernel_id
                return kernel_id
            busy_statuses[kernel_id] = status

        details = ", ".join(f"{kernel_id}: {status}" for kernel_id, status in busy_statuses.items())
        raise KernelBusyError(f"No available Kaggle kernel. Busy statuses: {details}")

    def wait_until_complete(self, poll_interval_seconds: float = 15,
                            queued_timeout_seconds: float = 300,
                            unknown_timeout_seconds: float = 60,
                            sleep: Callable[[float], None] = time.sleep,
                            clock: Callable[[], float] = time.monotonic) -> str:
        """Wait for a terminal status, with separate queue and unknown timeouts."""
        if not self.kernel_id:
            raise KaggleJobError("No kernel_id set for waiting.")

        queued_since = None
        unknown_since = None
        while True:
            status = _status_name(self.get_status())
            now = clock()
            logger.info(f"Kernel {self.kernel_id} status: {status}")

            if status in ("complete", "error"):
                return status
            if status in ("cancel_acknowledged", "cancelled"):
                raise KaggleJobError(f"Kernel {self.kernel_id} was cancelled (status: {status}).")

            if status == "queued":
                if queued_since is None:
                    queued_since = now
                elif now - queued_since >= queued_timeout_seconds:
                    raise KernelQueuedTimeout(
                        f"Kernel {self.kernel_id} remained queued for at least "
                        f"{queued_timeout_seconds} seconds."
                    )
            else:
                queued_since = None

            if status == "unknown":
                if unknown_since is None:
                    unknown_since = now
                elif now - unknown_since >= unknown_timeout_seconds:
                    raise KaggleJobError(
                        f"Kernel {self.kernel_id} remained unknown for at least "
                        f"{unknown_timeout_seconds} seconds."
                    )
            else:
                unknown_since = None

            sleep(poll_interval_seconds)

    def cancel(self) -> bool:
        """Delete the current kernel, confirming the CLI prompt."""
        if not self.kernel_id:
            raise KaggleJobError("No kernel_id set for cancellation.")

        try:
            result = run_kaggle_cli(
                ["kernels", "delete", self.kernel_id],
                input_text="yes\n",
                timeout=60,
            )
        except Exception as exc:
            raise KaggleJobError(f"Failed to cancel kernel {self.kernel_id}: {exc}") from exc

        if result.returncode != 0:
            details = (result.stderr or result.stdout or "").strip()
            raise KaggleJobError(
                f"Failed to cancel kernel {self.kernel_id}: {details or 'unknown CLI error'}"
            )
        return True

    def download_output(self, output_file: str, dest_dir: str) -> Path:
        """Download kernel outputs and return the requested file."""
        if not self.kernel_id:
            raise KaggleJobError("No kernel_id set for downloading output.")

        destination = Path(dest_dir)
        try:
            destination.mkdir(parents=True, exist_ok=True)
            result = run_kaggle_cli(
                ["kernels", "output", self.kernel_id, "-p", str(destination)],
                timeout=120,
            )
        except Exception as exc:
            raise KaggleJobError(
                f"Failed to download output for kernel {self.kernel_id}: {exc}"
            ) from exc

        if result.returncode != 0:
            details = (result.stderr or result.stdout or "").strip()
            raise KaggleJobError(
                f"Failed to download output for kernel {self.kernel_id}: "
                f"{details or 'unknown CLI error'}"
            )

        requested_file = Path(output_file)
        output_path = destination / requested_file
        if output_path.is_file():
            return output_path

        matches = sorted(path for path in destination.rglob(requested_file.name) if path.is_file())
        if len(matches) == 1:
            return matches[0]
        raise KaggleJobError(
            f"Kernel {self.kernel_id} output does not contain a unique {output_file!r} file."
        )

    def run_python(self, source: Union[str, Path], *, kernel_id: Optional[str] = None,
                   kernel_ids: Optional[Iterable[str]] = None, output_file: str,
                   accelerator: Accelerator = Accelerator.NVIDIA_T4_X2,
                   queued_timeout_seconds: float = 300, unknown_timeout_seconds: float = 60,
                   max_attempts: int = 3, poll_interval_seconds: float = 15,
                   enable_internet: bool = True) -> bytes:
        """Run Python source on Kaggle and return the requested output bytes."""
        if kernel_id is not None and kernel_ids is not None:
            raise ValueError("Provide either kernel_id or kernel_ids, not both.")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")

        if isinstance(source, Path):
            source_text = source.read_text(encoding="utf-8")
        elif isinstance(source, str):
            source_text = source
        else:
            raise TypeError("source must be Python source text or a Path.")

        with tempfile.TemporaryDirectory() as tmpdir:
            work_dir = Path(tmpdir)
            (work_dir / "runner.py").write_text(source_text, encoding="utf-8")

            fixed_kernel = False
            if kernel_id is not None:
                candidates = [kernel_id]
                fixed_kernel = True
            elif kernel_ids is not None:
                candidates = list(kernel_ids)
            elif self.kernel_id:
                candidates = [self.kernel_id]
                fixed_kernel = True
            else:
                candidates = []

            try:
                selected_kernel = self.select_available_kernel(candidates)
            except KernelBusyError:
                if fixed_kernel:
                    raise
                selected_kernel = f"{get_kaggle_username()}/job-{uuid.uuid4().hex}"

            self.kernel_id = selected_kernel
            accelerator_value = accelerator.value if isinstance(accelerator, Accelerator) else accelerator
            self.create_metadata(
                dest_dir=str(work_dir),
                kernel_id=self.kernel_id,
                code_file="runner.py",
                accelerator=accelerator_value,
                enable_gpu=accelerator_value not in (None, "none"),
                enable_internet=enable_internet
            )

            output_dir = work_dir / "output"
            for attempt in range(1, max_attempts + 1):
                try:
                    self.deploy(
                        str(work_dir),
                        wait=False,
                        kernel_id=self.kernel_id,
                        accelerator=accelerator,
                        enable_internet=enable_internet
                    )
                except KaggleJobError:
                    raise
                except Exception as exc:
                    raise KaggleJobError(
                        f"Failed to deploy kernel {self.kernel_id}: {exc}"
                    ) from exc

                try:
                    status = self.wait_until_complete(
                        poll_interval_seconds=poll_interval_seconds,
                        queued_timeout_seconds=queued_timeout_seconds,
                        unknown_timeout_seconds=unknown_timeout_seconds
                    )
                except KernelQueuedTimeout:
                    self.cancel()
                    if attempt == max_attempts:
                        raise
                    logger.warning(
                        f"Kernel {self.kernel_id} queue timed out; "
                        f"redeploying (attempt {attempt + 1}/{max_attempts})."
                    )
                    continue

                if status == "error":
                    try:
                        logs = self.get_logs()
                    except Exception as exc:
                        logger.warning(f"Failed to fetch logs for {self.kernel_id}: {exc}")
                        logs = ""
                    message = f"Kaggle kernel {self.kernel_id} failed."
                    if logs:
                        message += f"\n{logs}"
                    raise KaggleJobError(message)

                output_path = self.download_output(output_file, str(output_dir))
                try:
                    return output_path.read_bytes()
                except OSError as exc:
                    raise KaggleJobError(f"Failed to read kernel output {output_path}: {exc}") from exc

    def run_batch(self, worker, items, **job_options):
        """Run independent JSON inputs in one initialized worker and return bytes plus manifest."""
        from .batch import run_batch
        return run_batch(self, worker, items, **job_options)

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

    async def async_wait_for_resource(self, max_concurrent: int = 2, timeout_min: int = 10, recent_only_hours: int = 12) -> bool:
        """
        Async version of wait_for_resource.
        """
        start_time = time.time()
        timeout_sec = timeout_min * 60
        
        while time.time() - start_time < timeout_sec:
            # Note: count_running_jobs remains synchronous as it calls a blocking CLI.
            # Wrapping it in run_in_executor would be cleaner, but for now simple await is better than blocking.
            running_count = self.count_running_jobs(recent_only_hours=recent_only_hours)
            if running_count < max_concurrent:
                logger.info(f"Resources available ({running_count}/{max_concurrent} jobs running).")
                return True
            
            logger.warning(f"Max concurrent jobs reached ({running_count}/{max_concurrent}). Retrying in 30s...")
            await asyncio.sleep(30)
            
        logger.error(f"Timed out after {timeout_min} minutes waiting for Kaggle resources.")
        return False

    def poll_until_complete(self, poll_interval: int = 60, callback: Optional[Callable[[str, str], None]] = None) -> str:
        """
        Poll until status is complete or error.
        
        Args:
            poll_interval: Seconds between polls.
            callback: Optional function(kernel_id, status) to call on EVERY status change.
        """
        if not self.kernel_id:
            raise ValueError("No kernel_id set for polling.")
            
        last_status = None
        while True:
            status = self.get_status()
            logger.info(f"Kernel {self.kernel_id} status: {status}")
            
            if status != last_status and callback:
                callback(self.kernel_id, status)
                last_status = status
            
            if "complete" in status or "error" in status:
                if "error" in status:
                    logger.error(f"Kernel {self.kernel_id} failed. Fetching diagnostics...")
                    logs = self.get_logs()
                    if logs:
                        print("\n=== FAILURE DIAGNOSTICS ===")
                        print(logs)
                        print("===========================\n")
                    else:
                        logger.warning("No log files found for failure diagnostics.")
                return status
                
            time.sleep(poll_interval)

    async def async_poll_until_complete(self, poll_interval: int = 60, callback: Optional[Callable[[str, str], None]] = None) -> str:
        """Async version of poll_until_complete."""
        if not self.kernel_id:
            raise ValueError("No kernel_id set for polling.")
            
        last_status = None
        while True:
            status = self.get_status()
            logger.info(f"Kernel {self.kernel_id} status: {status}")
            
            if status != last_status and callback:
                callback(self.kernel_id, status)
                last_status = status
            
            if "complete" in status or "error" in status:
                if "error" in status:
                    # For async version, we'll use a thread for get_logs or just run it synchronously 
                    # since it's the end of the loop anyway.
                    logs = self.get_logs()
                    if logs:
                        print("\n=== FAILURE DIAGNOSTICS ===")
                        print(logs)
                        print("===========================\n")
                return status
                
            await asyncio.sleep(poll_interval)

    def get_logs(self, kernel_id: Optional[str] = None) -> str:
        """Fetch current execution logs from the Kaggle kernel."""
        import tempfile
        target_id = kernel_id or self.kernel_id
        if not target_id:
            raise ValueError("No kernel_id provided.")
            
        with tempfile.TemporaryDirectory() as tmpdir:
            # We use the standard timeout
            result = run_kaggle_cli(["kernels", "output", target_id, "-p", tmpdir])
            if result.returncode != 0:
                logger.error(f"Failed to fetch logs for {target_id}: {result.stderr}")
                return ""
            
            # Look for log files or text files
            log_files = list(Path(tmpdir).rglob("*.log"))
            if not log_files:
                log_files = list(Path(tmpdir).rglob("*.txt"))
            
            if not log_files:
                return ""
            
            # Sort to maintain order
            log_files.sort()
            
            logs = []
            for log_file in log_files:
                try:
                    content = log_file.read_text(encoding='utf-8', errors='replace')
                    if content.strip():
                        logs.append(f"--- {log_file.name} ---\n{content}")
                except Exception as e:
                    logger.debug(f"Could not read {log_file}: {e}")
            
            return "\n".join(logs)

    def stream_logs(self, polling_interval: int = 30, callback: Optional[Callable[[str], None]] = None):
        """Stream logs periodically while the kernel is running."""
        logger.info(f"Starting log stream for {self.kernel_id}...")
        last_logs = ""
        while True:
            status = self.get_status()
            current_logs = self.get_logs()
            
            if current_logs != last_logs:
                new_content = current_logs
                if last_logs and current_logs.startswith(last_logs):
                    new_content = current_logs[len(last_logs):]
                
                if new_content.strip():
                    if callback:
                        callback(new_content)
                    else:
                        print(new_content, end="", flush=True)
                    last_logs = current_logs
            
            if "complete" in status or "error" in status:
                logger.info(f"Streaming stopped (status: {status})")
                break
            
            time.sleep(polling_interval)
            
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
        """Inject parameters into a Jupyter Notebook using AST-based replacement."""
        import json
        import ast
        nb_path = Path(nb_path)
        with open(nb_path, "r", encoding="utf-8-sig") as f:
            nb = json.load(f)

        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                source_lines = cell["source"] if isinstance(cell["source"], list) else [cell["source"]]
                # Filter out magics and shell commands for parsing
                clean_lines = []
                for line in source_lines:
                    if line.strip().startswith(('!', '%')):
                        # Keep it as empty to preserve line numbers if possible, 
                        # but ast.parse doesn't need them if we replace the whole cell.
                        clean_lines.append("# " + line)
                    else:
                        clean_lines.append(line)
                
                source = "".join(clean_lines)
                if not source.strip():
                    continue
                    
                try:
                    tree = ast.parse(source)
                    transformer = ParamTransformer(params)
                    new_tree = transformer.visit(tree)
                    
                    if transformer.modified:
                        # For now, we replace the whole cell with unparsed code.
                        # This might lose comments if not careful, but ast.unparse 
                        # in 3.11+ is pretty good. Actually, ast.unparse in 3.9+ 
                        # DOES NOT preserve comments.
                        # Wait, the user asked for a "more robust" approach. 
                        # If we lose comments, it's not very robust.
                        
                        # Use AST to find locations and replace values in-place
                        for name, value in params.items():
                            for node in ast.walk(tree):
                                if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                                   and isinstance(node.targets[0], ast.Name) \
                                   and node.targets[0].id == name:
                                    
                                    line_idx = node.lineno - 1
                                    line = source_lines[line_idx]
                                    
                                    val_repr = repr(value)
                                    if isinstance(value, str):
                                        val_repr = f'"{value}"'
                                    elif isinstance(value, bool):
                                        val_repr = str(value)
                                    elif isinstance(value, (list, dict)):
                                        val_repr = json.dumps(value)
                                        
                                    # Identify the parts of the line: [indent][name] = [value] [comment]
                                    eq_idx = line.find("=")
                                    if eq_idx != -1:
                                        prefix = line[:eq_idx + 1]
                                        rest = line[eq_idx + 1:]
                                        
                                        # Find comment - be careful not to find # inside a string
                                        # For simplicity in this common case, we look for the last # 
                                        # or use a simple heuristic.
                                        comment_start = rest.find("#")
                                        # Verification: if # is inside the new val_repr, we have a problem
                                        # but here we are looking in the OLD rest of the line.
                                        
                                        suffix = "\n" if line.endswith("\n") else ""
                                        if comment_start != -1:
                                            suffix = " " + rest[comment_start:].strip() + ("\n" if line.endswith("\n") else "")
                                            
                                        source_lines[line_idx] = f"{prefix} {val_repr}{suffix}"
                        
                        cell["source"] = source_lines
                        
                except Exception as e:
                    logger.debug(f"AST parsing failed for cell, skipping: {e}")
                    continue

        with open(nb_path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2)
        logger.info(f"Updated parameters in {nb_path}")

    def deploy(self, kernel_path: str, wait: bool = True, max_concurrent: int = 2, 
               timeout_min: int = 10, recent_only_hours: int = 12, 
               python_file: Optional[str] = None, notebook_file: Optional[str] = None,
               kernel_id: Optional[str] = None, accelerator: Optional[Accelerator] = None,
               dataset_sources: Optional[List[str]] = None, enable_gpu: bool = True,
               enable_internet: bool = True):
        """
        Deploy kernel based on a folder.
        
        Args:
            kernel_path: Path to folder containing kernel-metadata.json.
            wait: Whether to wait for a free GPU slot.
            python_file: If provided, converts this .py to .ipynb first.
            notebook_file: If provided, copies this .ipynb to the deployment folder.
            kernel_id: Override or set kernel_id if metadata doesn't exist.
            accelerator: Accelerator enum or string to use.
            dataset_sources: List of dataset refs.
            enable_gpu: Force enable/disable GPU.
            enable_internet: Force enable/disable internet.
        """
        dest_path = Path(kernel_path)
        dest_path.mkdir(parents=True, exist_ok=True)
        
        meta_path = dest_path / "kernel-metadata.json"
        
        # Determine code file name
        code_file = None
        if python_file:
            code_file = Path(python_file).with_suffix(".ipynb").name
        elif notebook_file:
            code_file = Path(notebook_file).name
        elif meta_path.exists():
            with open(meta_path, "r") as f:
                code_file = json.load(f).get("code_file")

        # Create/Update metadata if parameters provided or doesn't exist
        should_create = not meta_path.exists() or kernel_id or accelerator or dataset_sources
        
        if should_create:
            if not kernel_id and not meta_path.exists():
                raise ValueError("kernel_id must be provided if kernel-metadata.json does not exist.")
            
            # Load existing if available to use as base
            existing_meta = {}
            if meta_path.exists():
                with open(meta_path, "r") as f:
                    existing_meta = json.load(f)

            final_id = kernel_id or existing_meta.get("id")
            final_code = code_file or existing_meta.get("code_file", "main.ipynb")
            final_accel = accelerator.value if isinstance(accelerator, Accelerator) else accelerator
            final_accel = final_accel or existing_meta.get("accelerator")
            final_datasets = dataset_sources if dataset_sources is not None else existing_meta.get("dataset_sources", [])
            
            self.create_metadata(
                dest_dir=kernel_path,
                kernel_id=final_id,
                code_file=final_code,
                accelerator=final_accel,
                dataset_sources=final_datasets,
                enable_gpu=enable_gpu,
                enable_internet=enable_internet
            )

        # Auto-handle script conversion if requested
        if python_file:
            dest_nb_path = dest_path / code_file
            self.python_to_notebook(python_file, str(dest_nb_path))
        elif notebook_file:
            shutil.copy2(notebook_file, dest_path / code_file)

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

    def download_results(self, dest: str = "outputs", **kwargs):
        """
        Download kernel results using SelectiveDownloader.
        
        Args:
            dest: Destination directory.
            **kwargs: Arguments passed to SelectiveDownloader.download_images.
        """
        if not self.kernel_id:
            raise ValueError("No kernel_id set for downloading results.")
        
        downloader = SelectiveDownloader(self.kernel_id, dest=dest)
        return downloader.download_images(**kwargs)
