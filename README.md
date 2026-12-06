# Kaggle GPU Connector

A standalone, generic Python tool for managing GPU jobs on Kaggle. It handles deployment, resource monitoring, selective downloading, and dataset management.

## Installation

```bash
cd kaggle_gpu_connector
pip install .
```

## Features

- **Generic Job Deployment**: Deploy any Python script or Jupyter Notebook.
- **Resource Management**: Automatically wait if the maximum number of concurrent GPU jobs (2) is reached.
- **Selective Downloading**: Download only essential results (images) and exit when the output is stable.
- **Generic Dataset Sync**: Create and update Kaggle datasets with multiple local files.
- **Polling & Monitoring**: Built-in CLI for real-time tracking of job status.
- **High-Level Python Jobs**: `JobManager.run_python` handles kernel selection, queue retries, cancellation, logs, and output download.

## High-Level Python Job

```python
from kaggle_connector import JobManager

result = JobManager().run_python(
    "from pathlib import Path\n"
    "Path('result.txt').write_text('done', encoding='utf-8')",
    output_file="result.txt",
)
print(result.decode("utf-8"))
```

Pass a `Path` instead of source text to run a Python file. Use `kernel_ids=[...]` to reuse
available kernels; if all are busy, a new kernel is created automatically.

## Generic batch execution

`JobManager.run_batch(worker, items, **job_options)` submits one remote job with one worker initialization and ordered per-item results. The trusted worker source (string or Path) defines `initialize()` and `process_item(state, item) -> bytes`. Items are JSON data, not Python code.

```python
worker = """
def initialize():
    return {"factor": 2}

def process_item(state, item):
    return str(state["factor"] * item).encode("utf-8")
"""
results, manifest = JobManager().run_batch(worker, [3, 5], max_attempts=1)
assert results == [b"6", b"10"]
```

The manifest includes initialization time, per-item inference time, result index, size and SHA-256. Results are integrity-checked and returned in input order; an incomplete or corrupt batch raises an error rather than returning partial results. The current transport accepts 1–128 JSON inputs, caps generated source at 900 KB and caps result data at 512 MiB. Large files should be staged separately. Model loading, item processing, inference settings and result semantics remain the caller's responsibility. The API reuses the existing job lifecycle and queue retry policy; it does not add item-level retries or an independent running-job deadline.

## CLI Usage

Run the tool using `python -m kaggle_connector.cli_main <command> [options]`.

### 1. Check Job Status
```bash
python -m kaggle_connector.cli_main status --kernel_id <user/slug>
```

### 2. Download Results
```bash
python -m kaggle_connector.cli_main download --kernel_id <user/slug> --dest ./outputs --timeout 300
```

### 3. Deploy a Job (Python Script)
Automatically converts `.py` to `.ipynb` and pushes to Kaggle.
```bash
python -m kaggle_connector.cli_main deploy \
    --kernel_id <user/slug> \
    --code_file script.py \
    --wait --poll
```

### 4. Deploy a Job (Notebook)
```bash
python -m kaggle_connector.cli_main deploy \
    --kernel_id <user/slug> \
    --code_file notebook.ipynb \
    --wait --poll
```

### 5. Synchronize Dataset
```bash
python -m kaggle_connector.cli_main dataset \
    --dataset_id <user/dataset-slug> \
    --files local_file1.txt local_file2.json \
    --notes "Update project parameters"
```

## Environment Variables
- `KAGGLE_USERNAME`: Your Kaggle username.
- `KAGGLE_KEY`: Your Kaggle API key (read from `~/.kaggle/kaggle.json` by default).
- `HF_TOKEN`: (Optional) If you use synchronization for HF authentication.
