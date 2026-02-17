import subprocess
import sys
import shutil
from pathlib import Path
from typing import List

def get_kaggle_command() -> List[str]:
    """
    Get the appropriate command to run Kaggle CLI.
    """
    try:
        import kaggle
        return [sys.executable, "-m", "kaggle.cli"]
    except ImportError:
        pass

    if shutil.which("poetry"):
        # Check if we are in a poetry project
        p = Path.cwd()
        while p != p.parent:
            if (p / "pyproject.toml").exists():
                return ["poetry", "run", "python", "-m", "kaggle.cli"]
            p = p.parent

    # Try standard 'kaggle' command
    if shutil.which("kaggle"):
        return ["kaggle"]

    return [sys.executable, "-m", "kaggle.cli"]

def run_kaggle_cli(args: List[str], timeout: int = 30) -> subprocess.CompletedProcess:
    """
    Run a Kaggle CLI command.
    """
    cmd = get_kaggle_command() + args
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding='utf-8',
        timeout=timeout
    )
