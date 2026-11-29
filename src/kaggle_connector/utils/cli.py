import os
import subprocess
import sys
import shutil
from pathlib import Path
from typing import Dict, List, Mapping, Optional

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

def kaggle_cli_env() -> Dict[str, str]:
    """Return the CLI environment with UTF-8 enabled for child processes."""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_kaggle_cli(args: List[str], timeout: int = 30, input_text: Optional[str] = None,
                   env: Optional[Mapping[str, str]] = None) -> subprocess.CompletedProcess:
    """Run a Kaggle CLI command with UTF-8 input and output."""
    cmd = get_kaggle_command() + args
    cli_env = kaggle_cli_env()
    if env is not None:
        cli_env.update(env)

    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding='utf-8',
        timeout=timeout,
        input=input_text,
        env=cli_env
    )
