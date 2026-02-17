from typing import Any, Dict
from pathlib import Path
import yaml

DEFAULT_CONFIG = {
    "gpu_limit": 2,
    "deployment_timeout_minutes": 30,
    "polling_interval_seconds": 60,
    "retry_interval_seconds": 60
}

def load_config(config_path: Path = None) -> Dict[str, Any]:
    """
    Load connector configuration.
    """
    if config_path and config_path.exists():
        with open(config_path, "r") as f:
            user_config = yaml.safe_load(f)
            config = DEFAULT_CONFIG.copy()
            config.update(user_config)
            return config
    
    return DEFAULT_CONFIG.copy()
