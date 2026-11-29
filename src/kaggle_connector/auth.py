import os
import json
import logging
import tempfile
import shutil
from pathlib import Path
from typing import Optional, Dict, Any, List
from .config import load_config
from .errors import KaggleConfigurationError

logger = logging.getLogger(__name__)


def get_kaggle_username() -> str:
    """Return the configured Kaggle username."""
    from kaggle import api

    username = api.config_values.get("username")
    if not username:
        raise KaggleConfigurationError(
            "Kaggle username is missing. Configure KAGGLE_USERNAME or ~/.kaggle/kaggle.json."
        )
    return username


class DatasetManager:
    """Manages Kaggle datasets: synchronization, creation, and updating."""
    
    def __init__(self):
        from kaggle.api.kaggle_api_extended import KaggleApi

        self.api = KaggleApi()
        self.api.authenticate()

    def sync_dataset(self, dataset_id: str, files: List[Path], version_notes: str = "Automated update") -> bool:
        """
        Sync local files to a Kaggle dataset. Creates dataset if it doesn't exist.
        
        Args:
            dataset_id: Kaggle dataset identifier (username/slug)
            files: List of local file paths to include in the dataset
            version_notes: Note for the new version
            
        Returns:
            True if updated/created, False otherwise
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir_path = Path(tmp_dir)
            
            # Copy files to temporary directory
            for file_path in files:
                if not file_path.exists():
                    logger.warning(f"File {file_path} not found. Skipping.")
                    continue
                shutil.copy2(file_path, tmp_dir_path / file_path.name)
            
            # Create or ensure metadata exists
            meta = {
                "title": dataset_id.split("/")[-1],
                "id": dataset_id,
                "licenses": [{"name": "CC0-1.0"}]
            }
            with open(tmp_dir_path / "dataset-metadata.json", "w") as f:
                json.dump(meta, f, indent=4)

            # Check if dataset exists
            try:
                # We use a dummy metadata check to see if it exists
                self.api.dataset_status(dataset_id)
                
                # Dataset exists, create new version
                logger.info(f"Updating dataset {dataset_id}...")
                self.api.dataset_create_version(
                    folder=str(tmp_dir),
                    version_notes=version_notes,
                    quiet=True
                )
                return True
            except Exception as e:
                # Dataset might not exist (404) or other error
                if "404" in str(e) or "Not Found" in str(e):
                    logger.info(f"Dataset {dataset_id} not found. Creating new dataset...")
                    self.api.dataset_create_new(
                        folder=str(tmp_dir),
                        public=False,
                        quiet=True
                    )
                    return True
                else:
                    logger.error(f"Error syncing dataset {dataset_id}: {e}")
                    raise
