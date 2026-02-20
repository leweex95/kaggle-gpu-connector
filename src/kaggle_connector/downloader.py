import os
import time
import logging
import subprocess
from pathlib import Path
from typing import Set, List, Optional
from .utils.cli import get_kaggle_command

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac"}
DATA_EXTENSIONS = {".json", ".csv", ".parquet"}
DEFAULT_EXTENSIONS = IMAGE_EXTENSIONS

class SelectiveDownloader:
    """Smart downloader that selective fetches files and stops once stable."""
    
    def __init__(self, kernel_id: str, dest: str = "outputs", file_types: Optional[Set[str]] = None):
        self.kernel_id = kernel_id
        self.dest_path = Path(dest)
        self.file_types = file_types or DEFAULT_EXTENSIONS
        
    def _list_local_files(self) -> Set[str]:
        files = set()
        for file_path in self.dest_path.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.file_types:
                files.add(file_path.name)
        return files

    def download_images(
        self, 
        dest_path: Optional[str] = None, 
        expected_image_count: Optional[int] = None,
        stable_count_patience: int = 4,
        polling_interval: int = 10,
        timeout_seconds: int = 600
    ) -> bool:
        """Selective download files and stop when stable or expected count reached."""
        if dest_path:
            self.dest_path = Path(dest_path)
            
        self.dest_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Starting selective download from {self.kernel_id} to {self.dest_path}...")
        
        kaggle_cmd = get_kaggle_command()
        dest_str = str(self.dest_path).replace("\\", "/")
        
        start_time = time.time()
        last_file_count = 0
        stable_counter = 0
        
        while time.time() - start_time < timeout_seconds:
            # Re-run download command to fetch new files
            subprocess.run(
                [*kaggle_cmd, "kernels", "output", self.kernel_id, "-p", dest_str],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False
            )
            
            current_files = self._list_local_files()
            current_count = len(current_files)
            
            if current_count > 0:
                if current_count > last_file_count:
                    last_file_count = current_count
                    stable_counter = 0
                    logger.info(f"Downloaded {current_count} files so far...")
                else:
                    stable_counter += 1
                    logger.debug(f"File count stable... ({stable_counter}/{stable_count_patience})")
                
                # Check early exit conditions
                if expected_image_count is not None and current_count >= expected_image_count:
                    logger.info(f"Reached expected file count: {expected_image_count}")
                    return True
                    
                if stable_counter >= stable_count_patience:
                    logger.info(f"File count stable for {stable_counter} polls. Finalizing.")
                    return True
            
            time.sleep(polling_interval)
            
        logger.warning(f"Download timed out after {timeout_seconds}s")
        return len(self._list_local_files()) > 0
