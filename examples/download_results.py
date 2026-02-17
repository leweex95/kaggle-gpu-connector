import sys
import argparse
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Add src/ to PYTHONPATH
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from kaggle_connector import SelectiveDownloader

def main():
    parser = argparse.ArgumentParser(description="Download results from Kaggle")
    parser.add_argument("--kernel_id", required=True, help="Kaggle kernel ID")
    parser.add_argument("--dest", default="outputs", help="Output directory")
    parser.add_argument("--timeout", type=int, default=120, help="Download timeout in seconds")
    args = parser.parse_args()

    logger.info(f"Downloading results from {args.kernel_id} to {args.dest}...")
    
    try:
        downloader = SelectiveDownloader(args.kernel_id, str(args.dest))
        success = downloader.download_images(timeout_seconds=args.timeout)
        
        if success:
            logger.info("Successfully downloaded results!")
        else:
            logger.warning("No images found or download timeout reached.")
            
    except Exception as e:
        logger.error(f"Error fetching output: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
