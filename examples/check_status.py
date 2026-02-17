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

from kaggle_connector import JobManager

def main():
    parser = argparse.ArgumentParser(description="Check Kaggle status")
    parser.add_argument("--kernel_id", help="Kaggle kernel ID (username/slug)")
    parser.add_argument("--count", action="store_true", help="Count ALL running jobs for current user")
    parser.add_argument("--wait", action="store_true", help="Wait for resources (max 2 jobs)")
    args = parser.parse_args()

    try:
        if args.count:
            logger.info("Counting all currently running jobs on Kaggle...")
            manager = JobManager()
            count = manager.count_running_jobs()
            logger.info("-" * 40)
            logger.info(f"ACTIVE JOBS: {count}/2")
            logger.info("-" * 40)
            return

        if args.wait:
            logger.info("Waiting for available resources...")
            manager = JobManager()
            success = manager.wait_for_resource(timeout_min=10)
            if success:
                logger.info("Resource ready!")
            else:
                logger.error("Failed to acquire resources within timeout.")
                sys.exit(1)
            return

        if args.kernel_id:
            logger.info(f"Connecting to Kaggle to check status for: {args.kernel_id}")
            manager = JobManager(args.kernel_id)
            status = manager.get_status()
            logger.info("-" * 40)
            logger.info(f"JOB STATUS: {status}")
            logger.info("-" * 40)
            return

        parser.print_help()

    except Exception as e:
        logger.error(f"Error checking status: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
