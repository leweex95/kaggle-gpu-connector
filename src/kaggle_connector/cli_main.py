import argparse
import sys
import logging
import shutil
from pathlib import Path
from .jobs import JobManager
from .downloader import SelectiveDownloader
from .auth import DatasetManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Kaggle GPU Connector CLI")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Status command
    status_parser = subparsers.add_parser("status", help="Check kernel status")
    status_parser.add_argument("--kernel_id", required=True, help="Kaggle kernel ID")

    # Download command
    download_parser = subparsers.add_parser("download", help="Download images from kernel")
    download_parser.add_argument("--kernel_id", required=True, help="Kaggle kernel ID")
    download_parser.add_argument("--dest", default="outputs", help="Output directory")
    download_parser.add_argument("--timeout", type=int, default=120, help="Download timeout in seconds")

    # Deploy command
    deploy_parser = subparsers.add_parser("deploy", help="Deploy a kernel job")
    deploy_parser.add_argument("--kernel_id", help="Override standard Kaggle kernel ID (e.g. username/slug)")
    deploy_parser.add_argument("--code_file", help="Python script (.py) or Notebook (.ipynb) to deploy")
    deploy_parser.add_argument("--deploy_dir", default="deploy_tmp", help="Temporary folder for deployment")
    # Kept for backward compatibility
    deploy_parser.add_argument("--kernel_path", help="Folder with kernel-metadata.json")
    deploy_parser.add_argument("--wait", action="store_true", help="Wait for available GPU resources")
    
    deploy_parser.add_argument("--max_jobs", type=int, default=2, help="Max concurrent jobs allowed")
    deploy_parser.add_argument("--timeout", type=int, default=10, help="Wait timeout in minutes")
    deploy_parser.add_argument("--recent_hours", type=int, default=12, help="Hours for activity check threshold")
    deploy_parser.add_argument("--poll", action="store_true", help="Poll status until completion after deploy")

    # Sync dataset command
    dataset_parser = subparsers.add_parser("dataset", help="Sync/create a Kaggle dataset")
    dataset_parser.add_argument("--dataset_id", required=True, help="Kaggle dataset ID (e.g. user/slug)")
    dataset_parser.add_argument("--files", required=True, nargs="+", help="Local files to sync")
    dataset_parser.add_argument("--notes", default="Automated update", help="Version comments")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    try:
        if args.command == "status":
            manager = JobManager(args.kernel_id)
            status = manager.get_status()
            logger.info(f"Status for {args.kernel_id}: {status}")

        elif args.command == "download":
            downloader = SelectiveDownloader(args.kernel_id, args.dest)
            success = downloader.download_images(timeout_seconds=args.timeout)
            if success:
                logger.info("Download complete.")
            else:
                logger.warning("No images downloaded.")

        elif args.command == "deploy":
            manager = JobManager()
            
            deploy_dir = Path(args.deploy_dir or "deploy_tmp")
            deploy_dir.mkdir(parents=True, exist_ok=True)
            
            kernel_path = str(deploy_dir)
            
            # Case 1: Generic code file provided
            if args.code_file:
                if not args.kernel_id:
                    logger.error("--kernel_id [user/slug] is required when using --code_file")
                    sys.exit(1)
                
                code_file_path = Path(args.code_file)
                dest_code_path = deploy_dir / code_file_path.name
                
                # Copy file only if it's not already in the deploy_dir
                if code_file_path.resolve() != dest_code_path.resolve():
                    shutil.copy2(args.code_file, dest_code_path)
                
                final_code_file = code_file_path.name
                if args.code_file.endswith(".py"):
                    # Convert to Notebook
                    logger.info(f"Converting {args.code_file} to IPYNB...")
                    final_code_file = Path(args.code_file).with_suffix(".ipynb").name
                    manager.python_to_notebook(args.code_file, str(deploy_dir / final_code_file))

                # Create metadata in the temp dir
                manager.create_metadata(str(deploy_dir), 
                                        kernel_id=args.kernel_id, 
                                        code_file=final_code_file)
            elif args.kernel_path:
                kernel_path = args.kernel_path
            else:
                logger.error("Must provide either --code_file or --kernel_path")
                sys.exit(1)

            # Deploy
            manager.deploy(kernel_path, wait=args.wait, 
                         max_concurrent=args.max_jobs, 
                         timeout_min=args.timeout, 
                         recent_only_hours=args.recent_hours)
            
            if args.poll:
                logger.info("Polling enabled. Waiting for completion...")
                import json
                meta_file = Path(kernel_path) / "kernel-metadata.json"
                if not meta_file.exists():
                     logger.error("kernel-metadata.json not found in deploy path. Cannot poll.")
                else:
                    with open(meta_file, "r") as f:
                        meta = json.load(f)
                        kernel_id = f"{meta['id']}" 
                        manager.kernel_id = kernel_id
                        manager.poll_until_complete()

        elif args.command == "dataset":
            manager = DatasetManager()
            file_paths = [Path(f) for f in args.files]
            updated = manager.sync_dataset(args.dataset_id, file_paths, version_notes=args.notes)
            logger.info("Dataset " + ("updated" if updated else "skipped"))

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Error executing command {args.command}: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
