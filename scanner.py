"""
scanner.py
----------
Uses the Windows OS file system API (os.walk, os.stat) to recursively
scan a directory and collect file metadata.
"""

import os
import time
import logging

from config import SUPPORTED_EXTENSIONS, EXCLUDED_DIRS

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def get_file_metadata(filepath: str) -> dict:
    """
    Extract OS-level metadata for a file using os.stat().
    Returns path, name, extension, size_kb, and modified date.
    """
    stat = os.stat(filepath)
    return {
        "path":      filepath,
        "name":      os.path.basename(filepath),
        "extension": os.path.splitext(filepath)[1].lower(),
        "size_kb":   round(stat.st_size / 1024, 2),
        "modified":  time.strftime(
                         "%Y-%m-%d %H:%M",
                         time.localtime(stat.st_mtime)
                     ),
    }


def scan_files(root_dir: str) -> list:
    """
    Recursively walk root_dir using os.walk().
    Returns a list of metadata dicts for every supported file found.
    Skips excluded dirs and inaccessible files silently.
    """
    if not os.path.isdir(root_dir):
        raise ValueError(f"Root directory does not exist: {root_dir}")

    found   = []
    skipped = 0

    for dirpath, dirnames, filenames in os.walk(root_dir):
        # Prune excluded directories in-place
        dirnames[:] = [
            d for d in dirnames
            if d not in EXCLUDED_DIRS and not d.startswith(".")
        ]

        for filename in filenames:
            ext = os.path.splitext(filename)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue

            full_path = os.path.join(dirpath, filename)
            try:
                meta = get_file_metadata(full_path)
                found.append(meta)
            except (PermissionError, OSError) as e:
                logger.warning(f"Skipping {full_path}: {e}")
                skipped += 1

    logger.info(f"Scan complete — {len(found)} files found, {skipped} skipped.")
    return found


if __name__ == "__main__":
    from config import ROOT_DIR
    files = scan_files(ROOT_DIR)
    for f in files[:5]:
        print(f)
