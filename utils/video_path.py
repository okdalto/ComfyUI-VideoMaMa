"""
Checks for the /videomama/video_frame route.

The route takes a file name from the browser, so nothing in it can be trusted.
"""

import os
import re
from typing import Optional

# Same list as the video check in web/js/point_selector.js
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv", ".m4v"}


def resolve_input_video(input_dir: str, filename: str) -> Optional[str]:
    """
    Turn a requested file name into the real path of a video inside input_dir.

    Returns None if the name points anywhere else, if it is not a regular file,
    or if it is not a video. Subfolders of input_dir are fine.
    """
    if not filename or "\0" in filename:
        return None

    # Refuse absolute paths, drive letters, UNC shares and ".." before touching the disk
    if filename[0] in "/\\" or os.path.isabs(filename) or os.path.splitdrive(filename)[0]:
        return None
    if ".." in filename.replace("\\", "/").split("/"):
        return None

    try:
        root = os.path.realpath(input_dir)
        path = os.path.realpath(os.path.join(root, filename))
        # realpath follows symlinks; commonpath compares whole folder names,
        # so "input_backup" does not pass as "input"
        if os.path.commonpath([os.path.normcase(root), os.path.normcase(path)]) != os.path.normcase(root):
            return None
        if not os.path.isfile(path):
            return None
    except (OSError, ValueError):
        return None

    if os.path.splitext(path)[1].lower() not in VIDEO_EXTENSIONS:
        return None
    return path


def parse_frame_index(value: str) -> Optional[int]:
    """Return a non-negative frame number, or None if the value is anything else."""
    if re.fullmatch(r"[0-9]{1,9}", value):
        return int(value)
    return None
