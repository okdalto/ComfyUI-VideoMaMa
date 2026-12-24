"""
Model locations for ComfyUI-VideoMaMa

Models live in ComfyUI/models/VideoMaMa. Versions up to 1.0.2 kept them in
checkpoints/ inside this node's folder. Workflows still store those paths, so a
leading "checkpoints/" is accepted, and models already in the old place are used.
"""

from pathlib import Path

import folder_paths

NODE_DIR = Path(__file__).parent.parent


def locate_model(path: str) -> Path:
    """
    Turn a path typed into a node into a real location.

    Returns an existing file or folder, or a place under ComfyUI/models/VideoMaMa
    to download to. Downloads never go anywhere else.

    Raises:
        FileNotFoundError: If nothing exists there and it is no place to download to
    """
    # A relative path is looked up in the old place first; an absolute one is used as is
    existing = NODE_DIR / path
    if existing.exists():
        return existing

    parts = Path(path).parts
    if parts and parts[0] == "checkpoints":
        parts = parts[1:]
    if not parts or Path(path).anchor or ".." in parts:
        raise FileNotFoundError(
            f"Model not found: {path}\n"
            f"Models are only downloaded into {Path(folder_paths.models_dir) / 'VideoMaMa'}. "
            f"Use a path inside that folder, or one that already exists."
        )
    return Path(folder_paths.models_dir, "VideoMaMa", *parts)
