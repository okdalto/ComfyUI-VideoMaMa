"""
SAM2 import helper for ComfyUI-VideoMaMa

SAM2 is optional. Nothing is downloaded or installed from here: if the package is
missing, only the SAM2 mask node fails, and its error says how to install it.
"""

import sys
from pathlib import Path
from typing import Callable

INSTALL_STEPS = (
    "Install the official SAM2 package with the Python that runs ComfyUI, in a folder outside ComfyUI:\n"
    "  git clone https://github.com/facebookresearch/sam2.git\n"
    "  cd sam2\n"
    "  pip install -e .\n"
    "Then restart ComfyUI."
)

# Module-level state
_build_sam2_video_predictor = None
_sam2_error = "SAM2 is not installed."


def import_sam2() -> bool:
    """
    Try to import SAM2.

    Returns:
        True if it can be used. If not, the reason is kept for get_sam2().
    """
    global _build_sam2_video_predictor, _sam2_error

    # Versions up to 1.0.2 cloned SAM2 into this node's folder. Keep using that copy.
    old_clone = Path(__file__).parent.parent / "sam2"
    if (old_clone / "sam2" / "__init__.py").is_file() and str(old_clone) not in sys.path:
        sys.path.append(str(old_clone))

    try:
        import sam2
        # No __init__.py: a folder named sam2 next to ComfyUI's main.py, usually the cloned
        # repository, is found before the installed package (which is sam2/sam2 inside it)
        if getattr(sam2, "__file__", None) is None:
            _sam2_error = (
                f"The folder {list(sam2.__path__)[0]} hides the SAM2 package. Move it out of ComfyUI. "
                "If it is the cloned sam2 repository, run pip install -e . in it again."
            )
            return False
        from sam2.build_sam import build_sam2_video_predictor
        sam2_path = Path(sam2.__file__).parent
    except ModuleNotFoundError as e:
        if e.name != "sam2":
            _sam2_error = f"SAM2 could not be imported: {e}."
        return False
    except Exception as e:
        _sam2_error = f"SAM2 could not be imported: {e}."
        return False

    # Check for incompatible SAM2 (e.g., from comfyui-rmbg)
    if "comfyui-rmbg" in str(sam2_path).lower():
        _sam2_error = f"The SAM2 found at {sam2_path} belongs to comfyui-rmbg and is not compatible."
        return False

    if not (sam2_path / "configs" / "sam2.1").exists():
        _sam2_error = f"The SAM2 found at {sam2_path} has no configs/sam2.1 folder."
        return False

    print(f"[VideoMaMa] SAM2 loaded from {sam2_path}")
    _build_sam2_video_predictor = build_sam2_video_predictor
    return True


def get_sam2() -> Callable:
    """
    Get SAM2's build_sam2_video_predictor function.

    Raises:
        RuntimeError: If SAM2 is missing or unusable, with the steps to install it
    """
    if _build_sam2_video_predictor is None:
        raise RuntimeError(f"{_sam2_error}\n{INSTALL_STEPS}")
    return _build_sam2_video_predictor


if not import_sam2():
    print(f"[VideoMaMa] {_sam2_error} SAM2 Video Mask Generator needs it, the other nodes do not.")
