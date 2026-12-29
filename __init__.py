"""RH's maintained collection of standalone ComfyUI image nodes."""

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
_IMPORT_ERRORS = []


def _register(mapping, display_mapping):
    """Register one node family without replacing keys owned by another family."""
    duplicate_keys = set(NODE_CLASS_MAPPINGS).intersection(mapping)
    if duplicate_keys:
        raise RuntimeError(f"Duplicate ComfyUI node IDs: {sorted(duplicate_keys)}")
    NODE_CLASS_MAPPINGS.update(mapping)
    NODE_DISPLAY_NAME_MAPPINGS.update(display_mapping)


try:
    from .nodes import (
        NODE_CLASS_MAPPINGS as _COLOR_RESTORE_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _COLOR_RESTORE_DISPLAY_MAPPINGS,
    )

    _register(_COLOR_RESTORE_MAPPINGS, _COLOR_RESTORE_DISPLAY_MAPPINGS)
except Exception as exc:  # Keep unrelated node families available when one dependency fails.
    _IMPORT_ERRORS.append(f"Reference Color Restore: {exc}")

try:
    from .comic_outline import ComicOutlineDetect

    _register(
        {"ComicOutlineDetect": ComicOutlineDetect},
        {"ComicOutlineDetect": "🎨 漫画轮廓检测 (Comic Outline)"},
    )
except Exception as exc:  # Keep unrelated node families available when one dependency fails.
    _IMPORT_ERRORS.append(f"Comic Outline: {exc}")

try:
    from .bbox_mask_reference import (
        NODE_CLASS_MAPPINGS as _BBOX_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _BBOX_DISPLAY_MAPPINGS,
    )

    _register(_BBOX_MAPPINGS, _BBOX_DISPLAY_MAPPINGS)
except Exception as exc:  # Keep unrelated node families available when one dependency fails.
    _IMPORT_ERRORS.append(f"BBOX Mask Reference: {exc}")

try:
    from .robust_masked_color_match import (
        NODE_CLASS_MAPPINGS as _ROBUST_MATCH_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _ROBUST_MATCH_DISPLAY_MAPPINGS,
    )

    _register(_ROBUST_MATCH_MAPPINGS, _ROBUST_MATCH_DISPLAY_MAPPINGS)
except Exception as exc:  # Keep unrelated node families available when one dependency fails.
    _IMPORT_ERRORS.append(f"Robust Masked Color Match: {exc}")

try:
    from .original_pixel_restore import (
        NODE_CLASS_MAPPINGS as _PIXEL_RESTORE_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _PIXEL_RESTORE_DISPLAY_MAPPINGS,
    )

    _register(_PIXEL_RESTORE_MAPPINGS, _PIXEL_RESTORE_DISPLAY_MAPPINGS)
except Exception as exc:  # Keep unrelated node families available when one dependency fails.
    _IMPORT_ERRORS.append(f"Original Pixel Restore: {exc}")

try:
    from .mekajiki_unmult import (
        NODE_CLASS_MAPPINGS as _UNMULT_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _UNMULT_DISPLAY_MAPPINGS,
    )

    _register(_UNMULT_MAPPINGS, _UNMULT_DISPLAY_MAPPINGS)
except Exception as exc:  # Keep unrelated node families available when one dependency fails.
    _IMPORT_ERRORS.append(f"UnMult: {exc}")

try:
    from .seedream_color_reuse import (
        NODE_CLASS_MAPPINGS as _SEEDREAM_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _SEEDREAM_DISPLAY_MAPPINGS,
    )

    _register(_SEEDREAM_MAPPINGS, _SEEDREAM_DISPLAY_MAPPINGS)
except Exception as exc:
    _IMPORT_ERRORS.append(f"Seedream Layer Color Reuse: {exc}")

try:
    from .shared_color_destripe import (
        NODE_CLASS_MAPPINGS as _DESTRIPE_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _DESTRIPE_DISPLAY_MAPPINGS,
    )
    _register(_DESTRIPE_MAPPINGS, _DESTRIPE_DISPLAY_MAPPINGS)
except Exception as exc:
    _IMPORT_ERRORS.append(f"Shared Color Destripe: {exc}")

try:
    from .corridorkey2 import (
        NODE_CLASS_MAPPINGS as _CORRIDORKEY_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _CORRIDORKEY_DISPLAY_MAPPINGS,
    )
    _register(_CORRIDORKEY_MAPPINGS, _CORRIDORKEY_DISPLAY_MAPPINGS)
except Exception as exc:
    _IMPORT_ERRORS.append(f"CorridorKey2: {exc}")

try:
    from .pure_light_matting import (
        NODE_CLASS_MAPPINGS as _PURE_LIGHT_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _PURE_LIGHT_DISPLAY_MAPPINGS,
    )
    _register(_PURE_LIGHT_MAPPINGS, _PURE_LIGHT_DISPLAY_MAPPINGS)
except Exception as exc:
    _IMPORT_ERRORS.append(f"Pure Light Matting: {exc}")

try:
    from .y367_destripe import (
        NODE_CLASS_MAPPINGS as _Y367_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _Y367_DISPLAY_MAPPINGS,
    )
    _register(_Y367_MAPPINGS, _Y367_DISPLAY_MAPPINGS)
except Exception as exc:
    _IMPORT_ERRORS.append(f"Y367 Destripe: {exc}")

try:
    from .corridorkey2_native import (
        NODE_CLASS_MAPPINGS as _NATIVE_CORRIDOR_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _NATIVE_CORRIDOR_DISPLAY_MAPPINGS,
    )
    _register(_NATIVE_CORRIDOR_MAPPINGS, _NATIVE_CORRIDOR_DISPLAY_MAPPINGS)
except Exception as exc:
    _IMPORT_ERRORS.append(f"Native CorridorKey2: {exc}")

try:
    from .vrmbg3_v6 import (
        NODE_CLASS_MAPPINGS as _VRMBG_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _VRMBG_DISPLAY_MAPPINGS,
    )
    _register(_VRMBG_MAPPINGS, _VRMBG_DISPLAY_MAPPINGS)
except Exception as exc:
    _IMPORT_ERRORS.append(f"VRMBG3 V6: {exc}")

try:
    from .transparent_canvas_split import (
        NODE_CLASS_MAPPINGS as _TRANSPARENT_SPLIT_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _TRANSPARENT_SPLIT_DISPLAY_MAPPINGS,
    )
    _register(_TRANSPARENT_SPLIT_MAPPINGS, _TRANSPARENT_SPLIT_DISPLAY_MAPPINGS)
except Exception as exc:
    _IMPORT_ERRORS.append(f"Transparent Canvas Split: {exc}")

WEB_DIRECTORY = "./web"

if _IMPORT_ERRORS:
    print("[RH Nodes] Some node families could not be loaded:")
    for error in _IMPORT_ERRORS:
        print(f"  - {error}")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
__version__ = "1.12.0"
