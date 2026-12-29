"""RH's maintained collection of standalone ComfyUI image nodes."""

from .registration import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, _IMPORT_ERRORS

WEB_DIRECTORY = "./web"

if _IMPORT_ERRORS:
    print("[RH Nodes] Some node families could not be loaded:")
    for error in _IMPORT_ERRORS:
        print(f"  - {error}")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
__version__ = "1.12.2"
