"""Calls into the optional native engine (`least_effort_native`)."""
import importlib

from .contract import TerrainGrid

INSTALL = ".venv/bin/pip install ./src/least_effort_cpp"


def native():
    """The compiled module; imported on first use so the rest of the package works without it."""
    try:
        return importlib.import_module("least_effort_native")
    except ImportError as exc:
        raise RuntimeError(f"The least-effort native engine is not installed: run `{INSTALL}`") from exc


def available():
    try:
        native()
    except RuntimeError:
        return False
    return True


def checksum(grid: TerrainGrid):
    """Round-trip check of the terrain contract: the native side's view of the arrays."""
    return dict(native().checksum(grid.elevation, grid.mask))
