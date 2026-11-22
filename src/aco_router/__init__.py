"""Deterministic terrain and trail-alignment planning."""
import os

# Parallel edge-table builds (kernels.build_tiles) from several Python threads need a thread-safe
# Numba threading layer: "threadsafe" loads tbb, else omp (kernels.threading_layer() says which).
os.environ.setdefault("NUMBA_THREADING_LAYER", "threadsafe")

from .settings import Settings, Constraints, Weights, PROFILES
from .planner import find_routes, geojson, gpx

__version__ = "3.0.0"
__all__ = ["Settings", "Constraints", "Weights", "PROFILES", "find_routes", "geojson", "gpx"]
