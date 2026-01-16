"""
ACO Router - Terrain-Aware Route Finding with Ant Colony Optimization
=====================================================================

A robust, high-performance route finding system using ACO algorithms
optimized for complex terrain with grade constraints.

Features:
- CPU and GPU-accelerated implementations
- Dynamic Parameter Adaptation (DPA)
- Max-Min Ant System (MMAS)
- Terrain-aware heuristics with slope penalties
- Backtracking for deadlock handling
"""

__version__ = "2.0.0"
__author__ = "ACO Router Team"

from .core.environment import Environment
from .core.ant import Ant
from .core.solver import ACOSolver
from .core.gpu_solver import GPUACOSolver
from .core.config import ACOConfig, RouteConstraints, DEMConfig
from .dem.processor import DEMProcessor
from .dem.loader import DEMLoader
from .router import ACORouteFinder
from .gpx_export import (
    export_diverse_routes_to_gpx,
    select_diverse_routes,
    jaccard_similarity
)

__all__ = [
    'Environment',
    'Ant',
    'ACOSolver',
    'GPUACOSolver',
    'ACOConfig',
    'RouteConstraints',
    'DEMConfig',
    'DEMProcessor',
    'DEMLoader',
    'ACORouteFinder',
    'export_diverse_routes_to_gpx',
    'select_diverse_routes',
    'jaccard_similarity',
]
