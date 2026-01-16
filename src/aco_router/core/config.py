"""Configuration classes for ACO route finding"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RouteConstraints:
    """Route optimization constraints"""
    max_segment_grade: float = 0.45  # Maximum slope for any single segment (45%)
    max_average_climb_grade: float = 0.15  # Maximum average grade over climbs (15%)
    max_detour_factor: float = 3.0  # Allow routes up to 3x longer than direct
    allow_forced_start: bool = False  # Allow first move to bypass constraints
    validate_endpoints: bool = True  # Validate start/end points before running
    
    # Heuristic weights for inverse cost formula (Phase 1.2)
    w_dist: float = 1.0  # Weight for distance cost
    w_slope: float = 100.0  # Weight for slope cost (higher = more penalty for steep slopes)
    w_rough: float = 0.0  # Weight for roughness cost (not yet implemented)
    heuristic_epsilon: float = 1e-6  # Small constant to prevent division by zero


@dataclass
class ACOConfig:
    """ACO algorithm parameters with defaults from ACO_update.md"""
    
    # Core ACO parameters
    alpha: float = 1.0  # Pheromone importance
    beta: float = 2.5  # Heuristic importance (terrain awareness)
    rho: float = 0.1  # Evaporation rate
    
    # Population settings
    num_ants: int = 100  # Number of ants per iteration
    iterations: int = 100  # Number of iterations
    
    # MMAS parameters
    q_constant: float = 1000.0  # Scaling constant for pheromone deposits
    tau_min: float = 0.01  # Minimum pheromone level (MMAS)
    tau_max: float = 10.0  # Maximum pheromone level (MMAS)
    
    # Dynamic Parameter Adaptation (DPA)
    enable_dpa: bool = True  # Enable dynamic parameter adaptation
    exploration_phase_end: float = 0.3  # End exploration at 30% of iterations
    exploitation_phase_start: float = 0.7  # Start exploitation at 70% of iterations
    
    # Exploration phase parameters (iter < 30%)
    exploration_alpha: float = 0.5  # Low pheromone importance
    exploration_beta: float = 3.0  # High heuristic importance
    exploration_rho: float = 0.5  # High evaporation
    
    # Exploitation phase parameters (iter > 70%)
    exploitation_alpha: float = 3.0  # High pheromone importance
    exploitation_beta: float = 1.5  # Lower heuristic importance
    exploitation_rho: float = 0.1  # Low evaporation
    
    # Ant behavior
    enable_backtracking: bool = True  # Enable backtracking for deadlocks
    max_backtracks: int = 5  # Maximum backtracks per ant
    
    # Performance
    use_multiprocessing: bool = False  # Use multiprocessing for parallelization
    num_processes: Optional[int] = None  # Number of processes (None = CPU count)
    use_numba: bool = True  # Use Numba JIT-compiled solver for performance
    
    def __post_init__(self):
        """Validate configuration parameters"""
        if self.alpha < 0 or self.beta < 0 or self.rho < 0 or self.rho > 1:
            raise ValueError("Invalid ACO parameters")
        if self.tau_min >= self.tau_max:
            raise ValueError("tau_min must be less than tau_max")
        if self.num_ants < 1 or self.iterations < 1:
            raise ValueError("num_ants and iterations must be positive")


@dataclass
class DEMConfig:
    """DEM processing configuration"""
    resolution: float = 25.0  # Target resolution in meters
    target_crs: Optional[str] = None  # Target CRS (auto-detect if None)
    nodata_value: Optional[float] = None  # NoData value (auto-detect if None)
    buffer_pixels: int = 100  # Buffer around route for cropping
    
    # Slope calculation
    max_slope_clip: float = 5.0  # Clip slopes to prevent artifacts
    fill_nodata: bool = True  # Fill NoData areas
    
    # Downsampling for multi-pass
    coarse_factor: int = 10  # Downsampling factor for coarse pass
    enable_multipass: bool = True  # Use coarse-to-fine optimization
