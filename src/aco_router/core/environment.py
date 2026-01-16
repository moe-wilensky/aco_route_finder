import numpy as np
import logging
from typing import Tuple
from ..core.config import RouteConstraints

logger = logging.getLogger(__name__)

class Environment:
    def __init__(self, dem: np.ndarray, resolution: float,
                 end_row: int, end_col: int,
                 constraints: RouteConstraints,
                 initial_pheromone: float = 1.0):
        
        if not isinstance(dem, np.ndarray):
            raise TypeError("dem must be a numpy array")
        if dem.ndim != 2:
            raise ValueError(f"dem must be 2D array, got {dem.ndim}D")
        if resolution <= 0:
            raise ValueError(f"resolution must be positive, got {resolution}")
        if not (0 <= end_row < dem.shape[0] and 0 <= end_col < dem.shape[1]):
            raise ValueError(f"end coordinates ({end_row}, {end_col}) out of bounds for DEM shape {dem.shape}")

        self.rows, self.cols = dem.shape
        self.resolution = resolution
        self.end_row = end_row
        self.end_col = end_col
        self.constraints = constraints

        # Neighbor offsets (8-connectivity)
        self.neighbor_offsets = np.array([
            [-1, 0],   # N
            [-1, 1],   # NE
            [0, 1],    # E
            [1, 1],    # SE
            [1, 0],    # S
            [1, -1],   # SW
            [0, -1],   # W
            [-1, -1]   # NW
        ], dtype=np.int32)

        # Static matrices
        self.dem_matrix = dem.copy().astype(np.float32)
        self.slope_matrix = self._calculate_slope_matrix()
        self.heuristic_matrix = self._build_heuristic_matrix()

        # Dynamic matrix
        self.pheromone_matrix = np.full((self.rows, self.cols), 
                                       initial_pheromone, dtype=np.float32)

        logger.info(f"Environment initialized: {self.rows}x{self.cols} grid")
        logger.info(f"  DEM range: {np.nanmin(dem):.1f}m to {np.nanmax(dem):.1f}m")
        logger.info(f"  Resolution: {resolution}m")

    def _calculate_slope_matrix(self) -> np.ndarray:
        valid_mask = ~np.isnan(self.dem_matrix)
        if not valid_mask.any():
            return np.zeros_like(self.dem_matrix)
            
        filled_dem = self.dem_matrix.copy()
        filled_dem[~valid_mask] = np.nanmin(self.dem_matrix[valid_mask])
        
        dy, dx = np.gradient(filled_dem, self.resolution)
        slope = np.sqrt(dx**2 + dy**2)
        slope = np.clip(slope, 0, 5.0)
        slope[~valid_mask] = np.inf
        
        return slope.astype(np.float32)

    def _build_heuristic_matrix(self) -> np.ndarray:
        # Pre-allocate heuristic matrix (Rows, Cols, 8 Neighbors)
        heuristic = np.zeros((self.rows, self.cols, 8), dtype=np.float32)
        
        # Grid indices
        row_grid, col_grid = np.mgrid[0:self.rows, 0:self.cols]
        
        # Calculate maximum possible distance for normalization (diagonal of the map)
        # We multiply by resolution to get real-world meters
        max_possible_dist = np.sqrt(self.rows**2 + self.cols**2) * self.resolution

        for neighbor_idx in range(8):
            dr, dc = self.neighbor_offsets[neighbor_idx]
            
            # Shift grids to represent neighbor positions
            neighbor_rows = row_grid + dr
            neighbor_cols = col_grid + dc
            
            # Valid mask: Neighbor must be within bounds
            valid_mask = (
                (neighbor_rows >= 0) & (neighbor_rows < self.rows) &
                (neighbor_cols >= 0) & (neighbor_cols < self.cols)
            )
            
            # Diagonal distance check
            is_diagonal = (dr != 0 and dc != 0)
            seg_dist = self.resolution * (1.4142 if is_diagonal else 1.0)
            
            # Vectorized heuristic calculation
            # We only process valid indices to avoid IndexError
            valid_indices = np.where(valid_mask)
            
            # Create vectors for current (r,c) and neighbor (nr,nc)
            r = valid_indices[0]
            c = valid_indices[1]
            nr = neighbor_rows[r, c]
            nc = neighbor_cols[r, c]
            
            # 1. Slope Cost (0.0 to ~1.0 or higher for extreme slopes)
            elev_diff = self.dem_matrix[nr, nc] - self.dem_matrix[r, c]
            seg_slope = np.abs(elev_diff) / seg_dist
            
            # 2. Distance Cost (Normalized to 0.0 - 1.0)
            # Distance from neighbor to goal in meters
            dist_to_goal_neighbor = np.sqrt(
                (nr - self.end_row)**2 + (nc - self.end_col)**2
            ) * self.resolution
            
            # NORMALIZE: Divide by max possible distance so this term is usually 0.0-1.0
            norm_dist_to_goal = dist_to_goal_neighbor / max_possible_dist

            # Calculate total cost
            # With normalization, w_dist=1.0 and w_slope=1.0 would treat full map length 
            # as roughly equivalent to a 45-degree slope (100% grade).
            # We typically want slope to be the dominant factor.
            # Suggested config: w_dist=50.0, w_slope=100.0 (or similar magnitude)
            total_cost = (
                norm_dist_to_goal * self.constraints.w_dist +
                seg_slope * self.constraints.w_slope
            )
            
            # Assign values
            # If slope is too steep, heuristic is 0 (impossible move)
            # Otherwise, heuristic is inverse of cost
            slope_ok = seg_slope <= self.constraints.max_segment_grade
            
            # We use a temporary array to hold results for valid indices
            h_values = np.zeros(len(r), dtype=np.float32)
            
            # Only calculate 1/cost where slope is okay
            mask_slope = slope_ok
            if np.any(mask_slope):
                h_values[mask_slope] = 1.0 / (total_cost[mask_slope] + self.constraints.heuristic_epsilon)
            
            # Write back to main matrix
            heuristic[r, c, neighbor_idx] = h_values

        # IMPORTANT: Numba requires float32 or float64. float16 is NOT supported.
        heuristic = heuristic.astype(np.float32)
        
        logger.info(f"  Built heuristic matrix: {heuristic.shape}")
        logger.info(f"  Heuristic range: {heuristic.min():.3f} to {heuristic.max():.3f}")
        logger.info(f"  Memory: {heuristic.nbytes / 1024 / 1024:.1f} MB")
        
        return heuristic

    def update_pheromones(self, rho: float):
        """
        Global pheromone evaporation.
        """
        self.pheromone_matrix *= (1.0 - rho)

    def deposit_pheromone(self, path: list, amount: float):
        """
        Deposit pheromones along a path.
        """
        for row, col in path:
            if 0 <= row < self.rows and 0 <= col < self.cols:
                self.pheromone_matrix[row, col] += amount

    def clamp_pheromones(self, tau_min: float, tau_max: float):
        """
        Apply MMAS bounds to pheromones.
        """
        np.clip(self.pheromone_matrix, tau_min, tau_max, out=self.pheromone_matrix)