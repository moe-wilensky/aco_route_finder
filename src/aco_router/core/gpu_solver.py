"""
GPU-Accelerated Vectorized ACO Solver
======================================

Fully vectorized GPU implementation of ACO solver using CuPy for CUDA operations.
Processes all ants in parallel using array operations instead of object loops.

Key Design:
-----------
- Uses state arrays for all ants instead of Ant objects
- Batch processing: All ants evaluated simultaneously
- Path history stored in fixed-size GPU arrays (max_steps limitation)
- Significant speedup for large ant populations

Challenges Addressed:
--------------------
- Path history management: Uses fixed-size pre-allocated arrays on GPU
- Variable-length paths: Tracks active ants with boolean masks
- Memory efficiency: Paths stored compactly, reconstructed on-demand
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import time

try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    cp = None

from .environment import Environment
from .ant import Ant
from .config import ACOConfig, RouteConstraints
from .solver import ACOSolver


class VectorizedGPUACOSolver(ACOSolver):
    """
    Fully vectorized GPU-accelerated ACO Solver using CuPy
    
    Instead of processing ants one-by-one in a loop, this implementation
    processes ALL ants simultaneously using GPU array operations.
    
    Architecture:
    - current_positions[num_ants, 2]: Current (row, col) for each ant
    - active_mask[num_ants]: Which ants are still exploring
    - path_history[num_ants, max_steps, 2]: Full path history for pheromone deposit
    - path_lengths[num_ants]: How many steps each ant has taken
    - distances[num_ants]: Total distance traveled
    - climbs[num_ants]: Total elevation gain
    """
    
    def __init__(self, environment: Environment, 
                 config: ACOConfig,
                 constraints: RouteConstraints,
                 start_row: int, start_col: int,
                 end_row: int, end_col: int,
                 use_gpu: bool = True,
                 output_dir: Optional[Path] = None,
                 run_name: Optional[str] = None):
        """
        Initialize vectorized GPU-accelerated ACO solver
        
        Args:
            environment: Environment object
            config: ACO configuration
            constraints: Route constraints
            start_row, start_col: Start coordinates
            end_row, end_col: Goal coordinates
            use_gpu: Whether to use GPU acceleration (if available)
            output_dir: Directory for logging (optional)
            run_name: Name for this run (optional)
        """
        super().__init__(environment, config, constraints, 
                        start_row, start_col, end_row, end_col,
                        output_dir, run_name)
        
        self.use_gpu = use_gpu and GPU_AVAILABLE
        
        if self.use_gpu:
            print(f"  GPU acceleration: ENABLED (Vectorized CuPy)")
            self._transfer_to_gpu()
            self._initialize_ant_arrays()
        else:
            if use_gpu and not GPU_AVAILABLE:
                print(f"  GPU acceleration: DISABLED (CuPy not available)")
            else:
                print(f"  GPU acceleration: DISABLED (user choice)")
    
    def _transfer_to_gpu(self):
        """Transfer large matrices to GPU memory"""
        # Convert pheromone matrix to GPU
        self.gpu_pheromones = cp.asarray(self.environment.pheromone_matrix)
        
        # Convert heuristic matrix to GPU (read-only)
        self.gpu_heuristics = cp.asarray(self.environment.heuristic_matrix)
        
        # Convert DEM to GPU for distance/climb calculations
        self.gpu_dem = cp.asarray(self.environment.dem_matrix)
        
        # Store bounds as GPU scalars
        self.gpu_tau_min = cp.float32(self.config.tau_min)
        self.gpu_tau_max = cp.float32(self.config.tau_max)
        
        # Store neighbor offsets on GPU
        self.gpu_neighbor_offsets = cp.asarray(self.environment.neighbor_offsets)
        
        print(f"    Transferred {self.gpu_pheromones.nbytes / 1024**2:.2f} MB to GPU")
    
    def _initialize_ant_arrays(self):
        self.num_ants = self.config.num_ants
        self.current_positions = cp.zeros((self.num_ants, 2), dtype=cp.int32)
        self.active_mask = cp.zeros(self.num_ants, dtype=cp.bool_)
        self.path_history = cp.zeros((self.num_ants, self.max_steps, 2), dtype=cp.int32)
        self.path_lengths = cp.zeros(self.num_ants, dtype=cp.int32)
        self.previous_positions = cp.zeros((self.num_ants, 2), dtype=cp.int32)
        
        # Metrics
        self.distances = cp.zeros(self.num_ants, dtype=cp.float32)
        self.climbs = cp.zeros(self.num_ants, dtype=cp.float32)
        self.reached_goal = cp.zeros(self.num_ants, dtype=cp.bool_)
        
        # Backtracking state
        self.banned_neighbors = cp.full(self.num_ants, -1, dtype=cp.int8)
        self.backtrack_counts = cp.zeros(self.num_ants, dtype=cp.int32)

        # --- CRITICAL FIX: Persistent Global Best Storage ---
        # We store the actual path data here, not just an index
        self.global_best_path = cp.zeros((self.max_steps, 2), dtype=cp.int32)
        self.global_best_path_len = 0
        
        print(f"    Allocated {self.path_history.nbytes / 1024**2:.2f} MB for path history")
        print(f"    Allocated persistent buffer for Global Best Path")    

    def _transfer_from_gpu(self):
        """Transfer results back from GPU"""
        if self.use_gpu:
            self.environment.pheromone_matrix = cp.asnumpy(self.gpu_pheromones)
    
    def _reset_ant_states(self):
        """Reset all ant states to start position"""
        # All ants start at same position
        self.current_positions[:, 0] = self.start_row
        self.current_positions[:, 1] = self.start_col
        
        # All ants are active
        self.active_mask[:] = True
        
        # Reset path histories
        self.path_history[:, 0, 0] = self.start_row
        self.path_history[:, 0, 1] = self.start_col
        self.path_lengths[:] = 1  # One step (starting position)
        
        # Initialize previous positions to start (no previous move yet)
        self.previous_positions[:, 0] = self.start_row
        self.previous_positions[:, 1] = self.start_col
        
        # Reset metrics
        self.distances[:] = 0.0
        self.climbs[:] = 0.0
        self.reached_goal[:] = False
        
        # Reset backtracking state
        self.banned_neighbors[:] = -1  # No bans initially
        self.backtrack_counts[:] = 0
    
    def _check_goals(self):
        """Check which ants have reached the goal - VECTORIZED"""
        # Get current positions of all active ants
        at_goal = (
            (self.current_positions[:, 0] == self.end_row) & 
            (self.current_positions[:, 1] == self.end_col)
        )
        
        # Update reached_goal and deactivate ants that reached goal
        self.reached_goal |= at_goal
        self.active_mask &= ~at_goal
    
    def _get_neighbor_indices(self, positions):
        """
        Calculate neighbor positions for all given positions - VECTORIZED
        
        Args:
            positions: [N, 2] array of (row, col) positions
        
        Returns:
            neighbors: [N, 8, 2] array of neighbor coordinates
            valid_mask: [N, 8] boolean mask indicating valid neighbors
        """
        N = positions.shape[0]
        
        # Broadcast positions to [N, 8, 2] and add offsets
        positions_expanded = positions[:, cp.newaxis, :]  # [N, 1, 2]
        offsets_expanded = self.gpu_neighbor_offsets[cp.newaxis, :, :]  # [1, 8, 2]
        
        neighbors = positions_expanded + offsets_expanded  # [N, 8, 2]
        
        # Check bounds
        rows, cols = self.gpu_dem.shape
        valid_mask = (
            (neighbors[:, :, 0] >= 0) &
            (neighbors[:, :, 0] < rows) &
            (neighbors[:, :, 1] >= 0) &
            (neighbors[:, :, 1] < cols)
        )
        
        return neighbors, valid_mask
    
    def _compute_scores_vectorized(self, active_ant_indices, alpha, beta):
        """
        Compute transition scores for all active ants - FULLY VECTORIZED
        
        Args:
            active_ant_indices: Indices of ants that are still active
            alpha: Pheromone importance
            beta: Heuristic importance
        
        Returns:
            scores: [num_active_ants, 8] array of transition scores
            neighbors: [num_active_ants, 8, 2] array of neighbor positions
            valid_mask: [num_active_ants, 8] boolean mask
        """
        num_active = len(active_ant_indices)
        if num_active == 0:
            return cp.array([]), cp.array([]), cp.array([])
        
        # Get current positions of active ants
        active_positions = self.current_positions[active_ant_indices]  # [num_active, 2]
        
        # Get neighbor coordinates and validity
        neighbors, valid_mask = self._get_neighbor_indices(active_positions)  # [num_active, 8, 2], [num_active, 8]
        
        # Extract pheromone values for all neighbors
        # Use advanced indexing: P[rows, cols] for vectorized lookup
        neighbor_rows = neighbors[:, :, 0]  # [num_active, 8]
        neighbor_cols = neighbors[:, :, 1]  # [num_active, 8]
        
        # Clamp to valid indices (invalid ones will be masked out anyway)
        neighbor_rows = cp.clip(neighbor_rows, 0, self.gpu_pheromones.shape[0] - 1)
        neighbor_cols = cp.clip(neighbor_cols, 0, self.gpu_pheromones.shape[1] - 1)
        
        pheromone_values = self.gpu_pheromones[neighbor_rows, neighbor_cols]  # [num_active, 8]
        
        # Extract heuristic values
        # Heuristic matrix is [rows, cols, 8] - third dimension is neighbor direction
        current_rows = active_positions[:, 0]
        current_cols = active_positions[:, 1]
        
        # Expand to get all 8 directions: [num_active, 8]
        neighbor_indices = cp.arange(8, dtype=cp.int32)
        heuristic_values = self.gpu_heuristics[
            current_rows[:, cp.newaxis], 
            current_cols[:, cp.newaxis], 
            neighbor_indices[cp.newaxis, :]
        ]  # [num_active, 8]
        
        # Convert heuristics to float32 to prevent underflow
        heuristic_values = heuristic_values.astype(cp.float32)
        
        # Calculate scores: pheromone^alpha * heuristic^beta
        scores = (pheromone_values ** alpha) * (heuristic_values ** beta)  # [num_active, 8]
        
        # Apply validity mask (out-of-bounds neighbors get score 0)
        scores = cp.where(valid_mask, scores, 0.0)
        
        # Prevent immediate reversal - check if neighbor is previous position
        # Matches CPU solver behavior (no global tabu, only immediate reversal prevention)
        prev_positions = self.previous_positions[active_ant_indices]  # [num_active, 2]
        
        # Check if each neighbor matches the previous position
        is_previous = (
            (neighbor_rows == prev_positions[:, 0, cp.newaxis]) & 
            (neighbor_cols == prev_positions[:, 1, cp.newaxis])
        )  # [num_active, 8]
        
        # Zero out scores for neighbors that are the previous position
        scores = cp.where(is_previous, 0.0, scores)
        
        # Smart Backtracking: Apply Ban Mask
        # Get the neighbor index to ban for each active ant
        ban_k = self.banned_neighbors[active_ant_indices]  # shape (num_active,)
        # Create mask for ants that have bans (ban_k >= 0)
        mask_ban = (ban_k >= 0)
        if mask_ban.any():
            # Zero out the banned neighbor scores
            # Use fancy indexing: for each ant with a ban, set scores[ant_idx, ban_k] = 0
            ant_range = cp.arange(num_active)
            scores[mask_ban, ban_k[mask_ban]] = 0.0
        
        return scores, neighbors, valid_mask
    
    def _select_next_moves_vectorized(self, scores, neighbors, active_ant_indices):
        """
        Select next moves for all active ants using roulette wheel - VECTORIZED
        
        Args:
            scores: [num_active, 8] transition scores
            neighbors: [num_active, 8, 2] neighbor coordinates
            active_ant_indices: Indices of active ants
        
        Returns:
            selected_neighbors: [num_active, 2] chosen next positions
            stuck_mask: [num_active] boolean indicating which ants are stuck
        """
        num_active = scores.shape[0]
        if num_active == 0:
            return cp.array([]), cp.array([])
        
        # Calculate total scores per ant
        total_scores = cp.sum(scores, axis=1)  # [num_active]
        
        # Identify stuck ants (all neighbors have score 0)
        stuck_mask = (total_scores == 0)
        
        # Compute probabilities (normalize scores)
        # Add small epsilon to avoid division by zero
        probabilities = scores / (total_scores[:, cp.newaxis] + 1e-10)  # [num_active, 8]
        
        # Cumulative probabilities for roulette wheel
        cumulative_probs = cp.cumsum(probabilities, axis=1)  # [num_active, 8]
        
        # Random selection using roulette wheel
        random_values = cp.random.rand(num_active, 1)  # [num_active, 1]
        
        # Find first index where cumulative_prob >= random_value
        # This is the selected neighbor index for each ant
        selected_indices = cp.argmax(cumulative_probs >= random_values, axis=1)  # [num_active]
        
        # Extract selected neighbor coordinates
        # Use advanced indexing to select the chosen neighbor for each ant
        ant_range = cp.arange(num_active)
        selected_neighbors = neighbors[ant_range, selected_indices, :]  # [num_active, 2]
        
        return selected_neighbors, stuck_mask
    
    def _update_positions_and_paths(self, active_ant_indices, selected_neighbors, stuck_mask):
        """
        Update ant positions and path histories - VECTORIZED with Smart Backtracking
        
        Args:
            active_ant_indices: Indices of ants that were active
            selected_neighbors: [num_active, 2] chosen positions
            stuck_mask: [num_active] which ants got stuck
        """
        num_active = len(active_ant_indices)
        if num_active == 0:
            return
        
        # Calculate which ants can actually move (not stuck)
        can_move = ~stuck_mask
        moving_ant_indices = active_ant_indices[can_move]
        moving_neighbors = selected_neighbors[can_move]
        
        # --- HANDLE SUCCESSFUL MOVERS ---
        if len(moving_ant_indices) > 0:
            # Save current positions as previous before updating
            self.previous_positions[moving_ant_indices] = self.current_positions[moving_ant_indices]
            
            # Update current positions for moving ants
            self.current_positions[moving_ant_indices] = moving_neighbors
            
            # Add to path history
            current_lengths = self.path_lengths[moving_ant_indices]
            
            # Ensure we don't exceed max_steps
            valid_moves = current_lengths < self.max_steps
            valid_ant_indices = moving_ant_indices[valid_moves]
            valid_neighbors = moving_neighbors[valid_moves]
            valid_lengths = current_lengths[valid_moves]
            
            if len(valid_ant_indices) > 0:
                # Use advanced indexing to update path history
                self.path_history[valid_ant_indices, valid_lengths] = valid_neighbors
                self.path_lengths[valid_ant_indices] += 1
                
                # Reset bans on successful move (we're in a new valid spot)
                self.banned_neighbors[valid_ant_indices] = -1
            
            # Deactivate ants that exceeded max_steps
            exceeded_ant_indices = moving_ant_indices[~valid_moves]
            self.active_mask[exceeded_ant_indices] = False
        
        # --- SMART BACKTRACKING PHASE (STUCK ANTS) ---
        stuck_ant_indices = active_ant_indices[stuck_mask]
        
        if len(stuck_ant_indices) > 0:
            # Identify candidates for backtracking
            can_backtrack = (
                (self.path_lengths[stuck_ant_indices] > 1) & 
                (self.backtrack_counts[stuck_ant_indices] < self.config.max_backtracks)
            )
            
            if can_backtrack.any():
                # Get indices of ants that will backtrack
                backtrack_indices = stuck_ant_indices[can_backtrack]
                
                # A. Access History
                curr_len = self.path_lengths[backtrack_indices]
                
                # Current (Trap) Position
                curr_pos = self.current_positions[backtrack_indices]  # [N, 2]
                
                # Previous (Safe) Position - look back to the previous step
                # Path history indices: curr_len - 2 (since curr_len includes current position)
                prev_indices = curr_len - 2
                
                # Use advanced indexing to get previous positions
                ant_range = cp.arange(len(backtrack_indices))
                prev_pos = self.path_history[backtrack_indices, prev_indices, :]  # [N, 2]
                
                # B. Metric Correction (Undo)
                # Calculate deltas
                deltas = curr_pos - prev_pos  # [N, 2]
                
                # Calculate segment distances
                seg_dists = cp.sqrt(cp.sum(deltas**2, axis=1)) * self.environment.resolution
                
                # Calculate elevation changes
                curr_elevs = self.gpu_dem[curr_pos[:, 0], curr_pos[:, 1]]
                prev_elevs = self.gpu_dem[prev_pos[:, 0], prev_pos[:, 1]]
                elev_diffs = curr_elevs - prev_elevs
                
                # Only subtract positive climbs
                climb_corrections = cp.maximum(elev_diffs, 0)
                
                # Subtract from metrics
                self.distances[backtrack_indices] -= seg_dists
                self.climbs[backtrack_indices] -= climb_corrections
                
                # C. Calculate Ban Direction
                # Find which neighbor 'k' led to the trap
                # We need to find the offset that matches the delta
                # deltas is [N, 2], neighbor_offsets is [8, 2]
                # We need to find which of the 8 offsets matches each delta
                
                # Expand dims for broadcasting: deltas [N, 1, 2], offsets [1, 8, 2]
                deltas_expanded = deltas[:, cp.newaxis, :]  # [N, 1, 2]
                offsets_expanded = self.gpu_neighbor_offsets[cp.newaxis, :, :]  # [1, 8, 2]
                
                # Check equality: [N, 8, 2] -> [N, 8]
                matches = cp.all(deltas_expanded == offsets_expanded, axis=2)
                
                # Get the k index for each ant (argmax finds first True)
                bad_k = cp.argmax(matches.astype(cp.int32), axis=1)  # [N]
                
                # Set bans
                self.banned_neighbors[backtrack_indices] = bad_k.astype(cp.int8)
                
                # D. Physical Retreat
                self.path_lengths[backtrack_indices] = curr_len - 1
                
                # Update previous_positions before updating current
                # Previous becomes the node before prev_pos (if it exists)
                can_get_prev_prev = (curr_len > 2)
                if can_get_prev_prev.any():
                    backtrack_with_history = backtrack_indices[can_get_prev_prev]
                    prev_prev_indices = curr_len[can_get_prev_prev] - 3
                    ant_range_hist = cp.arange(len(backtrack_with_history))
                    prev_prev_pos = self.path_history[backtrack_with_history, prev_prev_indices, :]
                    self.previous_positions[backtrack_with_history] = prev_prev_pos
                
                # For ants with no prev_prev (path_len == 2), previous stays as is
                
                self.current_positions[backtrack_indices] = prev_pos
                self.backtrack_counts[backtrack_indices] += 1
                
                # IMPORTANT: These ants remain 'active' for the next loop
                # They already have active_mask = True, so no change needed
            
            # E. KILL TRULY STUCK ANTS (those that can't backtrack)
            cannot_backtrack = ~can_backtrack
            if cannot_backtrack.any():
                truly_stuck = stuck_ant_indices[cannot_backtrack]
                self.active_mask[truly_stuck] = False
    
    def _calculate_metrics_vectorized(self):
        """
        Calculate distance and climb for ALL ants in parallel using matrix operations.
        No CPU loops or data transfers - pure GPU computation.
        """
        # 1. Create a mask for valid steps (shape: [num_ants, max_steps-1])
        # We look at segments, so we have 1 fewer segment than points
        steps = cp.arange(self.max_steps - 1)
        # valid_steps_mask is True for any segment index less than the path length - 1
        valid_steps_mask = steps[None, :] < (self.path_lengths[:, None] - 1)

        # 2. Get all coordinates at once (Shape: [num_ants, max_steps, 2])
        # We treat the path history as a massive 3D tensor
        coords = self.path_history

        # 3. Calculate Euclidean Distance (Vectorized)
        # Difference between step T and T+1
        deltas = coords[:, 1:, :] - coords[:, :-1, :]  # [num_ants, max_steps-1, 2]
        
        # Sqrt(dx^2 + dy^2) * Resolution
        segment_distances = cp.sqrt(cp.sum(deltas**2, axis=2)) * self.environment.resolution
        
        # Sum only the valid segments using the mask
        self.distances = cp.sum(segment_distances * valid_steps_mask, axis=1)

        # 4. Calculate Elevation Change (Vectorized)
        # Advanced indexing to pull elevations for every point in path history at once
        # Result shape: [num_ants, max_steps]
        path_elevations = self.gpu_dem[coords[:, :, 0], coords[:, :, 1]]
        
        # Diff between T and T+1
        elevation_changes = path_elevations[:, 1:] - path_elevations[:, :-1]
        
        # Only count positive climbs (climb = max(diff, 0))
        positive_climbs = cp.maximum(elevation_changes, 0)
        
        # Sum only valid segments
        self.climbs = cp.sum(positive_climbs * valid_steps_mask, axis=1)
    
    def run_single_iteration_vectorized_inplace(self, iteration: int):
        """
        Run one iteration with fully vectorized GPU processing - IN-PLACE
        
        All ants are processed simultaneously at each step.
        Results stay on GPU - no Ant object reconstruction.
        
        Args:
            iteration: Current iteration number
        """
        # Get adapted parameters
        alpha, beta, rho = self.adapt_parameters(iteration)
        
        # Reset ant states for new iteration
        self._reset_ant_states()
        
        # Main exploration loop
        for step in range(self.max_steps):
            # Check which ants reached goal
            self._check_goals()
            
            # Get indices of active ants
            active_ant_indices = cp.where(self.active_mask)[0]
            
            if len(active_ant_indices) == 0:
                # All ants finished (reached goal or stuck)
                break
            
            # Compute transition scores for all active ants
            scores, neighbors, valid_mask = self._compute_scores_vectorized(
                active_ant_indices, alpha, beta
            )
            
            # Select next moves using roulette wheel
            selected_neighbors, stuck_mask = self._select_next_moves_vectorized(
                scores, neighbors, active_ant_indices
            )
            
            # Update positions and paths
            self._update_positions_and_paths(
                active_ant_indices, selected_neighbors, stuck_mask
            )
        
        # Calculate metrics for all ants
        self._calculate_metrics_vectorized()
        
        # NO Ant object reconstruction - keep everything on GPU!
    
    def _reconstruct_single_ant(self, ant_idx: int = None) -> Ant:
        """
        Reconstruct a single Ant object from GPU arrays - MINIMAL TRANSFER
        
        Args:
            ant_idx: Index of ant to reconstruct (if None, uses global best path)
        
        Returns:
            Ant object with populated path and metrics
        """
        # If no index given, reconstruct from persistent global best buffer
        if ant_idx is None:
            if self.global_best_path_len == 0:
                return None
            path_data = cp.asnumpy(self.global_best_path[:self.global_best_path_len])
            distance = self.best_ant_distance
            climb = self.best_ant_climb
            reached_goal = True
            current_pos = path_data[-1] if len(path_data) > 0 else [self.start_row, self.start_col]
        else:
            # Transfer only the data for this one ant
            path_length = int(cp.asnumpy(self.path_lengths[ant_idx]))
            path_data = cp.asnumpy(self.path_history[ant_idx, :path_length, :])
            distance = float(cp.asnumpy(self.distances[ant_idx]))
            climb = float(cp.asnumpy(self.climbs[ant_idx]))
            reached_goal = bool(cp.asnumpy(self.reached_goal[ant_idx]))
            current_pos = cp.asnumpy(self.current_positions[ant_idx])
        
        # Create Ant object
        ant = Ant(
            self.start_row, self.start_col,
            self.max_steps,
            self.config.enable_backtracking,
            self.config.max_backtracks
        )
        
        # Populate
        if path_length > 0:
            ant.path = [tuple(pos) for pos in path_data]
            ant.current_row, ant.current_col = int(current_pos[0]), int(current_pos[1])
        
        if ant_idx is not None:
            ant.total_distance = distance
            ant.total_climb = climb
        else:
            ant.total_distance = distance
            ant.total_climb = climb if ant_idx is not None else 0.0
        ant.reached_goal = reached_goal
        ant.is_alive = not reached_goal
        ant.tabu = set(ant.path)
        
        return ant
    
    def _reconstruct_ant_objects(self) -> List[Ant]:
        """
        Reconstruct Ant objects from GPU arrays for compatibility
        
        Returns:
            List of Ant objects with populated paths and metrics
        """
        # Transfer relevant data from GPU to CPU
        path_history_cpu = cp.asnumpy(self.path_history)
        path_lengths_cpu = cp.asnumpy(self.path_lengths)
        distances_cpu = cp.asnumpy(self.distances)
        climbs_cpu = cp.asnumpy(self.climbs)
        reached_goal_cpu = cp.asnumpy(self.reached_goal)
        current_positions_cpu = cp.asnumpy(self.current_positions)
        
        ants = []
        
        for i in range(self.num_ants):
            path_length = path_lengths_cpu[i]
            
            # Create Ant object
            ant = Ant(
                self.start_row, self.start_col,
                self.max_steps,
                self.config.enable_backtracking,
                self.config.max_backtracks
            )
            
            # Populate path
            if path_length > 0:
                ant.path = [tuple(pos) for pos in path_history_cpu[i, :path_length]]
                ant.current_row, ant.current_col = current_positions_cpu[i]
            
            # Populate metrics
            ant.total_distance = float(distances_cpu[i])
            ant.total_climb = float(climbs_cpu[i])
            ant.reached_goal = bool(reached_goal_cpu[i])
            ant.is_alive = not reached_goal_cpu[i]
            
            # Reconstruct tabu set
            ant.tabu = set(ant.path)
            
            ants.append(ant)
        
        return ants
    
    def update_pheromones_mmas_vectorized(self, rho: float):
        """
        GPU-accelerated MMAS pheromone update - FULLY VECTORIZED
        Fixes:
        1. Uses persistent buffer for global best (fixing the reset bug).
        2. Updates quality calculation to match Grade-Aware logic.
        """
        if not self.use_gpu:
            # Fall back to CPU implementation (reconstruct ants)
            ants = self._reconstruct_ant_objects()
            return super().update_pheromones_mmas(ants, rho)

        # 1. Evaporation on GPU (vectorized)
        self.gpu_pheromones *= (1.0 - rho)

        # 2. Find successful ants (on GPU)
        successful_mask = self.reached_goal  # [num_ants] boolean
        num_successful = int(cp.sum(successful_mask))

        # 3. Check for new global best
        if num_successful > 0:
            successful_indices = cp.where(successful_mask)[0]
            successful_distances = self.distances[successful_indices]
            successful_climbs = self.climbs[successful_indices]

            # --- NEW QUALITY LOGIC (Matches updated Ant.py) ---
            
            # A. Efficiency Score (Linear, was quadratic)
            # efficiency = direct / actual
            efficiency = self.direct_distance / cp.maximum(successful_distances, 1.0)
            
            # B. Grade Score (Threshold-based)
            avg_grades = successful_climbs / cp.maximum(successful_distances, 1.0)
            limit = self.constraints.max_average_climb_grade
            
            # Vectorized branching: 
            # If grade > limit: Score = 0.001
            # Else: Score = 1.0 + (limit - grade) * 10.0
            grade_score = cp.where(
                avg_grades > limit,
                0.001,
                1.0 + (limit - avg_grades) * 10.0
            )

            # Combined Quality
            qualities = efficiency * grade_score

            # --- END NEW LOGIC ---

            # Find iteration best
            best_local_idx = int(cp.argmax(qualities))
            best_ant_idx = int(successful_indices[best_local_idx])
            best_quality = float(qualities[best_local_idx])
            best_distance = float(successful_distances[best_local_idx])

            # Update global best tracking
            if best_quality > self.best_quality:
                self.best_quality = best_quality
                self.best_ant_distance = best_distance
                # We do NOT save best_ant_idx here anymore, it's unsafe.
                
                # --- CRITICAL FIX: Save Path to Persistent Buffer ---
                path_len = int(self.path_lengths[best_ant_idx])
                self.global_best_path_len = path_len
                # Copy the path data from the volatile history to persistent storage
                self.global_best_path[:path_len] = self.path_history[best_ant_idx, :path_len]

        # 4. Deposit on Global Best (Elite Strategy)
        # Only deposit if we have found at least one solution ever
        if self.best_quality > 0:
            deposit_distance = self.best_ant_distance
            
            # Calculate deposit amount
            deposit_amount = self.config.q_constant / deposit_distance
            
            # Use the PERSISTENT buffer, not the volatile path_history
            path_len = self.global_best_path_len
            best_path = self.global_best_path[:path_len]  # [path_len, 2] on GPU
            
            # Vectorized pheromone deposit
            path_rows = best_path[:, 0]
            path_cols = best_path[:, 1]
            
            # Use cp.add.at for atomic accumulation
            cp.add.at(self.gpu_pheromones, (path_rows, path_cols), deposit_amount)

        # 5. Apply bounds (GPU vectorized)
        self.gpu_pheromones = cp.clip(self.gpu_pheromones,
                                     self.gpu_tau_min,
                                     self.gpu_tau_max)    
    def update_pheromones_mmas_gpu(self, ants: List[Ant], rho: float):
        """
        GPU-accelerated MMAS pheromone update
        
        Performs evaporation and bounds clipping on GPU for better performance.
        Deposit is done on CPU since it's sparse (single path).
        
        Args:
            ants: List of ants from current iteration
            rho: Evaporation rate
        """
        if not self.use_gpu:
            # Fall back to CPU implementation
            return super().update_pheromones_mmas(ants, rho)
        
        # 1. Evaporation on GPU (vectorized)
        self.gpu_pheromones *= (1.0 - rho)
        
        # 2. Find successful ants (CPU)
        successful_ants = [ant for ant in ants if ant.reached_goal]
        
        if not successful_ants:
            # Apply bounds and return
            self.gpu_pheromones = cp.clip(self.gpu_pheromones, 
                                         self.gpu_tau_min, 
                                         self.gpu_tau_max)
            return
        
        # 3. Select elite ant (CPU)
        qualities = [
            ant.get_path_quality(self.direct_distance, 
                               self.constraints.max_detour_factor)
            for ant in successful_ants
        ]
        
        best_idx = np.argmax(qualities)
        iteration_best_ant = successful_ants[best_idx]
        iteration_best_quality = qualities[best_idx]
        
        # Update global best if better
        if iteration_best_quality > self.best_quality:
            self.best_ant = iteration_best_ant
            self.best_quality = iteration_best_quality
        
        # 4. Use global best for deposit (elite strategy)
        deposit_ant = self.best_ant if self.best_ant else iteration_best_ant
        
        # 5. Calculate deposit amount
        deposit_amount = self.config.q_constant / deposit_ant.total_distance
        
        # 6. Deposit pheromones (transfer path to GPU)
        path_array = np.array(deposit_ant.path, dtype=np.int32)
        
        # Transfer deposit locations to GPU and apply
        pheromone_updates = cp.zeros_like(self.gpu_pheromones)
        for row, col in path_array:
            pheromone_updates[row, col] += deposit_amount
        
        self.gpu_pheromones += pheromone_updates
        
        # 7. Apply bounds (GPU vectorized)
        self.gpu_pheromones = cp.clip(self.gpu_pheromones, 
                                     self.gpu_tau_min, 
                                     self.gpu_tau_max)
    
    def solve(self, verbose: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Run vectorized GPU-accelerated ACO optimization
        
        Args:
            verbose: Whether to print progress
        
        Returns:
            Tuple of (pheromone_matrix, info_dict)
        """
        start_time = time.time()
        
        if verbose:
            print(f"\nStarting Vectorized GPU-ACO optimization...")
            print(f"  Iterations: {self.config.iterations}")
            print(f"  Ants per iteration: {self.config.num_ants}")
            print(f"  DPA enabled: {self.config.enable_dpa}")
            print(f"  Vectorized processing: ALL ants in parallel")
        
        for iteration in range(self.config.iterations):
            # Run iteration with vectorized processing
            # NO Ant object reconstruction here - stays on GPU!
            self.run_single_iteration_vectorized_inplace(iteration)
            
            # Calculate diversity metrics ON GPU
            successful_mask = self.reached_goal
            num_successful = int(cp.sum(successful_mask))
            
            diversity_ratio = 0.15  # Default
            if num_successful > 1:
                successful_distances = self.distances[successful_mask]
                mean_dist = float(cp.mean(successful_distances))
                std_dist = float(cp.std(successful_distances))
                diversity_ratio = std_dist / mean_dist if mean_dist > 0 else 0.15
            
            # Update pheromones using fully vectorized GPU method
            alpha, beta, rho = self.adapt_parameters(iteration, diversity_ratio)
            self.update_pheromones_mmas_vectorized(rho)
            
            # Track statistics - directly from GPU arrays
            success_rate = num_successful / self.num_ants
            
            stat = {
                'iteration': iteration,
                'success_rate': success_rate,
                'successful_ants': num_successful,
                'best_quality': self.best_quality,
                'alpha': alpha,
                'beta': beta,
                'rho': rho,
                'diversity_ratio': diversity_ratio
            }
            
            if num_successful > 0:
                successful_distances = self.distances[successful_mask]
                successful_climbs = self.climbs[successful_mask]
                stat['avg_distance'] = float(cp.mean(successful_distances))
                stat['min_distance'] = float(cp.min(successful_distances))
                stat['avg_climb'] = float(cp.mean(successful_climbs))
            
            self.iteration_stats.append(stat)
            
            # Log detailed metrics to file (every 5th iteration)
            # ONLY reconstruct ants when actually logging to minimize CPU-GPU transfers
            if self.logger and (iteration % 5 == 0 or iteration == self.config.iterations - 1):
                # Reconstruct Ant objects ONLY for logging
                ants = self._reconstruct_ant_objects()
                
                # Transfer pheromone matrix from GPU for logging
                if self.use_gpu:
                    pheromone_matrix_cpu = cp.asnumpy(self.gpu_pheromones)
                else:
                    pheromone_matrix_cpu = self.environment.pheromone_matrix
                
                # Reconstruct best ant for logging (use persistent buffer, no index needed)
                best_ant = self._reconstruct_single_ant() if self.global_best_path_len > 0 else None
                
                self.logger.log_iteration(
                    iteration=iteration,
                    ants=ants,
                    pheromone_matrix=pheromone_matrix_cpu,
                    dem_matrix=self.environment.dem_matrix,
                    alpha=alpha,
                    beta=beta,
                    rho=rho,
                    best_ant=best_ant,
                    best_quality=self.best_quality,
                    direct_distance=self.direct_distance,
                    diversity_ratio=diversity_ratio,
                    additional_metrics={'gpu_used': self.use_gpu, 'vectorized': True}
                )
            
            # Print progress
            if verbose and (iteration % 10 == 0 or iteration == self.config.iterations - 1):
                print(f"  Iteration {iteration:3d}: Success={success_rate:5.1%}, "
                      f"Best Quality={self.best_quality:.3f}, "
                      f"α={alpha:.2f}, β={beta:.2f}, ρ={rho:.2f}, λ={diversity_ratio:.3f}")
        
        # Transfer results back from GPU
        self._transfer_from_gpu()
        
        # Calculate total time
        total_time = time.time() - start_time
        
        # Reconstruct ONLY the best ant for final output (from persistent buffer)
        best_ant = self._reconstruct_single_ant() if self.global_best_path_len > 0 else None
        self.best_ant = best_ant  # Store for compatibility
        
        # Prepare info dictionary
        info = {
            'best_quality': self.best_quality,
            'best_path': best_ant.path if best_ant else [],
            'best_path_length': len(best_ant.path) if best_ant else 0,
            'best_distance': best_ant.total_distance if best_ant else 0,
            'best_climb': best_ant.total_climb if best_ant else 0,
            'direct_distance': self.direct_distance,
            'iteration_stats': self.iteration_stats,
            'iterations': self.config.iterations,
            'solution_archive': getattr(self, 'solution_archive', []),
            'gpu_used': self.use_gpu,
            'vectorized': True,
            'total_time': total_time
        }
        
        # Log summary
        if self.logger:
            self.logger.log_summary(
                total_iterations=self.config.iterations,
                final_best_quality=self.best_quality,
                final_best_distance=self.best_ant.total_distance if self.best_ant else 0,
                total_time=total_time,
                success=self.best_ant is not None,
                additional_info={
                    'gpu_used': self.use_gpu,
                    'vectorized': True,
                    'config': {
                        'num_ants': self.config.num_ants,
                        'enable_dpa': self.config.enable_dpa,
                        'enable_backtracking': self.config.enable_backtracking
                    }
                }
            )
        
        if verbose:
            print(f"\nOptimization complete!")
            if self.best_ant:
                print(f"  Best route: {len(self.best_ant.path)} nodes")
                print(f"  Distance: {self.best_ant.total_distance:.1f}m ({self.best_ant.total_distance/1000:.2f}km)")
                print(f"  Climb: {self.best_ant.total_climb:.1f}m")
                print(f"  Quality: {self.best_quality:.3f}")
                print(f"  Total time: {total_time:.1f}s")
            else:
                print(f"  No solution found!")
                print(f"  Total time: {total_time:.1f}s")
        
        return self.environment.pheromone_matrix, info


# Maintain backward compatibility - use VectorizedGPUACOSolver as default
GPUACOSolver = VectorizedGPUACOSolver
