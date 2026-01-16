"""
Ant Class - Vectorized Agent
============================

IMPORTANT: This class is now primarily used for RESULT RECONSTRUCTION and FALLBACK EXECUTION.

The main execution engine uses Numba JIT-compiled code in numba_solver.py for performance.
This Ant class serves two critical purposes:
1. Result Reconstruction: Creating Ant objects from Numba-generated arrays for logging/GPX export
2. Fallback Mode: Python-based execution when Numba is unavailable or disabled

⚠️  WARNING TO DEVELOPERS ⚠️
Any logic changes made to this Ant class MUST be manually replicated in numba_solver.py
to ensure the Numba engine behaves identically to the Python fallback.
The two implementations must remain synchronized!

============================

Implements the Ant class from ACO_update.md Section 3.
Lightweight agents with vectorized transition logic and backtracking.
"""

import numpy as np
from typing import Optional, Tuple, List


class Ant:
    """
    Lightweight ant agent with vectorized transition logic
    
    As specified in ACO_update.md Section 3:
    - Vectorized probability calculations using NumPy
    - Tabu list for visited nodes
    - Backtracking for deadlock handling
    - Path memory for pheromone deposit
    
    Attributes:
        current_row, current_col: Current position
        path: List of (row, col) tuples for pheromone deposit
        tabu: Set of visited coordinates
        total_distance: Total distance traveled (meters)
        total_climb: Total elevation gained (meters)
        is_alive: Whether ant is still searching
        reached_goal: Whether ant found the goal
    """
    
    def __init__(self, start_row: int, start_col: int, 
                 max_steps: int = 1000,
                 enable_backtracking: bool = True,
                 max_backtracks: int = 5):
        """
        Initialize ant at starting position
        
        Args:
            start_row, start_col: Starting coordinates
            max_steps: Maximum path length
            enable_backtracking: Enable backtracking for deadlocks
            max_backtracks: Maximum number of backtracks
        """
        self.start_row = start_row
        self.start_col = start_col
        self.current_row = start_row
        self.current_col = start_col
        
        # Path memory for pheromone deposit
        self.path: List[Tuple[int, int]] = [(start_row, start_col)]
        
        # Tabu list (visited coordinates) - use set for O(1) lookup
        self.tabu: set = {(start_row, start_col)}
        
        # Stats
        self.total_distance = 0.0
        self.total_climb = 0.0
        self.is_alive = True
        self.reached_goal = False
        
        # Limits
        self.max_steps = max_steps
        self.enable_backtracking = enable_backtracking
        self.backtrack_count = 0
        self.max_backtracks = max_backtracks
    
    def select_next_node(self, environment, alpha: float, beta: float) -> Optional[Tuple[int, int]]:
        """
        Vectorized selection of next node using ACO probability
        
        As per ACO_update.md Section 3:
        1. Fetch slices: Get pheromone_values (8,) and heuristic_values (8,)
        2. Vectorized Score: scores = (pheromones ** alpha) * (heuristics ** beta)
        3. Masking: Set scores[indices_in_tabu_list] = 0
        4. Deadlock Check: If np.sum(scores) == 0, initiate backtracking
        5. Selection: np.random.choice(neighbors, p=scores/sum)
        
        Args:
            environment: Environment object
            alpha: Pheromone importance
            beta: Heuristic importance
        
        Returns:
            (row, col) of next node, or None if stuck and can't backtrack
        """
        # Step 1: Fetch slices (vectorized)
        pheromone_values, heuristic_values = environment.get_neighbor_data(
            self.current_row, self.current_col
        )
        
        # CRITICAL FIX: Convert heuristics to float32 to prevent underflow
        # When stored as float16, values like 0.0006^2.5 underflow to 0
        heuristic_values = heuristic_values.astype(np.float32)
        
        # Step 2: Vectorized Score calculation
        scores = (pheromone_values ** alpha) * (heuristic_values ** beta)
        
        # Step 3: Masking - vectorized version (Phase 2.2)
        # Pre-calculate all 8 neighbor coordinates
        neighbor_coords = []
        for i in range(8):
            dr, dc = environment.neighbor_offsets[i]
            nr, nc = self.current_row + dr, self.current_col + dc
            neighbor_coords.append((nr, nc))
        
        # Create boolean mask for tabu nodes (vectorized check)
        is_tabu = np.array([coord in self.tabu for coord in neighbor_coords], dtype=bool)
        
        # Apply mask: set scores for tabu nodes to 0
        scores[is_tabu] = 0.0
        
        # Step 4: Deadlock Check
        total_score = np.sum(scores)
        if total_score == 0:
            # Trap detected - signal to solver for negative pheromone update
            trap_signal = ('TRAP', self.current_row, self.current_col)
            
            # Initiate backtracking as per ACO_update.md
            if self.enable_backtracking and self.backtrack_count < self.max_backtracks:
                next_node = self._backtrack(environment, alpha, beta)
                # Return both trap signal and next node (if backtracking succeeded)
                if next_node is None:
                    return trap_signal  # Failed to backtrack, return trap signal
                # Store trap info for solver
                if not hasattr(self, 'trapped_locations'):
                    self.trapped_locations = []
                self.trapped_locations.append(trap_signal)
                return next_node
            else:
                return trap_signal  # Ant dies, signal the trap location
        
        # Step 5: Selection using roulette wheel
        probabilities = scores / total_score
        selected_idx = np.random.choice(8, p=probabilities)
        
        # Get neighbor coordinates
        dr, dc = environment.neighbor_offsets[selected_idx]
        next_row = self.current_row + dr
        next_col = self.current_col + dc
        
        return (next_row, next_col)
    
    def _backtrack(self, environment, alpha: float, beta: float) -> Optional[Tuple[int, int]]:
        """
        Deadlock Handling (Backtracking) as per ACO_update.md Section 3
        
        Action:
        - Calculate and undo metrics for the segment being removed
        - Pop the current node from path_memory
        - Keep node in tabu to prevent immediate re-entry (FIXED)
        - Step back to previous position
        - Try again (recursive call)
        
        Args:
            environment: Environment object
            alpha: Pheromone importance
            beta: Heuristic importance
        
        Returns:
            Next node or None
        """
        if len(self.path) <= 1:
            return None  # Can't backtrack from start
        
        # METRIC CORRECTION: Undo the segment we're about to remove
        current_row = self.current_row
        current_col = self.current_col
        prev_row, prev_col = self.path[-2]  # Get previous position (before current)
        
        # Calculate distance of segment being removed
        dr = current_row - prev_row
        dc = current_col - prev_col
        is_diagonal = (dr != 0 and dc != 0)
        seg_dist = environment.resolution * (1.414 if is_diagonal else 1.0)
        
        # Calculate elevation change of segment being removed
        current_elev = environment.dem_matrix[current_row, current_col]
        prev_elev = environment.dem_matrix[prev_row, prev_col]
        elev_diff = current_elev - prev_elev
        
        # Subtract metrics (undo the bad segment)
        self.total_distance -= seg_dist
        if elev_diff > 0:
            self.total_climb -= elev_diff
        
        # REMOVED: self.tabu.discard - trapped node stays in tabu to prevent re-entry
        
        # Pop current position from path
        self.path.pop()
        
        # Step back to previous position
        self.current_row = prev_row
        self.current_col = prev_col
        
        # Increment backtrack counter
        self.backtrack_count += 1
        
        # Try selecting from previous position (recursive)
        return self.select_next_node(environment, alpha, beta)
    
    def move_to(self, row: int, col: int, environment):
        """
        Move ant to new position and update statistics
        
        Args:
            row, col: New position
            environment: Environment for elevation data
        """
        # Calculate distance
        dr = row - self.current_row
        dc = col - self.current_col
        is_diagonal = (dr != 0 and dc != 0)
        seg_dist = environment.resolution * (1.414 if is_diagonal else 1.0)
        
        # Calculate elevation change
        current_elev = environment.dem_matrix[self.current_row, self.current_col]
        new_elev = environment.dem_matrix[row, col]
        elev_diff = new_elev - current_elev
        
        # Update statistics
        self.total_distance += seg_dist
        if elev_diff > 0:
            self.total_climb += elev_diff
        
        # Update position
        self.current_row = row
        self.current_col = col
        self.path.append((row, col))
        self.tabu.add((row, col))
        
        # Check step limit
        if len(self.path) >= self.max_steps:
            self.is_alive = False
    
    def check_goal(self, goal_row: int, goal_col: int, tolerance: int = 3) -> bool:
        """
        Check if ant has reached the goal
        
        Args:
            goal_row, goal_col: Goal coordinates
            tolerance: Distance tolerance in pixels
        
        Returns:
            True if within tolerance of goal
        """
        dist = np.sqrt((self.current_row - goal_row)**2 + 
                      (self.current_col - goal_col)**2)
        
        if dist <= tolerance:
            self.reached_goal = True
            self.is_alive = False
            return True
        
        return False
    
    def get_path_quality(self, direct_distance: float, 
                         max_detour_factor: float = 3.0,
                         max_average_climb_grade: float = 0.15) -> float:
        """
        Calculate path quality score for pheromone deposit.
        
        Improvements:
        - Removed quadratic penalty on efficiency (allows longer, flatter routes).
        - Added explicit grade-aware scoring (punishes steepness, rewards flatness).
        
        Args:
            direct_distance: Direct distance from start to goal
            max_detour_factor: Maximum allowed detour (default 3.0)
            max_average_climb_grade: Maximum allowed average grade (default 0.15)
        
        Returns:
            Quality score (higher = better, 0 if failed)
        """
        if not self.reached_goal:
            return 0.0
        
        # Check detour limit
        if self.total_distance > direct_distance * max_detour_factor:
            return 0.0
        
        # 1. Efficiency Score (Linear)
        # We removed the ** 2 penalty. A route that is 5x longer will now
        # have an efficiency of 0.2 (instead of 0.04), giving it a fighting chance
        # if the grade is significantly better.
        efficiency = direct_distance / max(self.total_distance, 1.0)
        
        # 2. Grade Score (Threshold-based)
        avg_grade = self.total_climb / max(self.total_distance, 1.0)
        
        grade_score = 1.0
        if avg_grade > max_average_climb_grade:
            # Severe penalty: If the route exceeds the grade limit, 
            # it is practically worthless regardless of efficiency.
            grade_score = 0.001
        else:
            # Reward flatness: If the route is well within the grade limits,
            # give it a significant bonus.
            # Example: If limit is 0.15 and route is 0.05, bonus is (0.10 * 10) = +1.0
            grade_score = 1.0 + (max_average_climb_grade - avg_grade) * 10.0
        
        # Combined quality
        quality = efficiency * grade_score
        
        return quality