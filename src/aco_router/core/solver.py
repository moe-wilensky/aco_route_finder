import numpy as np
import heapq
import logging
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from .environment import Environment
from .ant import Ant
from .config import ACOConfig, RouteConstraints
from .iteration_logger import IterationLogger

# Try to import Numba solver
try:
    from .numba_solver import run_ants_numba
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

logger = logging.getLogger(__name__)

class ACOSolver:
    """
    ACO Solver with Dynamic Parameter Adaptation and Max-Min Ant System.
    Uses Numba for high-performance parallel ant simulation.
    """

    def __init__(self, environment: Environment, 
                 config: ACOConfig,
                 constraints: RouteConstraints,
                 start_row: int, start_col: int,
                 end_row: int, end_col: int,
                 output_dir: Optional[Path] = None,
                 run_name: Optional[str] = None):
        self.environment = environment
        self.config = config
        self.constraints = constraints
        self.start_row = start_row
        self.start_col = start_col
        self.end_row = end_row
        self.end_col = end_col
        
        self.logger = None
        if output_dir is not None:
            self.logger = IterationLogger(output_dir, run_name)
        
        # Determine execution engine
        self.use_numba = config.use_numba and NUMBA_AVAILABLE
        if config.use_numba and not NUMBA_AVAILABLE:
            logger.warning("Numba requested but not available. Using Python fallback.")
        
        self.direct_distance = np.sqrt(
            (end_row - start_row)**2 + (end_col - start_col)**2
        ) * environment.resolution
        
        direct_steps = int(np.sqrt((end_row - start_row)**2 + (end_col - start_col)**2))
        self.max_steps = max(direct_steps * 10, 1000)
        
        self.best_ant: Optional[Ant] = None
        self.best_quality = 0.0
        self.iteration_stats: List[Dict] = []
        self.solution_archive: List[Tuple[float, List[Tuple[int, int]]]] = []
        self.max_archive_size = 100

        logger.info(f"\nACOSolver initialized:")
        logger.info(f"  Start: ({start_row}, {start_col})")
        logger.info(f"  End: ({end_row}, {end_col})")
        logger.info(f"  Direct distance: {self.direct_distance:.1f}m")
        logger.info(f"  Max steps per ant: {self.max_steps}")

    def adapt_parameters(self, iteration: int, diversity_ratio: float = 0.15) -> Tuple[float, float, float]:
        if not self.config.enable_dpa:
            return self.config.alpha, self.config.beta, self.config.rho

        max_iter = self.config.iterations
        progress = iteration / max_iter

        if progress < self.config.exploration_phase_end:
            alpha = self.config.exploration_alpha
            beta = self.config.exploration_beta
            rho = self.config.exploration_rho
        elif progress > self.config.exploitation_phase_start:
            alpha = self.config.exploitation_alpha
            beta = self.config.exploitation_beta
            rho = self.config.exploitation_rho
        else:
            alpha = self.config.alpha
            beta = self.config.beta
            rho = self.config.rho

        if diversity_ratio < 0.05 and progress < 0.8:
            alpha = max(alpha * 0.7, 0.3)
            rho = min(rho * 1.5, 0.7)
            logger.debug(f"  Stagnation (λ={diversity_ratio:.3f}), boosting exploration")
        elif diversity_ratio > 0.45 and progress > 0.5:
            alpha = min(alpha * 1.1, 53.5)
            # rho = max(rho * 0.7, 0.05)
            logger.debug(f"  High diversity (λ={diversity_ratio:.3f}), forcing exploitation")

        return alpha, beta, rho

    def run_single_iteration(self, iteration: int) -> Tuple[List[Ant], float]:
        """
        Run one iteration - dispatches to Numba or Python implementation.
        """
        prev_diversity = self.iteration_stats[-1]['diversity_ratio'] if self.iteration_stats else 0.15
        alpha, beta, rho = self.adapt_parameters(iteration, prev_diversity)
        
        # Dispatch to appropriate engine
        if self.use_numba:
            return self._run_iteration_numba(alpha, beta, rho)
        else:
            return self._run_iteration_python(alpha, beta, rho)

    def _run_iteration_numba(self, alpha: float, beta: float, rho: float) -> Tuple[List[Ant], float]:
        """
        Run one iteration using Numba-accelerated parallel processing.
        """
        # Call Numba Kernel
        paths_array, path_lens, metrics, trap_map = run_ants_numba(
            num_ants=int(self.config.num_ants),
            start_row=int(self.start_row),
            start_col=int(self.start_col),
            end_row=int(self.end_row),
            end_col=int(self.end_col),
            max_steps=int(self.max_steps),
            alpha=float(alpha),
            beta=float(beta),
            dem_matrix=self.environment.dem_matrix,
            pheromone_matrix=self.environment.pheromone_matrix,
            heuristic_matrix=self.environment.heuristic_matrix,
            neighbor_offsets=self.environment.neighbor_offsets,
            resolution=self.environment.resolution,
            enable_backtracking=self.config.enable_backtracking,
            max_backtracks=int(self.config.max_backtracks)
        )

        # Apply Trap Penalties
        if np.any(trap_map > 0):
            mask = trap_map > 0
            self.environment.pheromone_matrix[mask] *= 0.9

        # Reconstruct Ant Objects
        ants = []
        for i in range(self.config.num_ants):
            length = path_lens[i]
            reached_goal = bool(metrics[i, 2])
            
            if length <= 1:
                continue

            ant = Ant(self.start_row, self.start_col, self.max_steps)
            path_view = paths_array[i, :length, :]
            ant.path = [tuple(x) for x in path_view]
            
            ant.total_distance = float(metrics[i, 0])
            ant.total_climb = float(metrics[i, 1])
            ant.reached_goal = reached_goal
            ant.is_alive = not reached_goal
            ant.tabu = set(ant.path)
            
            if length > 0:
                ant.current_row, ant.current_col = ant.path[-1]
            
            ants.append(ant)

        # Calculate Diversity
        successful_ants = [ant for ant in ants if ant.reached_goal]
        diversity_ratio = 0.15
        
        if len(successful_ants) > 1:
            distances = np.array([ant.total_distance for ant in successful_ants])
            mean_dist = np.mean(distances)
            std_dist = np.std(distances)
            diversity_ratio = std_dist / mean_dist if mean_dist > 0 else 0.15

        return ants, diversity_ratio

    def _run_iteration_python(self, alpha: float, beta: float, rho: float) -> Tuple[List[Ant], float]:
        """
        Run one iteration using Python fallback (debuggable mode).
        """
        ants = []
        
        # Create and run ants sequentially
        for _ in range(self.config.num_ants):
            ant = Ant(
                self.start_row, self.start_col,
                max_steps=self.max_steps,
                enable_backtracking=self.config.enable_backtracking,
                max_backtracks=self.config.max_backtracks
            )
            
            # Run ant until it reaches goal or dies
            while ant.is_alive:
                next_node = ant.select_next_node(self.environment, alpha, beta)
                
                # Handle trap signal
                if isinstance(next_node, tuple) and len(next_node) == 3 and next_node[0] == 'TRAP':
                    # Apply trap penalty
                    trap_row, trap_col = next_node[1], next_node[2]
                    self.environment.pheromone_matrix[trap_row, trap_col] *= 0.9
                    ant.is_alive = False
                    break
                
                if next_node is None:
                    ant.is_alive = False
                    break
                
                next_row, next_col = next_node
                ant.move_to(next_row, next_col, self.environment)
                
                # Check if goal reached
                if ant.check_goal(self.end_row, self.end_col):
                    break
            
            ants.append(ant)
        
        # Calculate diversity
        successful_ants = [ant for ant in ants if ant.reached_goal]
        diversity_ratio = 0.15
        
        if len(successful_ants) > 1:
            distances = np.array([ant.total_distance for ant in successful_ants])
            mean_dist = np.mean(distances)
            std_dist = np.std(distances)
            diversity_ratio = std_dist / mean_dist if mean_dist > 0 else 0.15
        
        return ants, diversity_ratio

    def update_pheromones_mmas(self, ants: List[Ant], rho: float):
        self.environment.update_pheromones(rho)
        
        successful_ants = [ant for ant in ants if ant.reached_goal]
        if not successful_ants:
            return
        
        qualities = [
        ant.get_path_quality(
                self.direct_distance, 
                self.constraints.max_detour_factor,
                self.constraints.max_average_climb_grade  # <--- Add this argument
            )
            for ant in successful_ants
        ]
        
        best_idx = np.argmax(qualities)
        iteration_best_ant = successful_ants[best_idx]
        iteration_best_quality = qualities[best_idx]
        
        if iteration_best_quality > self.best_quality:
            self.best_ant = iteration_best_ant
            self.best_quality = iteration_best_quality
        
        # Archive Solutions
        for ant in successful_ants:
            cost = ant.total_distance
            path = ant.path.copy()
            if len(self.solution_archive) < self.max_archive_size:
                heapq.heappush(self.solution_archive, (-cost, path))
            else:
                worst_cost = -self.solution_archive[0][0]
                if cost < worst_cost:
                    heapq.heapreplace(self.solution_archive, (-cost, path))
        
        deposit_ant = self.best_ant if self.best_ant is not None else iteration_best_ant
        path_cost = deposit_ant.total_distance
        deposit_amount = self.config.q_constant / max(path_cost, 1.0)
        
        self.environment.deposit_pheromone(deposit_ant.path, deposit_amount)
        self.environment.clamp_pheromones(self.config.tau_min, self.config.tau_max)

    def solve(self, verbose: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
        start_time = time.time()
        
        if verbose:
            logger.info(f"\nStarting ACO optimization ({self.config.iterations} iterations)...")
            engine_name = "Numba (JIT-compiled)" if self.use_numba else "Python (fallback)"
            logger.info(f"  Execution Engine: {engine_name}")
        
        for iteration in range(self.config.iterations):
            ants, diversity_ratio = self.run_single_iteration(iteration)
            successful = sum(1 for ant in ants if ant.reached_goal)
            
            alpha, beta, rho = self.adapt_parameters(iteration, diversity_ratio)
            self.update_pheromones_mmas(ants, rho)
            
            if successful > 0:
                avg_distance = np.mean([ant.total_distance for ant in ants if ant.reached_goal])
                avg_climb = np.mean([ant.total_climb for ant in ants if ant.reached_goal])
            else:
                avg_distance = 0
                avg_climb = 0
            
            self.iteration_stats.append({
                'iteration': iteration,
                'successful_ants': successful,
                'success_rate': successful / self.config.num_ants,
                'alpha': alpha, 'beta': beta, 'rho': rho,
                'diversity_ratio': diversity_ratio,
                'avg_distance': avg_distance,
                'avg_climb': avg_climb,
                'best_quality': self.best_quality
            })
            
            if self.logger and (iteration % 5 == 0 or iteration == self.config.iterations - 1):
                # Log every 5th iteration or final iteration
                # Detailed stats only every 50 iterations to avoid expensive peak grade calculations
                is_detailed = (iteration % 50 == 0) or (iteration == self.config.iterations - 1)
                
                self.logger.log_iteration(
                    iteration=iteration, ants=ants,
                    pheromone_matrix=self.environment.pheromone_matrix,
                    dem_matrix=self.environment.dem_matrix,
                    alpha=alpha, beta=beta, rho=rho,
                    best_ant=self.best_ant,
                    best_quality=self.best_quality,
                    direct_distance=self.direct_distance,
                    diversity_ratio=diversity_ratio,
                    detailed=is_detailed
                )
            
            if verbose and (iteration % 10 == 0 or iteration < 5):
                logger.info(f"  Iteration {iteration}: {successful}/{self.config.num_ants} "
                      f"ants (α={alpha:.1f}, β={beta:.1f}, λ={diversity_ratio:.3f})")
        
        total_time = time.time() - start_time
        
        info = {
            'iterations': self.config.iterations,
            'best_quality': self.best_quality,
            'best_path': self.best_ant.path if self.best_ant else [],
            'best_distance': self.best_ant.total_distance if self.best_ant else 0,
            'best_climb': self.best_ant.total_climb if self.best_ant else 0,
            'iteration_stats': self.iteration_stats,
            'solution_archive': self.solution_archive,
            'total_time': total_time
        }
        
        if self.logger:
            self.logger.log_summary(
                total_iterations=self.config.iterations,
                final_best_quality=self.best_quality,
                final_best_distance=self.best_ant.total_distance if self.best_ant else 0,
                total_time=total_time,
                success=self.best_ant is not None,
                additional_info={'engine': 'numba' if self.use_numba else 'python'}
            )
            
        if verbose:
            logger.info(f"\n{'='*70}\nOPTIMIZATION COMPLETE\n{'='*70}")
            if self.best_ant:
                logger.info(f"  Best Dist: {self.best_ant.total_distance:.1f}m")
                logger.info(f"  Time: {total_time:.1f}s")
            else:
                logger.info("  No solution found.")
                
        return self.environment.pheromone_matrix, info