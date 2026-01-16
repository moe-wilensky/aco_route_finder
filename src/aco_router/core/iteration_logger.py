"""
Iteration Logger for ACO Route Finder
======================================

Provides detailed logging of route optimization metrics to help understand
why runs succeed or fail and how to address optimization issues.

Logs are saved in JSON lines format for easy analysis.
"""

import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
from .ant import Ant


class IterationLogger:
    """
    Logs detailed metrics for each ACO iteration to track optimization progress
    and diagnose issues.
    """
    
    def __init__(self, output_dir: Path, run_name: Optional[str] = None):
        """
        Initialize iteration logger
        
        Args:
            output_dir: Directory where log files will be saved
            run_name: Optional name for this run (defaults to timestamp)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate run name if not provided
        if run_name is None:
            run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.run_name = run_name
        self.log_file = self.output_dir / f"{run_name}_iterations.jsonl"
        
        # Initialize log file
        with open(self.log_file, 'w') as f:
            # Write header with metadata
            header = {
                'type': 'header',
                'run_name': run_name,
                'start_time': datetime.now().isoformat(),
                'log_version': '1.0'
            }
            f.write(json.dumps(header) + '\n')
        
        print(f"  Iteration log: {self.log_file}")
    
    def log_iteration(self, 
                     iteration: int,
                     ants: List[Ant],
                     pheromone_matrix: np.ndarray,
                     dem_matrix: np.ndarray,
                     alpha: float,
                     beta: float,
                     rho: float,
                     best_ant: Optional[Ant],
                     best_quality: float,
                     direct_distance: float,
                     diversity_ratio: float = 0.0,
                     additional_metrics: Optional[Dict[str, Any]] = None,
                     detailed: bool = False):
        """
        Log comprehensive metrics for a single iteration
        
        Args:
            iteration: Current iteration number
            ants: List of all ants from this iteration
            pheromone_matrix: Current pheromone matrix
            dem_matrix: DEM elevation matrix
            alpha: Current alpha parameter
            beta: Current beta parameter
            rho: Current rho parameter
            best_ant: Current best ant (global or iteration)
            best_quality: Current best quality score
            direct_distance: Direct distance between start and end
            diversity_ratio: Route diversity metric (std/mean)
            additional_metrics: Optional dictionary of additional metrics to log
            detailed: If True, calculate expensive route metrics (peak grade, etc.).
                     If False, skip expensive Python loops for better performance.
        """
        # Categorize ants
        successful_ants = [ant for ant in ants if ant.reached_goal]
        stuck_ants = [ant for ant in ants if not ant.is_alive and not ant.reached_goal]
        timeout_ants = [ant for ant in ants if ant.is_alive and not ant.reached_goal]
        
        # Calculate distance metrics for successful ants
        distances = []
        if successful_ants:
            distances = np.array([ant.total_distance for ant in successful_ants])
        
        # Calculate pheromone statistics
        pheromone_stats = self._calculate_pheromone_stats(pheromone_matrix)
        
        # Only calculate expensive route metrics if detailed=True
        if detailed:
            # Calculate route quality metrics for successful ants
            route_metrics = self._calculate_route_metrics(
                successful_ants, dem_matrix, direct_distance
            )
            
            # Calculate best route metrics
            best_route_metrics = self._calculate_best_route_metrics(
                best_ant, dem_matrix
            ) if best_ant else {}
        else:
            # Skip expensive Python loops - use None for all route metrics
            route_metrics = {
                'median_avg_grade': None,
                'median_peak_grade': None,
                'median_distance': None,
                'median_climb': None,
                'median_descent': None
            }
            best_route_metrics = {}
        
        # Convergence metric: what % of ants are within X% of best distance
        convergence_metrics = self._calculate_convergence(
            successful_ants, best_ant
        ) if successful_ants and best_ant else {}
        
        # Build comprehensive log entry
        log_entry = {
            'type': 'iteration',
            'iteration': iteration,
            'timestamp': datetime.now().isoformat(),
            
            # Ant performance
            'successful_ants': len(successful_ants),
            'stuck_ants': len(stuck_ants),
            'timeout_ants': len(timeout_ants),
            'total_ants': len(ants),
            'success_rate': len(successful_ants) / len(ants) if ants else 0.0,
            
            # Distance metrics (successful ants only)
            'min_dist': float(np.min(distances)) if len(distances) > 0 else None,
            'median_dist': float(np.median(distances)) if len(distances) > 0 else None,
            'mean_dist': float(np.mean(distances)) if len(distances) > 0 else None,
            'max_dist': float(np.max(distances)) if len(distances) > 0 else None,
            'std_dist': float(np.std(distances)) if len(distances) > 0 else None,
            
            # Convergence metrics
            'within_5': convergence_metrics.get('within_5', 0),
            'within_10': convergence_metrics.get('within_10', 0),
            'within_20': convergence_metrics.get('within_20', 0),
            'convergence_pct': convergence_metrics.get('convergence_pct', 0.0),
            
            # Pheromone statistics
            'max_pheromone': pheromone_stats['max'],
            'mean_pheromone': pheromone_stats['mean'],
            'std_pheromone': pheromone_stats['std'],
            'min_pheromone': pheromone_stats['min'],
            'pheromone_range': pheromone_stats['range'],
            
            # Route diversity
            'route_diversity_score': float(diversity_ratio),
            
            # Median successful route metrics
            'median_success_avg_grade': route_metrics.get('median_avg_grade'),
            'median_success_peak_grade': route_metrics.get('median_peak_grade'),
            'median_success_distance_m': route_metrics.get('median_distance'),
            'median_success_climb_m': route_metrics.get('median_climb'),
            'median_success_descent_m': route_metrics.get('median_descent'),
            
            # Best route metrics (global best)
            'best_route_avg_grade': best_route_metrics.get('avg_grade'),
            'best_route_peak_grade': best_route_metrics.get('peak_grade'),
            'best_route_distance_m': best_route_metrics.get('distance'),
            'best_route_climb_m': best_route_metrics.get('climb'),
            'best_route_descent_m': best_route_metrics.get('descent'),
            'best_route_quality': float(best_quality),
            'best_route_detour_factor': best_route_metrics.get('detour_factor'),
            
            # Algorithm parameters
            'alpha': float(alpha),
            'beta': float(beta),
            'rho': float(rho),
            
            # Backtracking statistics
            'avg_backtracks': self._calculate_avg_backtracks(successful_ants),
            'max_backtracks_used': self._calculate_max_backtracks(successful_ants),
        }
        
        # Add any additional custom metrics
        if additional_metrics:
            log_entry.update(additional_metrics)
        
        # Write to log file
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')
    
    def _calculate_pheromone_stats(self, pheromone_matrix: np.ndarray) -> Dict[str, float]:
        """Calculate statistics about the pheromone matrix"""
        return {
            'max': float(np.max(pheromone_matrix)),
            'mean': float(np.mean(pheromone_matrix)),
            'std': float(np.std(pheromone_matrix)),
            'min': float(np.min(pheromone_matrix)),
            'range': float(np.max(pheromone_matrix) - np.min(pheromone_matrix))
        }
    
    def _calculate_route_metrics(self, 
                                 successful_ants: List[Ant],
                                 dem_matrix: np.ndarray,
                                 direct_distance: float) -> Dict[str, Optional[float]]:
        """Calculate route quality metrics for successful ants"""
        if not successful_ants:
            return {
                'median_avg_grade': None,
                'median_peak_grade': None,
                'median_distance': None,
                'median_climb': None,
                'median_descent': None
            }
        
        avg_grades = []
        peak_grades = []
        distances = []
        climbs = []
        descents = []
        
        for ant in successful_ants:
            # Calculate average grade
            if ant.total_distance > 0:
                avg_grade = ant.total_climb / ant.total_distance
                avg_grades.append(avg_grade)
            
            # Calculate peak grade (steepest segment)
            peak_grade = self._calculate_peak_grade(ant.path, dem_matrix)
            if peak_grade is not None:
                peak_grades.append(peak_grade)
            
            distances.append(ant.total_distance)
            climbs.append(ant.total_climb)
            
            # Calculate descent
            descent = self._calculate_total_descent(ant.path, dem_matrix)
            descents.append(descent)
        
        return {
            'median_avg_grade': float(np.median(avg_grades)) if avg_grades else None,
            'median_peak_grade': float(np.median(peak_grades)) if peak_grades else None,
            'median_distance': float(np.median(distances)) if distances else None,
            'median_climb': float(np.median(climbs)) if climbs else None,
            'median_descent': float(np.median(descents)) if descents else None
        }
    
    def _calculate_best_route_metrics(self,
                                      best_ant: Ant,
                                      dem_matrix: np.ndarray) -> Dict[str, Optional[float]]:
        """Calculate detailed metrics for the best route"""
        if not best_ant or not best_ant.path:
            return {}
        
        avg_grade = best_ant.total_climb / best_ant.total_distance if best_ant.total_distance > 0 else 0
        peak_grade = self._calculate_peak_grade(best_ant.path, dem_matrix)
        descent = self._calculate_total_descent(best_ant.path, dem_matrix)
        
        # Calculate detour factor if we have direct distance in the ant
        detour_factor = None
        if hasattr(best_ant, 'direct_distance') and best_ant.direct_distance > 0:
            detour_factor = best_ant.total_distance / best_ant.direct_distance
        
        return {
            'avg_grade': float(avg_grade),
            'peak_grade': float(peak_grade) if peak_grade is not None else None,
            'distance': float(best_ant.total_distance),
            'climb': float(best_ant.total_climb),
            'descent': float(descent),
            'detour_factor': float(detour_factor) if detour_factor is not None else None
        }
    
    def _calculate_peak_grade(self, path: List, dem_matrix: np.ndarray) -> Optional[float]:
        """Calculate the steepest grade segment in a path"""
        if len(path) < 2:
            return None
        
        max_grade = 0.0
        for i in range(1, len(path)):
            prev_row, prev_col = path[i-1]
            curr_row, curr_col = path[i]
            
            # Calculate elevation change
            elev_change = dem_matrix[curr_row, curr_col] - dem_matrix[prev_row, prev_col]
            
            # Calculate horizontal distance (assuming each pixel is 1 unit)
            horiz_dist = np.sqrt((curr_row - prev_row)**2 + (curr_col - prev_col)**2)
            
            if horiz_dist > 0:
                grade = abs(elev_change / horiz_dist)
                max_grade = max(max_grade, grade)
        
        return max_grade
    
    def _calculate_total_descent(self, path: List, dem_matrix: np.ndarray) -> float:
        """Calculate total descent along a path"""
        if len(path) < 2:
            return 0.0
        
        total_descent = 0.0
        for i in range(1, len(path)):
            prev_row, prev_col = path[i-1]
            curr_row, curr_col = path[i]
            
            elev_change = dem_matrix[curr_row, curr_col] - dem_matrix[prev_row, prev_col]
            if elev_change < 0:
                total_descent += abs(elev_change)
        
        return total_descent
    
    def _calculate_convergence(self,
                               successful_ants: List[Ant],
                               best_ant: Ant) -> Dict[str, Any]:
        """Calculate convergence metrics: how many ants are near the best solution"""
        if not successful_ants or not best_ant:
            return {'within_5': 0, 'within_10': 0, 'within_20': 0, 'convergence_pct': 0.0}
        
        best_dist = best_ant.total_distance
        within_5 = 0
        within_10 = 0
        within_20 = 0
        
        for ant in successful_ants:
            diff_pct = abs(ant.total_distance - best_dist) / best_dist * 100 if best_dist > 0 else 0
            
            if diff_pct <= 5:
                within_5 += 1
            if diff_pct <= 10:
                within_10 += 1
            if diff_pct <= 20:
                within_20 += 1
        
        # Convergence percentage: avg % difference from best
        if successful_ants:
            diffs = [abs(ant.total_distance - best_dist) / best_dist * 100 
                    for ant in successful_ants if best_dist > 0]
            convergence_pct = np.mean(diffs) if diffs else 0.0
        else:
            convergence_pct = 0.0
        
        return {
            'within_5': within_5,
            'within_10': within_10,
            'within_20': within_20,
            'convergence_pct': float(convergence_pct)
        }
    
    def _calculate_avg_backtracks(self, ants: List[Ant]) -> float:
        """Calculate average number of backtracks used by ants"""
        if not ants:
            return 0.0
        
        backtrack_counts = [ant.backtrack_count for ant in ants if hasattr(ant, 'backtrack_count')]
        return float(np.mean(backtrack_counts)) if backtrack_counts else 0.0
    
    def _calculate_max_backtracks(self, ants: List[Ant]) -> int:
        """Calculate maximum number of backtracks used by any ant"""
        if not ants:
            return 0
        
        backtrack_counts = [ant.backtrack_count for ant in ants if hasattr(ant, 'backtrack_count')]
        return int(np.max(backtrack_counts)) if backtrack_counts else 0
    
    def log_summary(self, 
                   total_iterations: int,
                   final_best_quality: float,
                   final_best_distance: float,
                   total_time: float,
                   success: bool,
                   additional_info: Optional[Dict[str, Any]] = None):
        """
        Log final summary of the run
        
        Args:
            total_iterations: Total number of iterations completed
            final_best_quality: Final best quality score achieved
            final_best_distance: Final best distance achieved
            total_time: Total runtime in seconds
            success: Whether a solution was found
            additional_info: Optional dictionary of additional summary info
        """
        summary = {
            'type': 'summary',
            'timestamp': datetime.now().isoformat(),
            'total_iterations': total_iterations,
            'final_best_quality': float(final_best_quality),
            'final_best_distance': float(final_best_distance),
            'total_time_seconds': float(total_time),
            'success': success
        }
        
        if additional_info:
            summary.update(additional_info)
        
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(summary) + '\n')
        
        print(f"  Run summary logged to: {self.log_file}")
