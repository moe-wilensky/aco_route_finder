import sys
import time
import numpy as np
from pathlib import Path
import configparser
import csv

# Import core modules
sys.path.insert(0, str(Path(__file__).parent / "src"))
try:
    from aco_router import ACORouteFinder, ACOConfig, RouteConstraints, Ant
    from aco_router.core.config_loader import load_config_from_ini
except ImportError:
    print("CRITICAL ERROR: Could not import 'aco_router'. Ensure 'src' folder exists.")
    sys.exit(1)

# ==============================================================================
# CONFIGURATION FOR DEBUG RUN
# ==============================================================================
# Set this to simulate a specific phase of the run for DPA calculation.
# 0 = Start (Exploration), 100 = End (Exploitation)
SIMULATED_ITERATION = 0 

# ==============================================================================
# DEBUGGING ANT CLASS (WITH BACKTRACKING)
# ==============================================================================
class DebugAnt(Ant):
    """
    A special Ant that logs every decision to CSV and supports backtracking.
    """
    def __init__(self, start_row, start_col, max_steps, enable_backtracking, max_backtracks):
        super().__init__(start_row, start_col, max_steps, enable_backtracking, max_backtracks)
        # We need to track trapped locations to avoid immediate ping-pong
        self.trapped_locations = [] 

    def debug_step(self, environment, alpha, beta, step_num, csv_writer=None):
        rows, cols = environment.dem_matrix.shape
        curr_r, curr_c = self.current_row, self.current_col
        curr_elev = environment.dem_matrix[curr_r, curr_c]
        
        # --- 1. Gather Neighbor Data (Manual Access Fix) ---
        directions = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
        pheromone_values = np.zeros(8, dtype=np.float64)
        heuristic_values = np.zeros(8, dtype=np.float64)
        
        # Heuristics (pre-calculated)
        heuristic_values[:] = environment.heuristic_matrix[curr_r, curr_c, :]
        
        # Pheromones (dynamic)
        for i in range(8):
            dr, dc = environment.neighbor_offsets[i]
            nr, nc = curr_r + dr, curr_c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                pheromone_values[i] = environment.pheromone_matrix[nr, nc]
            else:
                pheromone_values[i] = 0.0

        # --- 2. Calculate Probabilities ---
        scores = (pheromone_values ** alpha) * (heuristic_values ** beta)
        
        # Filter Tabu (Visited)
        neighbor_data = []
        valid_mask = np.ones(8, dtype=bool)

        for i in range(8):
            dr, dc = environment.neighbor_offsets[i]
            nr, nc = curr_r + dr, curr_c + dc
            
            status = "OK"
            slope_val = 0.0
            
            # Bounds Check
            if not (0 <= nr < rows and 0 <= nc < cols):
                status = "OUT_BNDS"
                valid_mask[i] = False
            # Tabu Check
            elif (nr, nc) in self.tabu:
                status = "VISITED"
                valid_mask[i] = False
            # Heuristic Zero Check (Steepness/Obstacles)
            else:
                next_elev = environment.dem_matrix[nr, nc]
                is_diag = (dr != 0 and dc != 0)
                dist_m = environment.resolution * (1.414 if is_diag else 1.0)
                slope_val = (next_elev - curr_elev) / dist_m
                
                if heuristic_values[i] <= 0:
                    valid_mask[i] = False
                    if abs(slope_val) > environment.constraints.max_segment_grade:
                        status = f"STEEP {abs(slope_val):.1%}"
                    else:
                        status = "HEUR_ZERO"
            
            neighbor_data.append({
                "dir": directions[i], "nr": nr, "nc": nc, 
                "status": status, "slope": slope_val,
                "phero": pheromone_values[i], "heur": heuristic_values[i]
            })

        # Apply mask
        scores[~valid_mask] = 0.0
        total_score = np.sum(scores)
        
        # --- 3. Decision Logic ---
        selected_idx = -1
        probabilities = np.zeros(8)
        decision_type = "MOVE"

        if total_score > 0:
            probabilities = scores / total_score
            selected_idx = np.random.choice(8, p=probabilities)
        else:
            # --- STUCK: Try Backtracking ---
            decision_type = "STUCK"
            if self.enable_backtracking and self.backtrack_count < self.max_backtracks:
                if len(self.path) > 1:
                    decision_type = "BACKTRACK"
                    # Backtracking logic handled in main loop return
                else:
                    decision_type = "TRAPPED_START"

        # --- 4. Logging ---
        if step_num % 50 == 0:
             print(f"Step {step_num}: Pos({curr_r},{curr_c}) - Action: {decision_type}")

        for i in range(8):
            data = neighbor_data[i]
            # Write to CSV
            if csv_writer:
                is_selected = (i == selected_idx) and (decision_type == "MOVE")
                csv_writer.writerow([
                    step_num,
                    curr_r, curr_c, f"{curr_elev:.2f}",
                    data['dir'],
                    data['nr'], data['nc'], 
                    f"{data['slope']:.4f}",
                    f"{data['phero']:.6f}",
                    f"{data['heur']:.6f}",
                    f"{scores[i]:.6e}",
                    f"{probabilities[i]:.6f}",
                    data["status"],
                    is_selected,
                    decision_type
                ])

        # --- 5. Return Result ---
        if decision_type == "MOVE":
            return ("MOVE", environment.neighbor_offsets[selected_idx])
        elif decision_type == "BACKTRACK":
            return ("BACKTRACK", None)
        else:
            return ("DIE", None)

    def execute_backtrack(self, environment):
        """Reverses one step."""
        if len(self.path) <= 1:
            return False
            
        # Pop current
        curr_r, curr_c = self.path.pop()
        # Get previous
        prev_r, prev_c = self.path[-1]
        
        # Calculate stats to reverse
        dr = curr_r - prev_r
        dc = curr_c - prev_c
        is_diag = (dr != 0 and dc != 0)
        dist = environment.resolution * (1.414 if is_diag else 1.0)
        
        curr_elev = environment.dem_matrix[curr_r, curr_c]
        prev_elev = environment.dem_matrix[prev_r, prev_c]
        elev_diff = curr_elev - prev_elev
        
        self.total_distance -= dist
        if elev_diff > 0:
            self.total_climb -= elev_diff
            
        # Reset position
        self.current_row = prev_r
        self.current_col = prev_c
        self.backtrack_count += 1
        
        # Mark the bad move as "Visited" (Tabu) so we don't go back immediately
        # (Already done because we never remove from self.tabu)
        
        return True

# ==============================================================================
# MAIN RUNNER
# ==============================================================================
def debug_run():
    # 1. Load Config
    config_path = Path("config.ini")
    aco_config, route_constraints, dem_config = load_config_from_ini(config_path)
    
    # 2. Handle Coordinates
    raw_config = configparser.ConfigParser()
    raw_config.read(config_path)
    
    if 'route' in raw_config:
        start_lat = raw_config.getfloat('route', 'start_lat')
        start_lon = raw_config.getfloat('route', 'start_lon')
        end_lat   = raw_config.getfloat('route', 'end_lat')
        end_lon   = raw_config.getfloat('route', 'end_lon')
    else:
        print("WARNING: [route] missing. Using defaults.")
        start_lat = 49.76587
        start_lon = -117.47417
        end_lat   = 49.76952
        end_lon   = -117.49383

    print(f"DEBUG RUN: {start_lat},{start_lon} -> {end_lat},{end_lon}")
    print(f"DPA: {aco_config.enable_dpa} | Backtracking: {aco_config.enable_backtracking}")

    # 3. Setup Environment
    finder = ACORouteFinder(Path("data"), aco_config, route_constraints)
    print("Loading Environment...")
    dem, metadata = finder.dem_loader.load_for_route(start_lat, start_lon, end_lat, end_lon)
    s_row, s_col = finder.dem_loader.convert_coordinates(start_lat, start_lon, metadata)
    e_row, e_col = finder.dem_loader.convert_coordinates(end_lat, end_lon, metadata)
    
    cropped_dem, cropped_meta, ns_row, ns_col, ne_row, ne_col = \
        finder.processor.crop_dem_to_route(dem, metadata, s_row, s_col, e_row, e_col)
    
    if np.isnan(cropped_dem).any():
        cropped_dem = finder.processor.fill_nodata(cropped_dem)

    from aco_router.core.environment import Environment
    env = Environment(cropped_dem, cropped_meta['resolution'], ne_row, ne_col, route_constraints)
    print(f"Goal Pixel: ({ne_row}, {ne_col})")
    
    # 4. Determine DPA Parameters
    alpha = aco_config.alpha
    beta = aco_config.beta
    rho = aco_config.rho

    if aco_config.enable_dpa:
        max_iter = aco_config.iterations
        progress = SIMULATED_ITERATION / max_iter
        
        if progress < aco_config.exploration_phase_end:
            alpha = aco_config.exploration_alpha
            beta = aco_config.exploration_beta
            rho = aco_config.exploration_rho
            phase = "EXPLORATION"
        elif progress > aco_config.exploitation_phase_start:
            alpha = aco_config.exploitation_alpha
            beta = aco_config.exploitation_beta
            rho = aco_config.exploitation_rho
            phase = "EXPLOITATION"
        else:
            phase = "TRANSITION"
            
        print(f"DPA ACTIVE (Simulated Iteration {SIMULATED_ITERATION}): Phase={phase}")
        print(f"  -> Using Alpha={alpha}, Beta={beta}, Rho={rho}")
    else:
        print(f"DPA DISABLED: Using Base Alpha={alpha}, Beta={beta}")

    # 5. Initialize Debug Ant
    # We increase max_steps to ensure it can reach the goal if possible
    max_steps = 2000 
    ant = DebugAnt(
        start_row=ns_row, 
        start_col=ns_col, 
        max_steps=max_steps,
        enable_backtracking=aco_config.enable_backtracking,
        max_backtracks=aco_config.max_backtracks
    )
    
    # 6. Run Loop
    csv_file_path = "debug_ant_log.csv"
    print(f"Logging to: {csv_file_path}")
    
    with open(csv_file_path, mode='w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "Step", "Row", "Col", "Elev",
            "N_Dir", "N_Row", "N_Col", "N_Slope",
            "Phero", "Heur", "Score", "Prob", "Status", "Is_Selected", "Decision"
        ])

        start_time = time.time()
        
        for step in range(max_steps):
            # Run Debug Decision
            action, data = ant.debug_step(env, alpha, beta, step, csv_writer=writer)
            
            if action == "MOVE":
                dr, dc = data
                new_r, new_c = ant.current_row + dr, ant.current_col + dc
                ant.move_to(new_r, new_c, env)
                
                # Check Goal
                if ant.check_goal(ne_row, ne_col):
                    print(f"\n*** GOAL REACHED! *** at step {step}")
                    break
            
            elif action == "BACKTRACK":
                print(f"Step {step}: Backtracking... ({ant.backtrack_count}/{ant.max_backtracks})")
                success = ant.execute_backtrack(env)
                if not success:
                    print("Backtrack failed (Start of path). Ant Died.")
                    break
            
            elif action == "DIE":
                print(f"Ant died (Stuck/Trapped) at step {step}.")
                break
        
        duration = time.time() - start_time
        print(f"Run finished in {duration:.2f} seconds.")

if __name__ == "__main__":
    debug_run()