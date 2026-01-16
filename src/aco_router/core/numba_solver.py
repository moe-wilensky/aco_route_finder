import numpy as np
import numba

@numba.jit(nopython=True, nogil=True, parallel=True, fastmath=True)
def run_ants_numba(
    num_ants,
    start_row, start_col,
    end_row, end_col,
    max_steps,
    alpha, beta,
    dem_matrix,
    pheromone_matrix,
    heuristic_matrix,
    neighbor_offsets,
    resolution,          # Arg 13
    enable_backtracking, # Arg 14
    max_backtracks       # Arg 15
):
    # Pre-allocate output arrays
    # paths: [ant_id, step_index, (row, col)]
    paths = np.zeros((num_ants, max_steps, 2), dtype=np.int32)
    path_lengths = np.zeros(num_ants, dtype=np.int32)
    
    # metrics: [ant_id, 0=dist, 1=climb, 2=reached_goal_bool]
    metrics = np.zeros((num_ants, 3), dtype=np.float32)
    
    # trap_map: Count where ants got stuck to penalize pheromones later
    rows, cols = dem_matrix.shape
    trap_map = np.zeros((rows, cols), dtype=np.int32)

    # PARALLEL LOOP: Numba handles threading automatically
    for i in numba.prange(num_ants):
        # Initialize Ant State
        r, c = start_row, start_col
        current_dist = 0.0
        current_climb = 0.0
        backtrack_count = 0
        
        # Initialize Path Buffer
        paths[i, 0, 0] = r
        paths[i, 0, 1] = c
        p_len = 1
        
        # Smart Backtracking: Register-local banned neighbors array
        banned_neighbors = np.zeros(8, dtype=np.int8)
        
        step = 0
        while step < max_steps - 1:
            # Check Goal
            if abs(r - end_row) <= 3 and abs(c - end_col) <= 3:
                metrics[i, 2] = 1.0 # Reached goal
                break

            # --- SELECT NEXT NODE ---
            probs = np.zeros(8, dtype=np.float32)
            sum_probs = 0.0
            
            for k in range(8):
                # Check if this direction is banned
                if banned_neighbors[k] == 1:
                    continue
                    
                dr = neighbor_offsets[k, 0]
                dc = neighbor_offsets[k, 1]
                nr, nc = r + dr, c + dc
                
                # Check Bounds
                if 0 <= nr < rows and 0 <= nc < cols:
                    # Simple Tabu: Check if (nr, nc) is the immediate previous step
                    if p_len > 1:
                        pr, pc = paths[i, p_len - 2, 0], paths[i, p_len - 2, 1]
                        if nr == pr and nc == pc:
                            continue

                    tau = pheromone_matrix[nr, nc]
                    eta = heuristic_matrix[r, c, k]
                    
                    if eta > 0:
                        val = (tau ** alpha) * (eta ** beta)
                        probs[k] = val
                        sum_probs += val
            
            # --- DECISION ---
            next_k = -1
            
            if sum_probs == 0:
                # TRAPPED
                if enable_backtracking and backtrack_count < max_backtracks and p_len > 1:
                    # Smart Backtracking Logic
                    
                    # A. Calculate "Bad" Direction (which neighbor led us to this trap)
                    prev_r = paths[i, p_len - 2, 0]
                    prev_c = paths[i, p_len - 2, 1]
                    
                    # Find which 'k' led us here (so we can ban it)
                    bad_dr = r - prev_r
                    bad_dc = c - prev_c
                    bad_k = -1
                    for k_chk in range(8):
                        if neighbor_offsets[k_chk, 0] == bad_dr and neighbor_offsets[k_chk, 1] == bad_dc:
                            bad_k = k_chk
                            break
                    
                    # B. Metric Correction (The "Undo")
                    is_diag = (bad_dr != 0 and bad_dc != 0)
                    seg_dist = resolution * (1.4142 if is_diag else 1.0)
                    elev_diff = dem_matrix[r, c] - dem_matrix[prev_r, prev_c]
                    
                    current_dist -= seg_dist
                    if elev_diff > 0:
                        current_climb -= elev_diff
                    
                    # C. Physical Retreat
                    trap_map[r, c] += 1  # Mark trap before leaving
                    p_len -= 1
                    r = prev_r
                    c = prev_c
                    backtrack_count += 1
                    
                    # D. Set Ban for NEXT loop (clear old bans, set new ban)
                    banned_neighbors[:] = 0  # Reset all bans
                    if bad_k != -1:
                        banned_neighbors[bad_k] = 1  # Ban ONLY the branch we just came from
                    
                    continue  # Restart loop from previous node
                else:
                    # Dead end, ant dies
                    trap_map[r, c] += 1
                    break
            else:
                # Roulette Wheel Selection
                threshold = np.random.random() * sum_probs
                cum_sum = 0.0
                for k in range(8):
                    if probs[k] > 0:
                        cum_sum += probs[k]
                        if cum_sum >= threshold:
                            next_k = k
                            break
                if next_k == -1: next_k = 7 # Fallback safety
                
                # Move
                dr = neighbor_offsets[next_k, 0]
                dc = neighbor_offsets[next_k, 1]
                nr, nc = r + dr, c + dc
                
                # Calculate Metrics
                is_diag = (dr != 0 and dc != 0)
                dist_step = resolution * (1.4142 if is_diag else 1.0)
                elev_diff = dem_matrix[nr, nc] - dem_matrix[r, c]
                
                current_dist += dist_step
                if elev_diff > 0:
                    current_climb += elev_diff
                
                # Update State
                r, c = nr, nc
                paths[i, p_len, 0] = r
                paths[i, p_len, 1] = c
                p_len += 1
                step += 1
                
                # Reset bans on successful move (we're in a new valid spot)
                banned_neighbors[:] = 0
        
        # Save Final Metrics
        path_lengths[i] = p_len
        metrics[i, 0] = current_dist
        metrics[i, 1] = current_climb

    return paths, path_lengths, metrics, trap_map