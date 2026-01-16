import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================================
# SETUP & IMPORTS
# ============================================================================
# Ensure src module is accessible
sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    from aco_router import ACORouteFinder, ACOConfig, RouteConstraints
except ImportError:
    print("CRITICAL ERROR: Could not import 'aco_router'.")
    print("Ensure this script is placed in the project root next to the 'src' directory.")
    sys.exit(1)

# ============================================================================
# CONFIGURATION - ALL PARAMETERS IN ONE PLACE
# ============================================================================

# --- COORDINATES (Slocan Valley Project) ---
START_LAT = 49.76587
START_LON = -117.47417
END_LAT   = 49.76952
END_LON   = -117.49383

# --- OUTPUT CONFIGURATION ---
OUTPUT_DIR = Path("output_production")
GPX_DIR    = OUTPUT_DIR / "gpx"
IMG_DIR    = OUTPUT_DIR / "images"

# --- ACO ALGORITHM PARAMETERS ---
NUM_ANTS = 1000          # Number of ants per iteration
NUM_ITERATIONS = 100    # Number of iterations to run
ALPHA = 1.0             # Pheromone importance (higher = more follow pheromones)
BETA = 2.5              # Heuristic importance (higher = more greedy toward goal)
RHO = 0.15              # Evaporation rate (0.0-1.0, higher = faster forgetting)

# --- FEATURE TOGGLES ---
ENABLE_GPU = False              # Use GPU acceleration (requires CUDA) - slower for small problems
ENABLE_MULTIPROCESSING = True   # Use multiple CPU cores
ENABLE_NUMBA = True             # Use Numba JIT-compiled solver for performance
ENABLE_BACKTRACKING = True      # Allow ants to backtrack when stuck
ENABLE_DPA = True               # Dynamic Parameter Adaptation
MAX_BACKTRACKS = 40             # Maximum backtrack steps per ant

# --- TERRAIN CONSTRAINTS ---
MAX_SEGMENT_GRADE = 0.45        # 70% max instantaneous grade
MAX_AVERAGE_CLIMB_GRADE = 0.15  # 45% max sustained grade
MAX_DETOUR_FACTOR = 5         # Allow up to 5x direct distance
ALLOW_FORCED_START = False      # Allow first move to bypass constraints (not yet implemented)

# --- GPX EXPORT SETTINGS ---
EXPORT_GPX = True               # Generate GPX files
NUM_GPX_ROUTES = 5              # Number of diverse routes to export

# --- DATA DIRECTORY ---
DATA_DIR = Path("data")

# --- RUN NAMING ---
RUN_NAME = f"test_{int(time.time())}"  # Unique identifier for this run

# Ensure directories exist
GPX_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def generate_visualization(result, output_path):
    """
    Generates a production-grade visualization of the route and elevation profile.
    """
    if not result['success']:
        return

    dem = result['dem']
    path = result['path']
    start_pixel = result['start_pixel']
    end_pixel = result['end_pixel']
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
    
    # 1. Top Down Terrain Map
    ax1.set_title('Optimal Route Calculation (Terrain View)', fontsize=14, fontweight='bold')
    im = ax1.imshow(dem, cmap='terrain', aspect='auto')
    cbar = plt.colorbar(im, ax=ax1)
    cbar.set_label('Elevation (m)')
    
    # Plot route
    if path:
        route_rows = [p[0] for p in path]
        route_cols = [p[1] for p in path]
        ax1.plot(route_cols, route_rows, 'r-', linewidth=2, label='ACO Best Path', alpha=0.8)
    
    # Plot endpoints
    ax1.plot(start_pixel[1], start_pixel[0], 'go', markersize=12, markeredgecolor='black', label='Start')
    ax1.plot(end_pixel[1], end_pixel[0], 'r*', markersize=18, markeredgecolor='black', label='End')
    
    # Plot direct line (Reference)
    ax1.plot([start_pixel[1], end_pixel[1]], [start_pixel[0], end_pixel[0]], 
             'b--', linewidth=1, alpha=0.4, label='Direct Line')
            
    ax1.set_xlabel('Column (pixels)')
    ax1.set_ylabel('Row (pixels)')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.2)

    # 2. Elevation Profile
    ax2.set_title('Route Elevation Profile', fontsize=14, fontweight='bold')
    if path:
        elevations = [dem[p[0], p[1]] for p in path]
        
        # Calculate distance along path
        distances = [0]
        resolution = result['metadata']['resolution']
        for i in range(1, len(path)):
            prev = path[i-1]
            curr = path[i]
            # Euclidean distance in pixels * resolution
            dist_seg = np.sqrt((curr[0]-prev[0])**2 + (curr[1]-prev[1])**2) * resolution
            distances.append(distances[-1] + dist_seg)
            
        # Plot profile
        ax2.plot(distances, elevations, 'b-', linewidth=2)
        ax2.fill_between(distances, min(elevations), elevations, color='blue', alpha=0.1)
        
        # Stats box
        avg_grade = (result['climb'] / result['distance'] * 100) if result['distance'] > 0 else 0
        stats_text = (
            f"Total Distance: {result['distance']:.1f} m\n"
            f"Total Climb:    {result['climb']:.1f} m\n"
            f"Avg Grade:      {avg_grade:.1f}%\n"
            f"ACO Quality:    {result['quality']:.4f}"
        )
        ax2.text(0.02, 0.95, stats_text, transform=ax2.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
                
    ax2.set_xlabel('Distance (m)')
    ax2.set_ylabel('Elevation (m)')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Visualization saved to: {output_path}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    print("="*80)
    print("PRODUCTION ACO ROUTE OPTIMIZATION")
    print("="*80)
    print(f"Target: ({START_LAT}, {START_LON}) -> ({END_LAT}, {END_LON})")
    print(f"Output: {OUTPUT_DIR.absolute()}")
    print(f"Run ID: {RUN_NAME}")
    print("-" * 80)
    print("CONFIGURATION:")
    print(f"  Ants:         {NUM_ANTS}")
    print(f"  Iterations:   {NUM_ITERATIONS}")
    print(f"  GPU:          {ENABLE_GPU}")
    print(f"  Multiprocess: {ENABLE_MULTIPROCESSING}")
    print(f"  Numba:        {ENABLE_NUMBA}")
    print(f"  Backtracking: {ENABLE_BACKTRACKING}")
    print(f"  DPA:          {ENABLE_DPA}")
    print("-" * 80)

    # 1. Configure Solver
    config = ACOConfig(
        # Population & Duration
        num_ants=NUM_ANTS,
        iterations=NUM_ITERATIONS,
        
        # ACO Physics
        alpha=ALPHA,
        beta=BETA,
        rho=RHO,
        
        # Dynamic Adaptation
        enable_dpa=ENABLE_DPA,
        
        # Movement & Recovery
        enable_backtracking=ENABLE_BACKTRACKING,
        max_backtracks=MAX_BACKTRACKS,
        
        # Performance
        use_multiprocessing=ENABLE_MULTIPROCESSING,
        use_numba=ENABLE_NUMBA
    )

    # 2. Define Terrain Constraints
    constraints = RouteConstraints(
        max_segment_grade=MAX_SEGMENT_GRADE,
        max_average_climb_grade=MAX_AVERAGE_CLIMB_GRADE,
        max_detour_factor=MAX_DETOUR_FACTOR,
        allow_forced_start=ALLOW_FORCED_START
    )

    # 3. Initialize Engine
    finder = ACORouteFinder(
        data_dir=DATA_DIR,
        config=config,
        constraints=constraints
    )

    # 4. Run Optimization
    start_time = time.time()
    try:
        result = finder.find_route(
            start_lat=START_LAT, 
            start_lon=START_LON,
            end_lat=END_LAT, 
            end_lon=END_LON,
            use_gpu=ENABLE_GPU,
            verbose=True,
            export_gpx=EXPORT_GPX,
            n_gpx_routes=NUM_GPX_ROUTES,
            gpx_output_dir=GPX_DIR,
            output_dir=OUTPUT_DIR,
            run_name=RUN_NAME
        )
    except Exception as e:
        print(f"\nCRITICAL FAILURE during optimization: {e}")
        import traceback
        traceback.print_exc()
        return

    duration = time.time() - start_time

    # 5. Process Results
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    
    if result['success']:
        print(f"✓ STATUS: SUCCESS")
        print(f"  Time Taken:   {duration:.1f} seconds")
        print(f"  Distance:     {result['distance']:.2f} meters")
        print(f"  Climb:        {result['climb']:.2f} meters")
        print(f"  Best Quality: {result['quality']:.4f}")
        
        # Export Visualization
        vis_filename = f"route_{RUN_NAME}.png"
        generate_visualization(result, IMG_DIR / vis_filename)
        
        # Verify GPX
        gpx_count = len(result.get('gpx_files', []))
        if gpx_count > 0:
            print(f"  ✓ Exported {gpx_count} GPX files to: {GPX_DIR}")
        else:
            print(f"  ⚠ No GPX files were generated.")
            
    else:
        print(f"✗ STATUS: FAILED")
        print(f"  No valid path found matching constraints.")
        print(f"  Time Taken: {duration:.1f} seconds")
        print(f"  Tip: Check DEM coverage or relax 'max_segment_grade'.")

if __name__ == "__main__":
    main()