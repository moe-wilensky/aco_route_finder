import sys
import time
import configparser
import logging
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Import core modules
sys.path.insert(0, str(Path(__file__).parent / "src"))
try:
    from aco_router import ACORouteFinder, ACOConfig, RouteConstraints
    from aco_router.core.config_loader import load_config_from_ini
except ImportError:
    print("CRITICAL ERROR: Could not import 'aco_router'.")
    print("Ensure this script is placed in the project root next to the 'src' directory.")
    sys.exit(1)

# Initialize Logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION LOADING
# ============================================================================
CONFIG_PATH = Path("config.ini")
if not CONFIG_PATH.exists():
    logger.error(f"Configuration file not found: {CONFIG_PATH}")
    sys.exit(1)

# 1. Load Standard ACO, Constraints, and DEM Objects
aco_config, route_constraints, dem_config = load_config_from_ini(CONFIG_PATH)

# 2. Parse Additional Settings (Route, Output, Hardware) manually
#    (These are not covered by the standard loader objects)
raw_config = configparser.ConfigParser()
raw_config.read(CONFIG_PATH)

# --- Route Configuration ---
# Fallback defaults (from original hardcoded values)
DEFAULT_START_LAT = 49.76587
DEFAULT_START_LON = -117.47417
DEFAULT_END_LAT   = 49.76952
DEFAULT_END_LON   = -117.49383

if 'route' in raw_config:
    START_LAT = raw_config.getfloat('route', 'start_lat', fallback=DEFAULT_START_LAT)
    START_LON = raw_config.getfloat('route', 'start_lon', fallback=DEFAULT_START_LON)
    END_LAT   = raw_config.getfloat('route', 'end_lat',   fallback=DEFAULT_END_LAT)
    END_LON   = raw_config.getfloat('route', 'end_lon',   fallback=DEFAULT_END_LON)
    logger.info(f"Loaded route coordinates from {CONFIG_PATH}")
else:
    START_LAT = DEFAULT_START_LAT
    START_LON = DEFAULT_START_LON
    END_LAT   = DEFAULT_END_LAT
    END_LON   = DEFAULT_END_LON
    logger.warning(f"Section [route] not found in config. Using default coordinates: {START_LAT}, {START_LON} -> {END_LAT}, {END_LON}")

# --- Output Configuration ---
if 'output' in raw_config:
    OUTPUT_DIR_NAME = raw_config.get('output', 'output_dir', fallback="output_production")
    EXPORT_GPX      = raw_config.getboolean('output', 'export_gpx', fallback=True)
    NUM_GPX_ROUTES  = raw_config.getint('output', 'num_gpx_routes', fallback=5)
    VISUALIZE       = raw_config.getboolean('output', 'visualize', fallback=True)
else:
    OUTPUT_DIR_NAME = "output_production"
    EXPORT_GPX      = True
    NUM_GPX_ROUTES  = 5
    VISUALIZE       = True

OUTPUT_DIR = Path(OUTPUT_DIR_NAME)
GPX_DIR    = OUTPUT_DIR / "gpx"
IMG_DIR    = OUTPUT_DIR / "images"

# --- Hardware Configuration ---
# Check [ACO] section for GPU preference, default to True if not specified but Numba is on
if 'ACO' in raw_config:
    ENABLE_GPU = raw_config.getboolean('ACO', 'use_gpu', fallback=True)
else:
    ENABLE_GPU = True

# Prepare directories
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GPX_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)

RUN_NAME = f"run_{int(time.time())}"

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
    """
    Main execution: Load config from INI and run ACO route optimization.
    """
    print("="*80)
    print("ACO ROUTE FINDER - PRODUCTION RUN")
    print("="*80)
    print(f"Configuration: {CONFIG_PATH}")
    print(f"  Run ID:      {RUN_NAME}")
    print(f"  Target:      ({START_LAT}, {START_LON}) -> ({END_LAT}, {END_LON})")
    print(f"  Output Dir:  {OUTPUT_DIR}")
    print("-" * 80)
    print("PARAMETERS:")
    print(f"  Ants:        {aco_config.num_ants}")
    print(f"  Iterations:  {aco_config.iterations}")
    print(f"  GPU Enabled: {ENABLE_GPU}")
    print(f"  Resolution:  {dem_config.resolution}m (Configured)")
    print("="*80 + "\n")

    # Initialize Finder with loaded configs
    finder = ACORouteFinder(
        data_dir=Path("data"),
        config=aco_config,
        constraints=route_constraints
    )

    start_time = time.time()
    
    try:
        # Run the route finder using variables loaded from config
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

    # Process Results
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
        if VISUALIZE:
            vis_filename = f"route_{RUN_NAME}.png"
            generate_visualization(result, IMG_DIR / vis_filename)

        gpx_count = len(result.get('gpx_files', []))
        if gpx_count > 0:
            print(f"  ✓ Exported {gpx_count} GPX files to: {GPX_DIR}")
        else:
            print(f"  ⚠ No GPX files were generated.")
    else:
        print(f"✗ STATUS: FAILED")
        print(f"  No valid path found matching constraints.")
        print(f"  Time Taken: {duration:.1f} seconds")
        print(f"  Tip: Check DEM coverage or relax 'max_segment_grade' in config.ini.")

if __name__ == "__main__":
    main()