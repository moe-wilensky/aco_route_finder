"""
Visualization Script for ACO Route Results
==========================================

Displays the route on the DEM with elevation profile.
Requires matplotlib.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from aco_router import ACORouteFinder, ACOConfig, RouteConstraints


def visualize_route(result):
    """
    Create visualization of the route
    
    Args:
        result: Result dictionary from find_route()
    """
    if not result['success']:
        print("No route to visualize!")
        return
    
    # Extract data
    dem = result['dem']
    path = result['path']
    start_pixel = result['start_pixel']
    end_pixel = result['end_pixel']
    
    # Create figure with subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot 1: Route on DEM
    ax1.set_title('ACO Route on Terrain', fontsize=14, fontweight='bold')
    
    # Show DEM as heatmap
    im = ax1.imshow(dem, cmap='terrain', aspect='auto')
    plt.colorbar(im, ax=ax1, label='Elevation (m)')
    
    # Plot route
    if path:
        route_rows = [p[0] for p in path]
        route_cols = [p[1] for p in path]
        ax1.plot(route_cols, route_rows, 'r-', linewidth=2, label='ACO Route')
        ax1.plot(route_cols, route_rows, 'r.', markersize=3)
    
    # Mark start and end
    ax1.plot(start_pixel[1], start_pixel[0], 'go', markersize=10, label='Start')
    ax1.plot(end_pixel[1], end_pixel[0], 'r*', markersize=15, label='End')
    
    # Direct line
    ax1.plot([start_pixel[1], end_pixel[1]], 
            [start_pixel[0], end_pixel[0]], 
            'b--', linewidth=1, alpha=0.5, label='Direct Route')
    
    ax1.set_xlabel('Column (pixels)')
    ax1.set_ylabel('Row (pixels)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Elevation profile
    ax2.set_title('Elevation Profile', fontsize=14, fontweight='bold')
    
    if path:
        # Get elevations along path
        elevations = [dem[p[0], p[1]] for p in path]
        
        # Calculate cumulative distance
        distances = [0]
        for i in range(1, len(path)):
            prev = path[i-1]
            curr = path[i]
            dr = curr[0] - prev[0]
            dc = curr[1] - prev[1]
            seg_dist = np.sqrt(dr**2 + dc**2) * result['metadata']['resolution']
            distances.append(distances[-1] + seg_dist)
        
        # Plot elevation profile
        ax2.plot(distances, elevations, 'b-', linewidth=2)
        ax2.fill_between(distances, min(elevations), elevations, alpha=0.3)
        
        # Mark start and end
        ax2.plot(distances[0], elevations[0], 'go', markersize=10, label='Start')
        ax2.plot(distances[-1], elevations[-1], 'r*', markersize=15, label='End')
        
        ax2.set_xlabel('Distance along route (m)')
        ax2.set_ylabel('Elevation (m)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add statistics text
        stats_text = f"Distance: {result['distance']:.0f}m ({result['distance']/1000:.2f}km)\n"
        stats_text += f"Climb: {result['climb']:.0f}m\n"
        stats_text += f"Avg Grade: {result['climb']/result['distance']*100:.1f}%\n"
        stats_text += f"Quality: {result['quality']:.3f}"
        
        ax2.text(0.02, 0.98, stats_text, 
                transform=ax2.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                fontfamily='monospace')
    
    plt.tight_layout()
    
    # Save figure
    output_file = 'route_visualization.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_file}")
    
    # Show plot
    plt.show()


def main():
    """Run ACO and visualize the result"""
    
    # Coordinates
    start_lat = 49.76587
    start_lon = -117.47417
    end_lat = 49.76952
    end_lon = -117.49383
    
    print("="*70)
    print("ACO ROUTE FINDER WITH VISUALIZATION")
    print("="*70)
    
    # Configuration
    config = ACOConfig(
        num_ants=100,
        iterations=100,
        enable_dpa=True,
        enable_backtracking=True,
        max_backtracks=20,
    )
    
    constraints = RouteConstraints(
        max_segment_grade=0.70,
        max_average_climb_grade=0.45,
        max_detour_factor=5.0,
    )
    
    # Create route finder
    finder = ACORouteFinder(
        data_dir=Path("data"),
        config=config,
        constraints=constraints
    )
    
    # Find route
    result = finder.find_route(
        start_lat, start_lon,
        end_lat, end_lon,
        use_gpu=False,
        verbose=True
    )
    
    # Visualize
    if result['success']:
        print("\nGenerating visualization...")
        try:
            visualize_route(result)
        except ImportError:
            print("Matplotlib not available. Install with: pip install matplotlib")
    
    return 0 if result['success'] else 1


if __name__ == "__main__":
    sys.exit(main())
