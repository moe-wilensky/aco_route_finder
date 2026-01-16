"""
Main Route Finder Interface
===========================

High-level interface for terrain-aware route finding using ACO.
"""

import numpy as np
import logging
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List
from .core import Environment, ACOSolver, GPUACOSolver, ACOConfig, RouteConstraints
from .dem import DEMLoader, DEMProcessor
from .gpx_export import export_diverse_routes_to_gpx

logger = logging.getLogger(__name__)


class ACORouteFinder:
    """
    High-level ACO route finder with terrain constraints
    
    This is the main entry point for finding routes between two lat/lon coordinates.
    """
    
    def __init__(self, data_dir: Path = Path("data"),
                 config: Optional[ACOConfig] = None,
                 constraints: Optional[RouteConstraints] = None):
        """
        Initialize route finder
        
        Args:
            data_dir: Directory containing DEM files
            config: ACO configuration (uses defaults if None)
            constraints: Route constraints (uses defaults if None)
        """
        self.data_dir = Path(data_dir)
        self.config = config or ACOConfig()
        self.constraints = constraints or RouteConstraints()
        self.dem_loader = DEMLoader(self.data_dir)
        self.processor = DEMProcessor()
        
        # Will be set after loading DEM
        self.dem = None
        self.metadata = None
        self.environment = None
    
    def find_route(self, start_lat: float, start_lon: float,
                   end_lat: float, end_lon: float,
                   use_gpu: bool = False,
                   verbose: bool = True,
                   export_gpx: bool = True,
                   n_gpx_routes: int = 5,
                   gpx_output_dir: Optional[Path] = None,
                   output_dir: Optional[Path] = None,
                   run_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Find optimal route between two coordinates
        
        Args:
            start_lat, start_lon: Start coordinates (WGS84)
            end_lat, end_lon: End coordinates (WGS84)
            use_gpu: Whether to use GPU acceleration (requires CuPy)
            verbose: Print progress messages
            export_gpx: Whether to export diverse routes to GPX files
            n_gpx_routes: Number of diverse GPX routes to export (default: 5)
            gpx_output_dir: Output directory for GPX files (default: output_gpx/)
            output_dir: Output directory for logs and results (default: output_production/)
            run_name: Name for this run (for logging, default: timestamp)
        
        Returns:
            Dictionary with route information:
                - success: bool
                - path: List of (row, col) coordinates
                - distance: Total distance in meters
                - climb: Total elevation gain in meters
                - pheromone_matrix: Final pheromone concentrations
                - info: Additional solver information
                - gpx_files: List of generated GPX file paths (if export_gpx=True)
        """
        if verbose:
            print("="*70)
            print("ACO ROUTE FINDER")
            print("="*70)
            print(f"\nRoute: ({start_lat:.5f}, {start_lon:.5f}) → ({end_lat:.5f}, {end_lon:.5f})")
        
        # Set default output directory if not provided
        if output_dir is None:
            output_dir = Path("output_production")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Load DEM data
        if verbose:
            print("\n[Step 1/5] Loading DEM data...")
        
        self.dem, self.metadata = self.dem_loader.load_for_route(
            start_lat, start_lon, end_lat, end_lon
        )
        
        # 2. Convert coordinates to pixels
        if verbose:
            print("\n[Step 2/5] Converting coordinates...")
        
        start_row, start_col = self.dem_loader.convert_coordinates(
            start_lat, start_lon, self.metadata
        )
        end_row, end_col = self.dem_loader.convert_coordinates(
            end_lat, end_lon, self.metadata
        )
        
        if verbose:
            print(f"  Start: pixel ({start_row}, {start_col}), elevation {self.dem[start_row, start_col]:.1f}m")
            print(f"  End: pixel ({end_row}, {end_col}), elevation {self.dem[end_row, end_col]:.1f}m")
        
        # 3. Crop DEM to route area
        if verbose:
            print("\n[Step 3/5] Cropping DEM to route area...")
        
        cropped_dem, cropped_metadata, new_start_row, new_start_col, new_end_row, new_end_col = \
            self.processor.crop_dem_to_route(
                self.dem, self.metadata,
                start_row, start_col, end_row, end_col,
                buffer_pixels=100
            )
        
        if verbose:
            print(f"  Cropped to {cropped_dem.shape} (from {self.dem.shape})")
            print(f"  New coordinates: start ({new_start_row}, {new_start_col}), end ({new_end_row}, {new_end_col})")
        
        # 4. Fill NoData if needed
        if np.isnan(cropped_dem).any():
            if verbose:
                print("\n  Filling NoData values...")
            cropped_dem = self.processor.fill_nodata(cropped_dem)
        
        # 5. Create environment
        if verbose:
            print("\n[Step 4/5] Creating ACO environment...")
        
        self.environment = Environment(
            dem=cropped_dem,
            resolution=cropped_metadata['resolution'],
            end_row=new_end_row,
            end_col=new_end_col,
            constraints=self.constraints
        )
        
        # Phase 4.4: Explicit cleanup - free the raw loaded DEM data
        self.dem = None
        
        # 6. Run ACO solver
        if verbose:
            print("\n[Step 5/5] Running ACO optimization...")
            print(f"  Configuration:")
            print(f"    Ants per iteration: {self.config.num_ants}")
            print(f"    Iterations: {self.config.iterations}")
            print(f"    Dynamic Parameter Adaptation: {self.config.enable_dpa}")
            print(f"    Backtracking: {self.config.enable_backtracking}")
            print(f"    GPU Acceleration: {use_gpu}")
        
        # Choose solver based on GPU preference
        if use_gpu:
            solver = GPUACOSolver(
                environment=self.environment,
                config=self.config,
                constraints=self.constraints,
                start_row=new_start_row,
                start_col=new_start_col,
                end_row=new_end_row,
                end_col=new_end_col,
                use_gpu=True,
                output_dir=output_dir,
                run_name=run_name
            )
        else:
            solver = ACOSolver(
                environment=self.environment,
                config=self.config,
                constraints=self.constraints,
                start_row=new_start_row,
                start_col=new_start_col,
                end_row=new_end_row,
                end_col=new_end_col,
                output_dir=output_dir,
                run_name=run_name
            )
        
        pheromone_matrix, info = solver.solve(verbose=verbose)
        
        # 7. Build result
        result = {
            'success': info['best_quality'] > 0,
            'path': info.get('best_path', []),
            'distance': info.get('best_distance', 0),
            'climb': info.get('best_climb', 0),
            'quality': info.get('best_quality', 0),
            'pheromone_matrix': pheromone_matrix,
            'info': info,
            'dem': cropped_dem,
            'metadata': cropped_metadata,
            'start_pixel': (new_start_row, new_start_col),
            'end_pixel': (new_end_row, new_end_col),
            'gpx_files': []
        }
        
        # 8. Export diverse routes to GPX (Phase 8)
        if export_gpx and info['best_quality'] > 0 and 'solution_archive' in info:
            if gpx_output_dir is None:
                gpx_output_dir = Path("output_gpx")
            
            # Get CRS from metadata
            source_crs = cropped_metadata.get('crs', 'EPSG:32611')  # Default to UTM Zone 11N
            
            # Prepare metadata for GPX files
            gpx_metadata = {
                'alpha': self.config.alpha,
                'beta': self.config.beta,
                'iterations': self.config.iterations,
                'num_ants': self.config.num_ants
            }
            
            try:
                gpx_files = export_diverse_routes_to_gpx(
                    solution_archive=info['solution_archive'],
                    dem=cropped_dem,
                    transform=cropped_metadata['transform'],
                    source_crs=source_crs,
                    output_dir=gpx_output_dir,
                    n_routes=n_gpx_routes,
                    threshold=0.5,  # Jaccard similarity threshold (lowered to get more routes)
                    metadata=gpx_metadata
                )
                result['gpx_files'] = gpx_files
            except Exception as e:
                logger.error(f"Failed to export GPX files: {e}")
                if verbose:
                    print(f"\nWarning: Failed to export GPX files: {e}")
        
        return result
