"""DEM loading and downloading utilities"""

from pathlib import Path
from typing import Tuple, Optional
import numpy as np
from .processor import DEMProcessor


class DEMLoader:
    """High-level DEM loading interface"""
    
    def __init__(self, data_dir: Path = Path("data")):
        """
        Initialize DEM loader
        
        Args:
            data_dir: Directory containing DEM files
        """
        self.data_dir = data_dir
        self.processor = DEMProcessor()
    
    def load_for_route(self, start_lat: float, start_lon: float,
                       end_lat: float, end_lon: float,
                       buffer_deg: float = 0.01,
                       resolution: float = 25.0) -> Tuple[np.ndarray, dict]:
        """
        Load and prepare DEM for a route
        
        Args:
            start_lat, start_lon: Start coordinates (WGS84)
            end_lat, end_lon: End coordinates (WGS84)
            buffer_deg: Buffer around route in degrees
            resolution: Target resolution in meters
        
        Returns:
            Tuple of (dem_array, metadata)
        """
        # Calculate bounds
        min_lon = min(start_lon, end_lon) - buffer_deg
        max_lon = max(start_lon, end_lon) + buffer_deg
        min_lat = min(start_lat, end_lat) - buffer_deg
        max_lat = max(start_lat, end_lat) + buffer_deg
        
        bounds = (min_lon, min_lat, max_lon, max_lat)
        
        # Find covering DEMs
        dem_files = self.processor.find_covering_dems(self.data_dir, bounds)
        
        if not dem_files:
            raise FileNotFoundError(
                f"No DEM files found in {self.data_dir} covering bounds {bounds}\n"
                f"Please ensure DEM files are present in the data directory."
            )
        
        print(f"\nFound {len(dem_files)} DEM file(s) covering the route")
        
        # Load and merge DEMs
        dem, metadata = self.processor.load_and_merge_dems(dem_files, resolution=resolution)
        
        print(f"\nDEM loaded successfully:")
        print(f"  Shape: {dem.shape}")
        print(f"  Resolution: {metadata['resolution']}m")
        print(f"  CRS: {metadata['crs']}")
        print(f"  Elevation range: {np.nanmin(dem):.1f}m to {np.nanmax(dem):.1f}m")
        
        return dem, metadata
    
    def convert_coordinates(self, lat: float, lon: float, 
                           metadata: dict) -> Tuple[int, int]:
        """
        Convert lat/lon to pixel coordinates
        
        Args:
            lat, lon: Coordinates in WGS84
            metadata: DEM metadata
        
        Returns:
            Tuple of (row, col) in pixel coordinates
        """
        return self.processor.latlon_to_pixel(lat, lon, metadata)
