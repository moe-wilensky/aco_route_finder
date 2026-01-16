"""
DEM Processing Module
====================

Handles DEM loading, merging, coordinate conversion, and preprocessing.
"""

import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling, transform_bounds, transform as warp_transform
from rasterio.transform import from_bounds, Affine
from rasterio.crs import CRS
from pathlib import Path
from typing import Tuple, List, Optional, Dict
from tqdm import tqdm


class DEMProcessor:
    """Process and prepare DEM data for ACO algorithm"""
    
    @staticmethod
    def find_covering_dems(data_dir: Path, 
                          bounds: Tuple[float, float, float, float], 
                          crs: str = "EPSG:4326") -> List[Path]:
        """
        Find existing DEM files that intersect with the given bounds
        
        Args:
            data_dir: Directory containing .dem files
            bounds: (min_lon, min_lat, max_lon, max_lat)
            crs: CRS of the bounds (default WGS84)
            
        Returns:
            List of Path objects for intersecting DEMs
        """
        found_dems = []
        if not data_dir.exists():
            return []
            
        print(f"Searching for DEMs in {data_dir} covering {bounds}...")
        
        for dem_file in data_dir.glob("**/*.dem"):
            try:
                with rasterio.open(dem_file) as src:
                    dem_bounds_wgs84 = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
                    
                    # Check intersection
                    if (dem_bounds_wgs84[0] <= bounds[2] and dem_bounds_wgs84[2] >= bounds[0] and
                        dem_bounds_wgs84[1] <= bounds[3] and dem_bounds_wgs84[3] >= bounds[1]):
                        found_dems.append(dem_file)
                        print(f"  Found: {dem_file.name}")
            except Exception as e:
                print(f"  Error checking {dem_file}: {e}")
                
        return found_dems

    @staticmethod
    def load_and_merge_dems(dem_files: List[Path], target_crs: Optional[str] = None,
                           resolution: float = 25.0) -> Tuple[np.ndarray, dict]:
        """
        Load and merge multiple DEM files, reprojecting to metric CRS
        
        Args:
            dem_files: List of DEM file paths
            target_crs: Target CRS (e.g., 'EPSG:32611' for UTM). Auto-detected if None
            resolution: Target resolution in meters
            
        Returns:
            Tuple of (elevation_array, metadata)
        """
        if not dem_files:
            raise ValueError("No DEM files provided")
        
        # Read first file to get metadata
        with rasterio.open(dem_files[0]) as src:
            src_crs = src.crs
            src_bounds = src.bounds
            
            # Auto-detect UTM zone if not specified
            if target_crs is None:
                center_lon = (src_bounds.left + src_bounds.right) / 2
                utm_zone = int((center_lon + 180) / 6) + 1
                # Northern hemisphere
                target_crs = f'EPSG:326{utm_zone:02d}'
                print(f"Auto-detected target CRS: {target_crs} (UTM Zone {utm_zone}N)")
        
        # Calculate merged bounds in target CRS
        merged_bounds = None
        for dem_file in dem_files:
            with rasterio.open(dem_file) as src:
                bounds = transform_bounds(src.crs, target_crs, *src.bounds)
                
                if merged_bounds is None:
                    merged_bounds = bounds
                else:
                    merged_bounds = (
                        min(merged_bounds[0], bounds[0]),
                        min(merged_bounds[1], bounds[1]),
                        max(merged_bounds[2], bounds[2]),
                        max(merged_bounds[3], bounds[3])
                    )
        
        # Calculate output dimensions
        out_width = int((merged_bounds[2] - merged_bounds[0]) / resolution)
        out_height = int((merged_bounds[3] - merged_bounds[1]) / resolution)
        
        # Create output transform
        out_transform = from_bounds(*merged_bounds, out_width, out_height)
        
        # Initialize output array with NaN
        merged_dem = np.full((out_height, out_width), np.nan, dtype=np.float32)
        
        # Reproject each DEM into the merged array
        print(f"Reprojecting and merging {len(dem_files)} DEM files...")
        for dem_file in tqdm(dem_files, desc="Processing DEMs"):
            with rasterio.open(dem_file) as src:
                temp_dem = np.full((out_height, out_width), np.nan, dtype=np.float32)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=temp_dem,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=out_transform,
                    dst_crs=target_crs,
                    resampling=Resampling.bilinear,
                    src_nodata=src.nodata if src.nodata is not None else 0,
                    dst_nodata=np.nan
                )
                # Merge using mask
                mask = ~np.isnan(temp_dem)
                merged_dem[mask] = temp_dem[mask]
        
        metadata = {
            'crs': target_crs,
            'transform': out_transform,
            'width': out_width,
            'height': out_height,
            'bounds': merged_bounds,
            'resolution': resolution
        }
        
        return merged_dem, metadata
    
    @staticmethod
    def latlon_to_pixel(lat: float, lon: float, metadata: dict) -> Tuple[int, int]:
        """Convert lat/lon to pixel coordinates in the DEM"""
        # Transform lat/lon to target CRS
        xs, ys = warp_transform('EPSG:4326', metadata['crs'], [lon], [lat])
        x, y = xs[0], ys[0]

        # Convert to pixel coordinates
        transform = metadata['transform']
        col = int((x - transform.c) / transform.a)
        row = int((y - transform.f) / transform.e)

        return row, col

    @staticmethod
    def crop_dem_to_route(dem: np.ndarray, metadata: dict,
                          start_row: int, start_col: int,
                          end_row: int, end_col: int,
                          buffer_pixels: int = 100) -> Tuple[np.ndarray, dict, int, int, int, int]:
        """
        Crop DEM to route area plus buffer for faster processing

        Args:
            dem: Full DEM array
            metadata: DEM metadata with transform
            start_row, start_col: Start coordinates in full DEM
            end_row, end_col: End coordinates in full DEM
            buffer_pixels: Padding around route

        Returns:
            Tuple of (cropped_dem, cropped_metadata, new_start_row, new_start_col, new_end_row, new_end_col)
        """
        # Calculate bounding box with buffer
        min_row = max(0, min(start_row, end_row) - buffer_pixels)
        max_row = min(dem.shape[0], max(start_row, end_row) + buffer_pixels + 1)
        min_col = max(0, min(start_col, end_col) - buffer_pixels)
        max_col = min(dem.shape[1], max(start_col, end_col) + buffer_pixels + 1)

        # Crop DEM
        cropped_dem = dem[min_row:max_row, min_col:max_col].copy()

        # Update metadata with new transform
        old_transform = metadata['transform']
        new_x = old_transform.c + min_col * old_transform.a
        new_y = old_transform.f + min_row * old_transform.e

        new_transform = Affine(
            old_transform.a, old_transform.b, new_x,
            old_transform.d, old_transform.e, new_y
        )

        cropped_metadata = metadata.copy()
        cropped_metadata['transform'] = new_transform
        cropped_metadata['width'] = cropped_dem.shape[1]
        cropped_metadata['height'] = cropped_dem.shape[0]

        # Calculate new coordinates
        new_start_row = start_row - min_row
        new_start_col = start_col - min_col
        new_end_row = end_row - min_row
        new_end_col = end_col - min_col

        return cropped_dem, cropped_metadata, new_start_row, new_start_col, new_end_row, new_end_col
    
    @staticmethod
    def fill_nodata(dem: np.ndarray) -> np.ndarray:
        """
        Fill NoData (NaN) values in DEM
        
        Args:
            dem: DEM array with potential NaN values
        
        Returns:
            DEM array with NaN values filled
        """
        if not np.isnan(dem).any():
            return dem
        
        filled = dem.copy()
        nodata_count = np.isnan(filled).sum()
        
        # Fill with mean of valid data
        valid_mean = np.nanmean(filled)
        filled[np.isnan(filled)] = valid_mean
        
        print(f"  Filled {nodata_count} NoData pixels with mean elevation ({valid_mean:.1f}m)")
        
        return filled
