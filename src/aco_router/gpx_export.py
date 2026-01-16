"""
GPX Export Module
=================

Handles diversity filtering and GPX file generation for ACO routes.

Implements Phase 8.2, 8.3, and 8.4:
- Diversity Filtering using Jaccard Similarity
- Coordinate Transformation Pipeline (Matrix -> Projected -> WGS84)
- GPX 1.1 Artifact Generation
"""

import numpy as np
import gpxpy
import gpxpy.gpx
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from rasterio.transform import xy
from pyproj import Transformer
import logging

logger = logging.getLogger(__name__)


def jaccard_similarity(path1: List[Tuple[int, int]], path2: List[Tuple[int, int]]) -> float:
    """
    Calculate Jaccard Similarity between two paths based on node overlap.
    
    J(A, B) = |A ∩ B| / |A ∪ B|
    
    Args:
        path1: First path as list of (row, col) tuples
        path2: Second path as list of (row, col) tuples
    
    Returns:
        Jaccard similarity coefficient (0.0 to 1.0)
    """
    set1 = set(path1)
    set2 = set(path2)
    
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    
    if union == 0:
        return 0.0
    
    return intersection / union


def select_diverse_routes(
    solution_archive: List[Tuple[float, List[Tuple[int, int]]]],
    n_routes: int = 5,
    threshold: float = 0.6
) -> List[Tuple[int, float, List[Tuple[int, int]]]]:
    """
    Extract N topologically distinct routes from solution archive using greedy selection.
    
    Phase 8.2: Diversity Filtering with Jaccard Similarity
    
    Algorithm:
    1. Sort archive by cost (ascending)
    2. Select global best (R1)
    3. Iterate remaining candidates; select if J(Ci, Rselected) < threshold for all selected routes
    
    Args:
        solution_archive: Min-heap of (negative_cost, path) tuples
        n_routes: Number of distinct routes to extract (default: 5)
        threshold: Maximum Jaccard similarity allowed (default: 0.6)
    
    Returns:
        List of (rank, cost, path) tuples, sorted by cost (best first)
    """
    if not solution_archive:
        logger.warning("Solution archive is empty, cannot select diverse routes")
        return []
    
    # Convert heap to sorted list (by actual cost, ascending)
    sorted_solutions = sorted(
        [(-neg_cost, path) for neg_cost, path in solution_archive],
        key=lambda x: x[0]
    )
    
    logger.info(f"\nSelecting {n_routes} diverse routes from {len(sorted_solutions)} candidates...")
    logger.info(f"  Jaccard similarity threshold: {threshold}")
    
    selected_routes = []
    
    # Select global best (R1)
    rank = 1
    best_cost, best_path = sorted_solutions[0]
    selected_routes.append((rank, best_cost, best_path))
    logger.info(f"  Route {rank}: cost={best_cost:.1f}m (global best)")
    
    # Iterate remaining candidates
    for cost, path in sorted_solutions[1:]:
        if len(selected_routes) >= n_routes:
            break
        
        # Check distinctness against all currently selected routes
        is_distinct = True
        max_similarity = 0.0
        
        for _, _, selected_path in selected_routes:
            similarity = jaccard_similarity(path, selected_path)
            max_similarity = max(max_similarity, similarity)
            
            if similarity >= threshold:
                is_distinct = False
                break
        
        if is_distinct:
            rank = len(selected_routes) + 1
            selected_routes.append((rank, cost, path))
            logger.info(f"  Route {rank}: cost={cost:.1f}m (max similarity: {max_similarity:.3f})")
        else:
            logger.debug(f"  Rejected route (cost={cost:.1f}m, similarity={max_similarity:.3f} >= {threshold})")
    
    logger.info(f"  Selected {len(selected_routes)} distinct routes")
    
    return selected_routes


def transform_path_to_wgs84(
    path: List[Tuple[int, int]],
    transform,
    source_crs: str
) -> List[Tuple[float, float, float]]:
    """
    Transform path from matrix coordinates to WGS84 lat/lon.
    
    Phase 8.3: Coordinate Transformation Pipeline
    Matrix -> Projected -> Geodetic (WGS84)
    
    Args:
        path: List of (row, col) matrix coordinates
        transform: Rasterio affine transform from metadata
        source_crs: Source CRS (e.g., 'EPSG:32611' for UTM Zone 11N)
    
    Returns:
        List of (lat, lon, elevation) tuples in WGS84
    """
    # Step 1: Matrix to Projected coordinates
    projected_coords = []
    for row, col in path:
        x, y = xy(transform, row, col, offset='center')
        projected_coords.append((x, y))
    
    # Step 2: Projected to WGS84 (EPSG:4326)
    transformer = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
    
    wgs84_coords = []
    for x, y in projected_coords:
        lon, lat = transformer.transform(x, y)
        # For now, elevation is 0 (we'll add DEM elevation later if needed)
        wgs84_coords.append((lat, lon, 0.0))
    
    return wgs84_coords


def add_elevation_to_path(
    wgs84_path: List[Tuple[float, float, float]],
    matrix_path: List[Tuple[int, int]],
    dem: np.ndarray
) -> List[Tuple[float, float, float]]:
    """
    Add elevation data from DEM to WGS84 path coordinates.
    
    Args:
        wgs84_path: List of (lat, lon, elevation) tuples (elevation will be updated)
        matrix_path: List of (row, col) matrix coordinates
        dem: DEM array
    
    Returns:
        List of (lat, lon, elevation) tuples with actual elevations
    """
    path_with_elevation = []
    
    for (lat, lon, _), (row, col) in zip(wgs84_path, matrix_path):
        elevation = float(dem[row, col])
        path_with_elevation.append((lat, lon, elevation))
    
    return path_with_elevation


def generate_gpx_file(
    route_rank: int,
    cost: float,
    wgs84_path: List[Tuple[float, float, float]],
    output_dir: Path,
    metadata: Optional[Dict[str, Any]] = None
) -> Path:
    """
    Generate GPX 1.1 file for a route.
    
    Phase 8.4: Artifact Generation
    
    Args:
        route_rank: Route ranking (1 = best)
        cost: Route cost (total distance in meters)
        wgs84_path: List of (lat, lon, elevation) tuples in WGS84
        output_dir: Output directory for GPX files
        metadata: Optional metadata dict with algorithm parameters
    
    Returns:
        Path to generated GPX file
    """
    # Create GPX object
    gpx = gpxpy.gpx.GPX()
    
    # Add metadata
    gpx.name = f"ACO Route {route_rank}"
    gpx.description = f"Route generated by Ant Colony Optimization\n"
    gpx.description += f"Rank: {route_rank}\n"
    gpx.description += f"Cost: {cost:.1f}m ({cost/1000:.2f}km)\n"
    
    if metadata:
        gpx.description += f"\nAlgorithm Parameters:\n"
        if 'alpha' in metadata:
            gpx.description += f"  Alpha (pheromone): {metadata['alpha']}\n"
        if 'beta' in metadata:
            gpx.description += f"  Beta (heuristic): {metadata['beta']}\n"
        if 'iterations' in metadata:
            gpx.description += f"  Iterations: {metadata['iterations']}\n"
        if 'num_ants' in metadata:
            gpx.description += f"  Ants: {metadata['num_ants']}\n"
    
    # Create track
    gpx_track = gpxpy.gpx.GPXTrack()
    gpx_track.name = f"Route {route_rank}"
    gpx.tracks.append(gpx_track)
    
    # Create track segment
    gpx_segment = gpxpy.gpx.GPXTrackSegment()
    gpx_track.segments.append(gpx_segment)
    
    # Add track points
    for lat, lon, elevation in wgs84_path:
        point = gpxpy.gpx.GPXTrackPoint(
            latitude=lat,
            longitude=lon,
            elevation=elevation
        )
        gpx_segment.points.append(point)
    
    # Generate filename with semantic naming
    filename = f"route_{route_rank}_cost_{int(cost)}.gpx"
    output_path = output_dir / filename
    
    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Write GPX file
    with open(output_path, 'w') as f:
        f.write(gpx.to_xml())
    
    logger.info(f"  Generated: {output_path}")
    
    return output_path


def export_diverse_routes_to_gpx(
    solution_archive: List[Tuple[float, List[Tuple[int, int]]]],
    dem: np.ndarray,
    transform,
    source_crs: str,
    output_dir: Path,
    n_routes: int = 5,
    threshold: float = 0.6,
    metadata: Optional[Dict[str, Any]] = None
) -> List[Path]:
    """
    Complete pipeline: diversity filtering + coordinate transformation + GPX generation.
    
    Args:
        solution_archive: Solution archive from ACO solver
        dem: DEM array for elevation data
        transform: Rasterio affine transform
        source_crs: Source CRS string (e.g., 'EPSG:32611')
        output_dir: Output directory for GPX files
        n_routes: Number of diverse routes to export
        threshold: Jaccard similarity threshold
        metadata: Optional metadata for GPX files
    
    Returns:
        List of paths to generated GPX files
    """
    logger.info("\n" + "="*70)
    logger.info("EXPORTING DIVERSE ROUTES TO GPX")
    logger.info("="*70)
    
    # Step 1: Diversity filtering
    diverse_routes = select_diverse_routes(solution_archive, n_routes, threshold)
    
    if not diverse_routes:
        logger.warning("No diverse routes to export")
        return []
    
    # Step 2: Transform and export each route
    gpx_files = []
    
    logger.info("\nGenerating GPX files...")
    
    for rank, cost, matrix_path in diverse_routes:
        # Transform to WGS84
        wgs84_path = transform_path_to_wgs84(matrix_path, transform, source_crs)
        
        # Add elevation data
        wgs84_path = add_elevation_to_path(wgs84_path, matrix_path, dem)
        
        # Generate GPX file
        gpx_file = generate_gpx_file(rank, cost, wgs84_path, output_dir, metadata)
        gpx_files.append(gpx_file)
    
    logger.info(f"\n✓ Exported {len(gpx_files)} GPX files to {output_dir}")
    
    return gpx_files
