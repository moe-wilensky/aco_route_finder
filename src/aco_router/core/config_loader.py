"""
Configuration Loader - Phase 4.1
================================

Utilities for loading configuration from INI files and mapping to dataclasses.
"""

import configparser
import logging
from pathlib import Path
from typing import Optional
from .config import ACOConfig, RouteConstraints, DEMConfig

logger = logging.getLogger(__name__)


def load_config_from_ini(config_path: Path) -> tuple[ACOConfig, RouteConstraints, DEMConfig]:
    """
    Load configuration from INI file
    
    Args:
        config_path: Path to config.ini file
    
    Returns:
        Tuple of (ACOConfig, RouteConstraints, DEMConfig)
    """
    config = configparser.ConfigParser()
    config.read(config_path)
    
    # ACO Configuration
    aco_section = config['ACO'] if 'ACO' in config else {}
    aco_config = ACOConfig(
        alpha=aco_section.getfloat('alpha', 1.0),
        beta=aco_section.getfloat('beta', 2.5),
        rho=aco_section.getfloat('rho', 0.1),
        num_ants=aco_section.getint('num_ants', 100),
        iterations=aco_section.getint('iterations', 100),
        q_constant=aco_section.getfloat('q_constant', 1000.0),
        tau_min=aco_section.getfloat('tau_min', 0.01),
        tau_max=aco_section.getfloat('tau_max', 10.0),
        enable_dpa=aco_section.getboolean('enable_dpa', True),
        exploration_phase_end=aco_section.getfloat('exploration_phase_end', 0.3),
        exploitation_phase_start=aco_section.getfloat('exploitation_phase_start', 0.7),
        exploration_alpha=aco_section.getfloat('exploration_alpha', 0.5),
        exploration_beta=aco_section.getfloat('exploration_beta', 3.0),
        exploration_rho=aco_section.getfloat('exploration_rho', 0.5),
        exploitation_alpha=aco_section.getfloat('exploitation_alpha', 3.0),
        exploitation_beta=aco_section.getfloat('exploitation_beta', 1.5),
        exploitation_rho=aco_section.getfloat('exploitation_rho', 0.1),
        enable_backtracking=aco_section.getboolean('enable_backtracking', True),
        max_backtracks=aco_section.getint('max_backtracks', 5),
        use_multiprocessing=aco_section.getboolean('use_multiprocessing', False),
        num_processes=aco_section.getint('num_processes', None) if 'num_processes' in aco_section else None,
        use_numba=aco_section.getboolean('use_numba', True)
    )
    
    # Route Constraints
    constraints_section = config['Constraints'] if 'Constraints' in config else {}
    constraints = RouteConstraints(
        max_segment_grade=constraints_section.getfloat('max_segment_grade', 0.45),
        max_average_climb_grade=constraints_section.getfloat('max_average_climb_grade', 0.15),
        max_detour_factor=constraints_section.getfloat('max_detour_factor', 3.0),
        allow_forced_start=constraints_section.getboolean('allow_forced_start', False),
        validate_endpoints=constraints_section.getboolean('validate_endpoints', True),
        w_dist=constraints_section.getfloat('w_dist', 1.0),
        w_slope=constraints_section.getfloat('w_slope', 100.0),
        w_rough=constraints_section.getfloat('w_rough', 0.0),
        heuristic_epsilon=constraints_section.getfloat('heuristic_epsilon', 1e-6)
    )
    
    # DEM Configuration
    dem_section = config['DEM'] if 'DEM' in config else {}
    dem_config = DEMConfig(
        resolution=dem_section.getfloat('resolution', 25.0),
        target_crs=dem_section.get('target_crs', None),
        nodata_value=dem_section.getfloat('nodata_value', None) if 'nodata_value' in dem_section else None,
        buffer_pixels=dem_section.getint('buffer_pixels', 100),
        max_slope_clip=dem_section.getfloat('max_slope_clip', 5.0),
        fill_nodata=dem_section.getboolean('fill_nodata', True),
        coarse_factor=dem_section.getint('coarse_factor', 10),
        enable_multipass=dem_section.getboolean('enable_multipass', True)
    )
    
    logger.info(f"Loaded configuration from {config_path}")
    logger.info(f"  ACO: {aco_config.num_ants} ants, {aco_config.iterations} iterations")
    logger.info(f"  Constraints: max_grade={constraints.max_segment_grade}, detour={constraints.max_detour_factor}")
    
    return aco_config, constraints, dem_config
