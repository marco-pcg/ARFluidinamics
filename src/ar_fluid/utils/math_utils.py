"""
Math Utilities Module

Common mathematical functions for 3D transformations and geometry.
"""

import numpy as np
from typing import Tuple


def euclidean_distance(p1: Tuple[float, ...], p2: Tuple[float, ...]) -> float:
    """
    Calculate Euclidean distance between two points.
    
    Args:
        p1: First point (any dimension)
        p2: Second point (same dimension as p1)
    
    Returns:
        Euclidean distance between the points
    """
    p1_arr = np.array(p1)
    p2_arr = np.array(p2)
    return float(np.sqrt(np.sum((p1_arr - p2_arr) ** 2)))


def normalize_vector(v: np.ndarray) -> np.ndarray:
    """
    Normalize a vector to unit length.
    
    Args:
        v: Input vector
    
    Returns:
        Normalized vector (or zero vector if input is zero)
    """
    norm = np.linalg.norm(v)
    if norm == 0:
        return v
    return v / norm


def rotation_matrix_x(angle: float) -> np.ndarray:
    """
    Create rotation matrix for rotation around X axis.
    
    Args:
        angle: Rotation angle in radians
    
    Returns:
        3x3 rotation matrix
    """
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    return np.array([
        [1, 0, 0],
        [0, cos_a, -sin_a],
        [0, sin_a, cos_a]
    ])


def rotation_matrix_y(angle: float) -> np.ndarray:
    """
    Create rotation matrix for rotation around Y axis.
    
    Args:
        angle: Rotation angle in radians
    
    Returns:
        3x3 rotation matrix
    """
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    return np.array([
        [cos_a, 0, sin_a],
        [0, 1, 0],
        [-sin_a, 0, cos_a]
    ])


def rotation_matrix_z(angle: float) -> np.ndarray:
    """
    Create rotation matrix for rotation around Z axis.
    
    Args:
        angle: Rotation angle in radians
    
    Returns:
        3x3 rotation matrix
    """
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    return np.array([
        [cos_a, -sin_a, 0],
        [sin_a, cos_a, 0],
        [0, 0, 1]
    ])


def clamp(value: float, min_val: float, max_val: float) -> float:
    """
    Clamp a value between min and max.
    
    Args:
        value: Value to clamp
        min_val: Minimum value
        max_val: Maximum value
    
    Returns:
        Clamped value
    """
    return max(min_val, min(max_val, value))


def lerp(a: float, b: float, t: float) -> float:
    """
    Linear interpolation between two values.
    
    Args:
        a: Start value
        b: End value
        t: Interpolation factor (0 to 1)
    
    Returns:
        Interpolated value
    """
    return a + (b - a) * t


def lerp_color(
    color1: Tuple[int, int, int], 
    color2: Tuple[int, int, int], 
    t: float
) -> Tuple[int, int, int]:
    """
    Linear interpolation between two RGB colors.
    
    Args:
        color1: Start color (R, G, B)
        color2: End color (R, G, B)
        t: Interpolation factor (0 to 1)
    
    Returns:
        Interpolated color as (R, G, B)
    """
    t = clamp(t, 0, 1)
    return (
        int(color1[0] + t * (color2[0] - color1[0])),
        int(color1[1] + t * (color2[1] - color1[1])),
        int(color1[2] + t * (color2[2] - color1[2])),
    )
