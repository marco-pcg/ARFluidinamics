"""
Tests for utility functions.
"""

import pytest
import numpy as np


class TestMathUtils:
    """Tests for math utility functions."""
    
    def test_euclidean_distance_2d(self):
        """Test Euclidean distance for 2D points."""
        from ar_fluid.utils import euclidean_distance
        
        dist = euclidean_distance((0, 0), (3, 4))
        assert dist == pytest.approx(5.0)
    
    def test_euclidean_distance_3d(self):
        """Test Euclidean distance for 3D points."""
        from ar_fluid.utils import euclidean_distance
        
        dist = euclidean_distance((0, 0, 0), (1, 1, 1))
        assert dist == pytest.approx(np.sqrt(3))
    
    def test_euclidean_distance_same_point(self):
        """Test distance between same point is zero."""
        from ar_fluid.utils import euclidean_distance
        
        dist = euclidean_distance((5, 5), (5, 5))
        assert dist == 0.0
    
    def test_rotation_matrix_x(self):
        """Test X rotation matrix."""
        from ar_fluid.utils.math_utils import rotation_matrix_x
        
        # No rotation should be identity
        rot = rotation_matrix_x(0)
        assert np.allclose(rot, np.eye(3))
    
    def test_rotation_matrix_y(self):
        """Test Y rotation matrix."""
        from ar_fluid.utils.math_utils import rotation_matrix_y
        
        # No rotation should be identity
        rot = rotation_matrix_y(0)
        assert np.allclose(rot, np.eye(3))
    
    def test_normalize_vector(self):
        """Test vector normalization."""
        from ar_fluid.utils.math_utils import normalize_vector
        
        v = np.array([3.0, 4.0, 0.0])
        normalized = normalize_vector(v)
        
        assert np.linalg.norm(normalized) == pytest.approx(1.0)
        assert normalized[0] == pytest.approx(0.6)
        assert normalized[1] == pytest.approx(0.8)
    
    def test_normalize_zero_vector(self):
        """Test normalizing zero vector returns zero."""
        from ar_fluid.utils.math_utils import normalize_vector
        
        v = np.array([0.0, 0.0, 0.0])
        normalized = normalize_vector(v)
        
        assert np.allclose(normalized, [0, 0, 0])
