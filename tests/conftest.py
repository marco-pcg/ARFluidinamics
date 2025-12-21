"""
Pytest configuration and fixtures for AR Fluid Simulation tests.
"""

import pytest
import sys
import os

# Add src and project root to path for imports
project_root = os.path.dirname(os.path.dirname(__file__))
src_dir = os.path.join(project_root, 'src')

if src_dir not in sys.path:
    sys.path.insert(0, src_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)


@pytest.fixture
def sample_settings():
    """Provide sample settings for testing."""
    from ar_fluid.config import Settings, VisualSettings
    
    return Settings(
        num_particles=100,
        mu=1000.0,
        k=400.0,
        dt=0.0003,
        visual=VisualSettings()
    )
