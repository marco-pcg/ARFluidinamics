"""
Tests for the configuration module.
"""

import pytest


class TestVisualSettings:
    """Tests for VisualSettings dataclass."""
    
    def test_default_values(self):
        """Test that default values are correctly set."""
        from ar_fluid.config import VisualSettings
        
        settings = VisualSettings()
        
        assert settings.velocity_color is False
        assert settings.particle_radius == 1
        assert settings.face_opacity == 0.3
        assert len(settings.color_slow) == 3
        assert len(settings.color_fast) == 3
    
    def test_from_dict(self):
        """Test creating VisualSettings from dictionary."""
        from ar_fluid.config import VisualSettings
        
        data = {
            "velocity_color": True,
            "particle_radius": 3,
            "color_slow": [100, 100, 100]
        }
        
        settings = VisualSettings.from_dict(data)
        
        assert settings.velocity_color is True
        assert settings.particle_radius == 3
        assert settings.color_slow == [100, 100, 100]
    
    def test_to_dict(self):
        """Test converting VisualSettings to dictionary."""
        from ar_fluid.config import VisualSettings
        
        settings = VisualSettings(velocity_color=True, particle_radius=5)
        data = settings.to_dict()
        
        assert data["velocity_color"] is True
        assert data["particle_radius"] == 5


class TestSettings:
    """Tests for Settings dataclass."""
    
    def test_default_values(self):
        """Test that default values are correctly set."""
        from ar_fluid.config import Settings
        
        settings = Settings()
        
        assert settings.num_particles == 3000
        assert settings.mu == 1000.0
        assert settings.k == 400.0
        assert settings.dt == 0.0003
        assert settings.substeps == 30
    
    def test_from_dict(self):
        """Test creating Settings from dictionary."""
        from ar_fluid.config import Settings
        
        data = {
            "num_particles": 5000,
            "mu": 500.0,
            "visual": {"velocity_color": True}
        }
        
        settings = Settings.from_dict(data)
        
        assert settings.num_particles == 5000
        assert settings.mu == 500.0
        assert settings.visual.velocity_color is True
    
    def test_to_dict(self):
        """Test converting Settings to dictionary."""
        from ar_fluid.config import Settings
        
        settings = Settings(num_particles=1000)
        data = settings.to_dict()
        
        assert data["num_particles"] == 1000
        assert "visual" in data
