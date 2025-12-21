"""
Settings Module

Centralized configuration using dataclasses for type safety.
Loads from sph_config.json and environment variables.
"""

import json
import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class VisualSettings:
    """Visual rendering settings for particles and cube."""
    
    velocity_color: bool = False
    color_slow: List[int] = field(default_factory=lambda: [50, 150, 255])
    color_fast: List[int] = field(default_factory=lambda: [255, 100, 50])
    velocity_scale: float = 2.0
    transparent_faces: bool = False
    face_opacity: float = 0.3
    face_color: List[int] = field(default_factory=lambda: [200, 220, 255])
    fake_lighting: bool = False
    light_intensity: float = 0.5
    particle_radius: int = 1
    
    @classmethod
    def from_dict(cls, data: dict) -> "VisualSettings":
        """Create VisualSettings from a dictionary."""
        return cls(
            velocity_color=data.get("velocity_color", False),
            color_slow=data.get("color_slow", [50, 150, 255]),
            color_fast=data.get("color_fast", [255, 100, 50]),
            velocity_scale=data.get("velocity_scale", 2.0),
            transparent_faces=data.get("transparent_faces", False),
            face_opacity=data.get("face_opacity", 0.3),
            face_color=data.get("face_color", [200, 220, 255]),
            fake_lighting=data.get("fake_lighting", False),
            light_intensity=data.get("light_intensity", 0.5),
            particle_radius=data.get("particle_radius", 1),
        )
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "velocity_color": self.velocity_color,
            "color_slow": self.color_slow,
            "color_fast": self.color_fast,
            "velocity_scale": self.velocity_scale,
            "transparent_faces": self.transparent_faces,
            "face_opacity": self.face_opacity,
            "face_color": self.face_color,
            "fake_lighting": self.fake_lighting,
            "light_intensity": self.light_intensity,
            "particle_radius": self.particle_radius,
        }


@dataclass
class Settings:
    """Main simulation settings."""
    
    # Physics parameters
    mu: float = 1000.0          # Viscosity coefficient
    k: float = 400.0            # Pressure stiffness
    dt: float = 0.0003          # Time step
    substeps: int = 30          # Substeps per frame
    damping: float = 0.8        # Boundary damping
    h: float = 0.020            # Kernel radius
    rho0: float = 1000.0        # Rest density
    num_particles: int = 3000   # Particle count
    
    # Visual settings
    visual: VisualSettings = field(default_factory=VisualSettings)
    
    # Camera settings
    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    
    # Cube settings
    initial_cube_x: int = 640
    initial_cube_y: int = 360
    initial_cube_scale: int = 220
    min_scale: int = 100
    max_scale: int = 400
    initial_rotation_x: float = 0.4
    initial_rotation_y: float = 0.2
    
    # Gravity
    gravity_strength: float = 15.0
    
    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        """Create Settings from a dictionary."""
        visual_data = data.get("visual", {})
        visual = VisualSettings.from_dict(visual_data)
        
        return cls(
            mu=data.get("mu", 1000.0),
            k=data.get("k", 400.0),
            dt=data.get("dt", 0.0003),
            substeps=data.get("substeps", 30),
            damping=data.get("damping", 0.8),
            h=data.get("h", 0.020),
            rho0=data.get("rho0", 1000.0),
            num_particles=data.get("num_particles", 3000),
            visual=visual,
            camera_index=data.get("camera_index", 0),
            camera_width=data.get("camera_width", 1280),
            camera_height=data.get("camera_height", 720),
            gravity_strength=data.get("gravity_strength", 15.0),
        )
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "mu": self.mu,
            "k": self.k,
            "dt": self.dt,
            "substeps": self.substeps,
            "damping": self.damping,
            "h": self.h,
            "rho0": self.rho0,
            "num_particles": self.num_particles,
            "visual": self.visual.to_dict(),
        }


def get_config_path() -> str:
    """Get the path to the configuration file."""
    # First check environment variable
    env_path = os.environ.get("AR_FLUID_CONFIG")
    if env_path and os.path.exists(env_path):
        return env_path
    
    # Then check relative to current working directory
    cwd_path = os.path.join(os.getcwd(), "physics", "sph_config.json")
    if os.path.exists(cwd_path):
        return cwd_path
    
    # Then check relative to this file (for package installs)
    pkg_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
        "physics", "sph_config.json"
    )
    if os.path.exists(pkg_path):
        return pkg_path
    
    return ""


def load_settings(config_path: Optional[str] = None) -> Settings:
    """
    Load settings from JSON configuration file.
    
    Args:
        config_path: Optional path to config file. If not provided,
                     searches default locations.
    
    Returns:
        Settings object with loaded or default values.
    """
    if config_path is None:
        config_path = get_config_path()
    
    if config_path and os.path.exists(config_path):
        try:
            with open(config_path, 'r') as f:
                data = json.load(f)
            return Settings.from_dict(data)
        except (json.JSONDecodeError, IOError) as e:
            print(f"Warning: Could not load config from {config_path}: {e}")
    
    return Settings()


def save_settings(settings: Settings, config_path: Optional[str] = None) -> bool:
    """
    Save settings to JSON configuration file.
    
    Args:
        settings: Settings object to save
        config_path: Path to save to. If not provided, uses default location.
    
    Returns:
        True if save was successful, False otherwise.
    """
    if config_path is None:
        config_path = get_config_path()
        if not config_path:
            config_path = os.path.join(os.getcwd(), "physics", "sph_config.json")
    
    try:
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        with open(config_path, 'w') as f:
            json.dump(settings.to_dict(), f, indent=2)
        return True
    except IOError as e:
        print(f"Error saving config to {config_path}: {e}")
        return False
