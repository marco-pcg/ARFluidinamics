"""
Configuration Module

Centralized configuration management for AR Fluid Simulation.
Loads settings from JSON files and environment variables.
"""

from ar_fluid.config.settings import Settings, VisualSettings, load_settings

__all__ = ["Settings", "VisualSettings", "load_settings"]
