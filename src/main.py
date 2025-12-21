"""
AR Fluid Simulation - Main Entry Point

This is the new modular entry point for the AR Fluid Simulation.
It uses the refactored Application class from src/ar_fluid/.

For the legacy monolithic version, run the original main.py in the project root.
"""

import sys
import os

# Add the src directory to the path
src_dir = os.path.join(os.path.dirname(__file__), '..')
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

# Also add project root for physics/vision imports
project_root = os.path.dirname(os.path.dirname(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from ar_fluid.app import Application, main


if __name__ == "__main__":
    main()
