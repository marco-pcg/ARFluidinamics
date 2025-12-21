"""
FluidLab - SPH 3D Parameter Tuner
Interactive tool with 3D visualization using Taichi GGUI.
Uses sliders for parameter adjustment.
Run with: python physics/tuner.py
"""

import taichi as ti
import json
import os
import numpy as np

# Initialize Taichi
ti.init(arch=ti.gpu)

from sph_solver import SPHSolver3D

# Config file path
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "sph_config.json")


def load_config() -> dict:
    """Load config from JSON file if exists."""
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, 'r') as f:
            return json.load(f)
    return {}


def save_config(params: dict):
    """Save config to JSON file."""
    with open(CONFIG_PATH, 'w') as f:
        json.dump(params, f, indent=2)
    print(f"Config saved to: {CONFIG_PATH}")


def main():
    """Run the 3D parameter tuner with GGUI visualization."""
    print("=" * 50)
    print("FluidLab - SPH 3D Parameter Tuner")
    print("=" * 50)
    print("\nControls:")
    print("  - Use sliders in the GUI panel")
    print("  - Mouse drag (left button): Rotate camera")
    print("  - Scroll: Zoom in/out")
    print("  - Arrow keys: Tilt gravity")
    print("  - ESC: Quit")
    print("=" * 50)
    
    # Initialize solver - load num_particles from config
    config = load_config()
    num_particles = config.get("num_particles", 3000)
    solver = SPHSolver3D(num_particles=num_particles)
    
    # Create GGUI window
    window = ti.ui.Window("FluidLab", (1280, 720), vsync=True)
    canvas = window.get_canvas()
    scene = window.get_scene()
    camera = ti.ui.Camera()
    
    # Camera initial position
    camera.position(1.5, 1.0, 1.5)
    camera.lookat(0.5, 0.4, 0.5)
    camera.up(0, 1, 0)
    camera.fov(60)
    
    # Load existing config
    existing = load_config()
    
    # Gravity control
    gx, gy, gz = 0.0, -15.0, 0.0
    
    # Particle visual size
    particle_radius = 0.008
    
    print(f"\nInitialized with {num_particles} particles")
    print("Use the sliders on the left panel to adjust parameters!\n")
    
    frame = 0
    while window.running:
        # Handle keyboard input for gravity and special keys
        if window.get_event(ti.ui.PRESS):
            if window.event.key == ti.ui.ESCAPE:
                break
            elif window.event.key == ti.ui.UP:
                gy = 15.0
                gx, gz = 0, 0
            elif window.event.key == ti.ui.DOWN:
                gy = -15.0
                gx, gz = 0, 0
            elif window.event.key == ti.ui.LEFT:
                gx = -15.0
                gy, gz = 0, 0
            elif window.event.key == ti.ui.RIGHT:
                gx = 15.0
                gy, gz = 0, 0
        
        # Apply gravity
        solver.set_gravity(gx, gy, gz)
        
        # Step simulation
        solver.step()
        
        # Update camera (orbital control via mouse)
        camera.track_user_inputs(window, movement_speed=0.03, hold_key=ti.ui.LMB)
        scene.set_camera(camera)
        
        # Set up lighting
        scene.ambient_light((0.3, 0.3, 0.4))
        scene.point_light(pos=(2, 2, 2), color=(1, 1, 1))
        scene.point_light(pos=(-1, 1, 0), color=(0.5, 0.5, 0.6))
        
        # Draw particles as spheres
        scene.particles(solver.positions, radius=particle_radius, color=(0.3, 0.6, 1.0))
        
        # Render scene
        canvas.scene(scene)
        
        # ========== GUI PANEL WITH SLIDERS ==========
        window.GUI.begin("FluidLab", 0.01, 0.01, 0.32, 0.98)
        
        window.GUI.text("== PARAMETERS ==")
        window.GUI.text("")
        
        # Viscosity slider
        solver.mu = window.GUI.slider_float("Viscosity (mu)", solver.mu, 10.0, 500.0)
        
        # Pressure slider
        solver.k = window.GUI.slider_float("Pressure (k)", solver.k, 20.0, 800.0)
        
        # Timestep slider (minimum 0.00015 to prevent freeze)
        solver.dt = window.GUI.slider_float("Timestep (dt)", solver.dt, 0.00015, 0.0008)
        solver.dt = max(solver.dt, 0.00015)  # Safety clamp
        
        # Substeps slider
        solver.substeps = int(window.GUI.slider_float("Substeps", float(solver.substeps), 2.0, 15.0))
        
        # Damping slider
        solver.damping = window.GUI.slider_float("Damping", solver.damping, 0.1, 0.9)
        
        # Particle size slider
        particle_radius = window.GUI.slider_float("Particle Size", particle_radius, 0.002, 0.02)
        
        window.GUI.text("")
        window.GUI.text("== GRAVITY ==")
        window.GUI.text(f"Direction: ({gx:.1f}, {gy:.1f}, {gz:.1f})")
        window.GUI.text("Use Arrow Keys to change")
        
        window.GUI.text("")
        window.GUI.text("== ACTIONS ==")
        
        # Save button
        if window.GUI.button("Save Config"):
            config = {
                "mu": solver.mu,
                "k": solver.k,
                "dt": solver.dt,
                "substeps": solver.substeps,
                "damping": solver.damping,
                "h": solver.h,
                "rho0": solver.rho0,
            }
            save_config(config)
        
        # Reset button
        if window.GUI.button("Reset Simulation"):
            solver.reset()
            print("Simulation reset!")
        
        window.GUI.text("")
        window.GUI.text(f"Particles: {num_particles}")
        window.GUI.text("Drag mouse to rotate camera")
        
        window.GUI.end()
        
        window.show()
        frame += 1
    
    print("\nTuner closed!")


if __name__ == "__main__":
    main()
