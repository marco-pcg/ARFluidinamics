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
    gravity_strength = 15.0
    
    # Particle visual settings
    particle_radius = 0.008
    particle_r, particle_g, particle_b = 0.3, 0.6, 1.0  # Default blue color
    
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
        
        # Draw particles as spheres with dynamic color
        scene.particles(solver.positions, radius=particle_radius, color=(particle_r, particle_g, particle_b))
        
        # Render scene
        canvas.scene(scene)
        
        # ========== GUI PANEL WITH SLIDERS ==========
        window.GUI.begin("FluidLab", 0.01, 0.01, 0.35, 0.98)
        
        window.GUI.text("== PHYSICS ==")
        window.GUI.text("")
        
        # Viscosity slider
        solver.mu = window.GUI.slider_float("Viscosity (mu)", solver.mu, 10.0, 2000.0)
        
        # Pressure slider
        solver.k = window.GUI.slider_float("Pressure (k)", solver.k, 20.0, 1000.0)
        
        # Timestep slider (minimum 0.00015 to prevent freeze)
        solver.dt = window.GUI.slider_float("Timestep (dt)", solver.dt, 0.0001, 0.001)
        solver.dt = max(solver.dt, 0.0001)  # Safety clamp
        
        # Substeps slider
        solver.substeps = int(window.GUI.slider_float("Substeps", float(solver.substeps), 2.0, 50.0))
        
        # Damping slider
        solver.damping = window.GUI.slider_float("Damping", solver.damping, 0.1, 0.99)
        
        # Kernel radius (h) - display only, requires restart
        window.GUI.text(f"Kernel (h): {solver.h:.3f}")
        
        # Rest density - display only
        window.GUI.text(f"Rest Density: {solver.rho0:.0f}")
        
        window.GUI.text("")
        window.GUI.text("== GRAVITY ==")
        
        # Gravity strength slider
        gravity_strength = window.GUI.slider_float("Gravity Strength", abs(gy) if gy != 0 else 15.0, 0.0, 30.0)
        
        window.GUI.text(f"Direction: ({gx:.1f}, {gy:.1f}, {gz:.1f})")
        window.GUI.text("Arrow Keys to change direction")
        
        # Apply gravity with current strength
        if gy < 0:
            gy = -gravity_strength
        elif gy > 0:
            gy = gravity_strength
        if gx < 0:
            gx = -gravity_strength
        elif gx > 0:
            gx = gravity_strength
        
        window.GUI.text("")
        window.GUI.text("== VISUAL ==")
        
        # Particle size slider
        particle_radius = window.GUI.slider_float("Particle Size", particle_radius, 0.002, 0.025)
        
        # Particle color (RGB sliders)
        particle_r = window.GUI.slider_float("Color R", particle_r, 0.0, 1.0)
        particle_g = window.GUI.slider_float("Color G", particle_g, 0.0, 1.0)
        particle_b = window.GUI.slider_float("Color B", particle_b, 0.0, 1.0)
        
        window.GUI.text("")
        window.GUI.text("== ACTIONS ==")
        
        # Save button
        if window.GUI.button("Save Config"):
            visual_config = {
                "velocity_color": False,
                "color_slow": [int(particle_r * 255), int(particle_g * 255), int(particle_b * 255)],
                "color_fast": [255, 100, 50],
                "velocity_scale": 2.0,
                "transparent_faces": True,
                "face_opacity": 0.3,
                "face_color": [200, 220, 255],
                "fake_lighting": True,
                "light_intensity": 0.5,
                "particle_radius": int(particle_radius * 500)
            }
            config = {
                "mu": solver.mu,
                "k": solver.k,
                "dt": solver.dt,
                "substeps": solver.substeps,
                "damping": solver.damping,
                "h": solver.h,
                "rho0": solver.rho0,
                "num_particles": num_particles,
                "visual": visual_config
            }
            save_config(config)
        
        # Reset button
        if window.GUI.button("Reset Simulation"):
            solver.reset()
            print("Simulation reset!")
        
        window.GUI.text("")
        window.GUI.text(f"Particles: {num_particles}")
        window.GUI.text(f"Frame: {frame}")
        window.GUI.text("")
        window.GUI.text("Mouse: Rotate camera")
        window.GUI.text("ESC: Quit")
        
        window.GUI.end()
        
        window.show()
        frame += 1
    
    print("\nTuner closed!")


if __name__ == "__main__":
    main()
