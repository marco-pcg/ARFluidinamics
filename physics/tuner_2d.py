"""
FluidLab 2D - SPH Parameter Tuner
Interactive tool to adjust SPH parameters in real-time and save to config file.
Run with: python physics/tuner_2d.py
"""

import cv2
import json
import os
import numpy as np
import taichi as ti
from sph_solver import SPHSolver

# Config file path
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "sph_config.json")

# Default parameter ranges (min, max, default, scale_factor)
# Scale factor converts trackbar int (0-1000) to actual value
PARAM_RANGES = {
    "h":       (10, 50, 25, 0.001),      # 0.01 - 0.05, default 0.025
    "rho0":    (100, 800, 300, 1.0),     # 100 - 800, default 300
    "k":       (50, 800, 200, 1.0),      # 50 - 800, default 200
    "mu":      (20, 400, 100, 1.0),      # 20 - 400, default 100
    "dt":      (1, 10, 2, 0.0001),       # 0.0001 - 0.001, default 0.0002
    "substeps": (2, 15, 8, 1.0),         # 2 - 15, default 8
    "damping": (10, 90, 30, 0.01),       # 0.1 - 0.9, default 0.3
}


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


def get_param_value(trackbar_val: int, param_name: str) -> float:
    """Convert trackbar value to actual parameter value."""
    _, _, _, scale = PARAM_RANGES[param_name]
    return trackbar_val * scale


def set_trackbar_from_value(value: float, param_name: str) -> int:
    """Convert actual value to trackbar position."""
    _, _, _, scale = PARAM_RANGES[param_name]
    return int(value / scale)


def main():
    """Run the parameter tuner."""
    print("=" * 50)
    print("FluidLab 2D - SPH Parameter Tuner")
    print("=" * 50)
    print("\nControls:")
    print("  - Adjust sliders to modify fluid behavior")
    print("  - S: Save current parameters to config")
    print("  - L: Load parameters from config")
    print("  - R: Reset to defaults")
    print("  - Q/ESC: Quit")
    print("=" * 50)
    
    # Create window
    window_name = "FluidLab 2D"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1000, 700)
    
    # Load existing config or use defaults
    existing_config = load_config()
    
    # Create trackbars
    current_params = {}
    for param, (min_val, max_val, default, scale) in PARAM_RANGES.items():
        # Use existing config value or default
        if param in existing_config:
            initial = set_trackbar_from_value(existing_config[param], param)
        else:
            initial = default
        
        cv2.createTrackbar(param, window_name, initial, max_val, lambda x: None)
        cv2.setTrackbarMin(param, window_name, min_val)
        current_params[param] = get_param_value(initial, param)
    
    # Initialize solver with current params
    print("\nInitializing physics engine...")
    solver = SPHSolver(num_particles=1500)
    
    # Apply loaded params
    apply_params_to_solver(solver, current_params)
    
    print("Ready! Adjust sliders to tune the fluid.\n")
    
    # Simulation loop
    frame_count = 0
    while True:
        # Read trackbar values
        for param in PARAM_RANGES.keys():
            trackbar_val = cv2.getTrackbarPos(param, window_name)
            current_params[param] = get_param_value(trackbar_val, param)
        
        # Apply parameters to solver (some need special handling)
        apply_params_to_solver(solver, current_params)
        
        # Step simulation
        solver.step()
        
        # Get positions for rendering
        positions = solver.get_positions_numpy()
        bounds = solver.get_bounds()
        
        # Create visualization frame
        frame = create_visualization(positions, bounds, current_params, frame_count)
        
        # Show frame
        cv2.imshow(window_name, frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q') or key == 27:  # Q or ESC
            break
        elif key == ord('s'):
            save_config(current_params)
        elif key == ord('l'):
            loaded = load_config()
            if loaded:
                for param, value in loaded.items():
                    if param in PARAM_RANGES:
                        trackbar_pos = set_trackbar_from_value(value, param)
                        cv2.setTrackbarPos(param, window_name, trackbar_pos)
                print("Config loaded!")
        elif key == ord('r'):
            # Reset to defaults
            for param, (_, _, default, _) in PARAM_RANGES.items():
                cv2.setTrackbarPos(param, window_name, default)
            solver.reset()
            print("Reset to defaults!")
        
        frame_count += 1
    
    cv2.destroyAllWindows()
    print("\nTuner closed!")


def apply_params_to_solver(solver: SPHSolver, params: dict):
    """Apply current parameter values to the solver."""
    # These can be changed dynamically
    solver.mu = params["mu"]
    solver.k = params["k"]
    solver.dt = params["dt"]
    solver.substeps = int(params["substeps"])
    
    # Note: h, rho0 would require reinitializing particles
    # For real-time tuning, we just display their values


def create_visualization(positions: np.ndarray, bounds: tuple, 
                         params: dict, frame: int) -> np.ndarray:
    """Create visualization frame with particles and parameter info."""
    # Create dark background
    img = np.zeros((700, 1000, 3), dtype=np.uint8)
    img[:] = (30, 30, 35)  # Dark gray
    
    # Simulation area (left side)
    sim_x, sim_y = 50, 50
    sim_w, sim_h = 500, 500
    
    # Draw simulation boundary
    cv2.rectangle(img, (sim_x, sim_y), (sim_x + sim_w, sim_y + sim_h), 
                  (60, 60, 65), -1)
    
    # Draw container bounds
    min_x, min_y, max_x, max_y = bounds
    pt1 = (sim_x + int(min_x * sim_w), sim_y + int(min_y * sim_h))
    pt2 = (sim_x + int(max_x * sim_w), sim_y + int(max_y * sim_h))
    cv2.rectangle(img, pt1, pt2, (0, 255, 255), 2)
    
    # Draw particles
    for pos in positions:
        px = sim_x + int(pos[0] * sim_w)
        py = sim_y + int(pos[1] * sim_h)
        
        if sim_x <= px < sim_x + sim_w and sim_y <= py < sim_y + sim_h:
            cv2.circle(img, (px, py), 2, (255, 180, 50), -1)
    
    # Parameter panel (right side)
    panel_x = 580
    cv2.putText(img, "Current Values", (panel_x, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    y_offset = 80
    param_labels = {
        "h": "Smoothing (h)",
        "rho0": "Rest Density",
        "k": "Pressure (k)",
        "mu": "Viscosity (mu)",
        "dt": "Time Step (dt)",
        "substeps": "Substeps",
        "damping": "Wall Damping",
    }
    
    for param, label in param_labels.items():
        value = params[param]
        if param in ["h", "dt", "damping"]:
            text = f"{label}: {value:.4f}"
        else:
            text = f"{label}: {value:.1f}"
        
        cv2.putText(img, text, (panel_x, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        y_offset += 35
    
    # Instructions
    y_offset = sim_y + sim_h + 40
    instructions = [
        "S: Save config  |  L: Load config  |  R: Reset  |  Q: Quit",
        f"Particles: {len(positions)}  |  Frame: {frame}"
    ]
    
    for i, text in enumerate(instructions):
        cv2.putText(img, text, (sim_x, y_offset + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    
    # Config path
    cv2.putText(img, f"Config: {CONFIG_PATH}", (sim_x, y_offset + 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
    
    return img


if __name__ == "__main__":
    main()
