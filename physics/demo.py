"""
SPH Fluid Simulation Demo
Standalone test for the SPH solver without hand tracking.
Run with: python -m physics.demo
"""

import taichi as ti
from physics.sph_solver import SPHSolver


def main():
    """Run standalone SPH fluid simulation demo."""
    print("=" * 50)
    print("SPH Fluid Simulation Demo")
    print("=" * 50)
    print("\nControls:")
    print("  - Arrow Keys: Change gravity direction")
    print("  - R: Reset simulation")
    print("  - +/-: Adjust container size")
    print("  - ESC: Quit")
    print("=" * 50)
    
    # Initialize solver
    num_particles = 2000
    solver = SPHSolver(num_particles=num_particles)
    
    # Create Taichi GUI
    window_size = 800
    gui = ti.GUI("SPH Fluid Demo", res=(window_size, window_size), background_color=0x1a1a2e)
    
    # Simulation state
    gravity_strength = 9.81
    gx, gy, gz = 0.0, -gravity_strength, 0.0
    
    # Container animation
    container_size = 0.8
    min_container = 0.3
    max_container = 0.9
    
    print(f"\nInitialized with {num_particles} particles")
    print("Use arrow keys to tilt gravity!\n")
    
    frame = 0
    while gui.running:
        # Handle input
        for e in gui.get_events(gui.PRESS):
            if e.key == gui.ESCAPE:
                gui.running = False
            elif e.key == 'r':
                solver.reset()
                print("Simulation reset!")
            elif e.key == gui.UP:
                gy = gravity_strength
                gx, gz = 0.0, 0.0
            elif e.key == gui.DOWN:
                gy = -gravity_strength
                gx, gz = 0.0, 0.0
            elif e.key == gui.LEFT:
                gx = -gravity_strength
                gy, gz = 0.0, 0.0
            elif e.key == gui.RIGHT:
                gx = gravity_strength
                gy, gz = 0.0, 0.0
            elif e.key == '=' or e.key == '+':
                container_size = min(container_size + 0.05, max_container)
            elif e.key == '-':
                container_size = max(container_size - 0.05, min_container)
        
        # Update solver parameters
        solver.set_gravity(gx, gy, gz)
        margin = (1.0 - container_size) / 2.0
        solver.set_bounds(margin, margin, margin, 1.0 - margin, 1.0 - margin, 1.0 - margin)
        
        # Step simulation
        solver.step()
        
        # Get particle positions
        positions = solver.get_positions_numpy()
        
        # Draw container bounds (using first 4 values for 2D display)
        bounds = solver.get_bounds()
        bmin_x, bmin_y = bounds[0], bounds[1]
        bmax_x, bmax_y = bounds[3], bounds[4]
        
        # Container edges (cyan color)
        gui.line([bmin_x, bmin_y], [bmax_x, bmin_y], color=0x00d4ff, radius=2)
        gui.line([bmax_x, bmin_y], [bmax_x, bmax_y], color=0x00d4ff, radius=2)
        gui.line([bmax_x, bmax_y], [bmin_x, bmax_y], color=0x00d4ff, radius=2)
        gui.line([bmin_x, bmax_y], [bmin_x, bmin_y], color=0x00d4ff, radius=2)
        
        # Draw particles (use only x, y for 2D display)
        positions_2d = positions[:, :2]
        gui.circles(positions_2d, radius=3, color=0x4fc3f7)
        
        # Draw gravity indicator
        center = (0.5, 0.95)
        arrow_len = 0.03
        arrow_end = (center[0] + gx / gravity_strength * arrow_len, 
                     center[1] + gy / gravity_strength * arrow_len)
        gui.line(center, arrow_end, color=0xffeb3b, radius=3)
        gui.circle(center, radius=5, color=0xffeb3b)
        
        # Show info
        gui.text(f"Particles: {num_particles}", pos=(0.02, 0.98), color=0xffffff)
        gui.text(f"Gravity: ({gx:.1f}, {gy:.1f})", pos=(0.02, 0.94), color=0xffeb3b)
        gui.text("Arrow keys: gravity | R: reset | +/-: container", pos=(0.02, 0.02), color=0x888888)
        
        gui.show()
        frame += 1
    
    print("\nDemo ended!")


if __name__ == "__main__":
    main()
