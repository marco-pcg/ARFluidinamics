"""
Application Module

Main application class that orchestrates all components of the AR Fluid Simulation.
"""

import cv2
import sys
import numpy as np
from typing import Optional

from ar_fluid.config import Settings, load_settings
from ar_fluid.rendering.renderer import CubeRenderer, ParticleRenderer
from ar_fluid.rendering.ui_overlay import UIOverlay


class Application:
    """
    Main AR Fluid Simulation application.
    
    Orchestrates hand tracking, physics simulation, and rendering.
    """
    
    def __init__(self, settings: Optional[Settings] = None):
        """
        Initialize the application.
        
        Args:
            settings: Optional settings object. If not provided, loads from config file.
        """
        self.settings = settings or load_settings()
        
        # Components (lazy initialized)
        self._cap = None
        self._tracker = None
        self._solver = None
        self._cube_renderer = None
        self._particle_renderer = None
        self._ui_overlay = None
        
        # State
        self.cube_x = self.settings.initial_cube_x
        self.cube_y = self.settings.initial_cube_y
        self.cube_scale = self.settings.initial_cube_scale
        self.rotation_x = self.settings.initial_rotation_x
        self.rotation_y = self.settings.initial_rotation_y
        
        # Hand tracking state
        self.hand1_handle = -1
        self.hand2_handle = -1
        self.grab_offset_x = 0
        self.grab_offset_y = 0
        self.grab_start_rot_x = 0
        self.grab_start_rot_y = 0
        self.grab_start_finger_x = 0
        self.grab_start_finger_y = 0
        self.is_rotating = False
        self.initial_hand_distance = 0
        self.initial_scale = 0
        self.is_paused = False
        
        self._running = False
    
    def _init_camera(self):
        """Initialize webcam capture."""
        self._cap = cv2.VideoCapture(self.settings.camera_index)
        if not self._cap.isOpened():
            raise RuntimeError("Could not open webcam")
        
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.camera_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.camera_height)
    
    def _init_tracker(self):
        """Initialize hand tracker."""
        # Import here to avoid circular imports and allow lazy loading
        import sys
        import os
        
        # Add parent directories to path for imports
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        
        from vision.hand_tracker import HandTracker
        self._tracker = HandTracker(max_hands=2)
    
    def _init_physics(self):
        """Initialize physics solver."""
        import sys
        import os
        
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        
        from physics.sph_solver import SPHSolver3D
        self._solver = SPHSolver3D(num_particles=self.settings.num_particles)
    
    def _init_rendering(self):
        """Initialize rendering components."""
        self._cube_renderer = CubeRenderer()
        self._particle_renderer = ParticleRenderer(self._cube_renderer)
        self._ui_overlay = UIOverlay()
    
    def initialize(self):
        """Initialize all components."""
        print("=" * 50)
        print("AR Fluid Simulation 3D")
        print("=" * 50)
        print("\nControls:")
        print("  - ONE HAND: Touch handle + drag = Move")
        print("  - ONE HAND: Pinch + handle = Rotate")
        print("  - TWO HANDS: Grab 2 handles = Scale (expand/contract)")
        print("  - Press 'P' to pause/resume | 'R' to reset | 'Q' to quit")
        print("=" * 50)
        
        self._init_camera()
        print("\nInitializing hand tracker...")
        self._init_tracker()
        
        print("Initializing 3D physics engine...")
        self._init_physics()
        print(f"   Particles: {self.settings.num_particles}")
        
        self._init_rendering()
        
        visual = self.settings.visual
        print(f"   Visual effects: velocity_color={visual.velocity_color}, "
              f"transparent_faces={visual.transparent_faces}")
        print("Ready! Use ONE or TWO hands to control!\n")
    
    def reset(self):
        """Reset simulation to initial state."""
        self._solver.reset()
        self.is_paused = False
        self.rotation_x = self.settings.initial_rotation_x
        self.rotation_y = self.settings.initial_rotation_y
        self.cube_x = self.settings.initial_cube_x
        self.cube_y = self.settings.initial_cube_y
        self.cube_scale = self.settings.initial_cube_scale
        self.hand1_handle = -1
        self.hand2_handle = -1
        self.initial_hand_distance = 0
        print("Reset!")

    def toggle_pause(self):
        """Pause or resume the physics simulation."""
        self.is_paused = not self.is_paused
        print("Paused." if self.is_paused else "Resumed.")
    
    def _process_hands(self, hand_data_list, handles, frame_size):
        """Process hand input and update cube state."""
        w, h = frame_size
        
        # Get finger positions for each hand
        fingers = []
        for hand_data in hand_data_list:
            index_tip = hand_data.landmarks[8]
            finger_x = int(index_tip[0] * w)
            finger_y = int(index_tip[1] * h)
            pinch = hand_data.pinch_distance
            is_pinching = pinch < 0.06
            fingers.append((finger_x, finger_y, is_pinching))
        
        num_hands = len(fingers)
        
        if num_hands == 0:
            self.hand1_handle = -1
            self.hand2_handle = -1
        
        elif num_hands == 1:
            finger_x, finger_y, is_pinching = fingers[0]
            self.hand2_handle = -1
            
            if self.hand1_handle == -1:
                closest, dist = self._cube_renderer.find_closest_handle(
                    (finger_x, finger_y), handles, threshold=40
                )
                if closest >= 0 and dist < 30:
                    self.hand1_handle = closest
                    self.grab_offset_x = self.cube_x - finger_x
                    self.grab_offset_y = self.cube_y - finger_y
                    self.grab_start_rot_x = self.rotation_x
                    self.grab_start_rot_y = self.rotation_y
                    self.grab_start_finger_x = finger_x
                    self.grab_start_finger_y = finger_y
                    self.is_rotating = is_pinching
            else:
                if is_pinching:
                    self.is_rotating = True
                    dx = finger_x - self.grab_start_finger_x
                    dy = finger_y - self.grab_start_finger_y
                    self.rotation_y = self.grab_start_rot_y + dx * 0.005
                    self.rotation_x = self.grab_start_rot_x + dy * 0.005
                else:
                    self.is_rotating = False
                    self.cube_x = finger_x + self.grab_offset_x
                    self.cube_y = finger_y + self.grab_offset_y
                
                dist_to_handle = np.sqrt(
                    (finger_x - handles[self.hand1_handle][0])**2 +
                    (finger_y - handles[self.hand1_handle][1])**2
                )
                if dist_to_handle > 100:
                    self.hand1_handle = -1
        
        elif num_hands >= 2:
            finger1_x, finger1_y, _ = fingers[0]
            finger2_x, finger2_y, _ = fingers[1]
            
            # Check release conditions
            if self.hand1_handle >= 0:
                dist1 = np.sqrt(
                    (finger1_x - handles[self.hand1_handle][0])**2 +
                    (finger1_y - handles[self.hand1_handle][1])**2
                )
                if dist1 > 80:
                    self.hand1_handle = -1
                    self.initial_hand_distance = 0
            
            if self.hand2_handle >= 0:
                dist2 = np.sqrt(
                    (finger2_x - handles[self.hand2_handle][0])**2 +
                    (finger2_y - handles[self.hand2_handle][1])**2
                )
                if dist2 > 80:
                    self.hand2_handle = -1
                    self.initial_hand_distance = 0
            
            # Try grab handles
            if self.hand1_handle == -1:
                closest1, dist1 = self._cube_renderer.find_closest_handle(
                    (finger1_x, finger1_y), handles, threshold=50
                )
                if closest1 >= 0 and dist1 < 40:
                    self.hand1_handle = closest1
            
            if self.hand2_handle == -1:
                closest2, dist2 = self._cube_renderer.find_closest_handle(
                    (finger2_x, finger2_y), handles, threshold=50,
                    exclude=self.hand1_handle
                )
                if closest2 >= 0 and dist2 < 40:
                    self.hand2_handle = closest2
            
            # Scale if both handles grabbed
            if self.hand1_handle >= 0 and self.hand2_handle >= 0:
                current_distance = np.sqrt(
                    (finger1_x - finger2_x)**2 + (finger1_y - finger2_y)**2
                )
                
                if self.initial_hand_distance == 0:
                    self.initial_hand_distance = current_distance
                    self.initial_scale = self.cube_scale
                else:
                    scale_factor = current_distance / self.initial_hand_distance
                    self.cube_scale = np.clip(
                        self.initial_scale * scale_factor,
                        self.settings.min_scale,
                        self.settings.max_scale
                    )
                
                self.cube_x = (finger1_x + finger2_x) // 2
                self.cube_y = (finger1_y + finger2_y) // 2
            else:
                self.initial_hand_distance = 0
        
        return fingers, num_hands
    
    def _update_physics(self):
        """Update physics simulation."""
        if self.is_paused:
            return

        # Gravity follows cube rotation
        gx = np.sin(self.rotation_y) * self.settings.gravity_strength
        gy = -np.cos(self.rotation_x) * np.cos(self.rotation_y) * self.settings.gravity_strength
        gz = np.sin(self.rotation_x) * self.settings.gravity_strength
        self._solver.set_gravity(gx, gy, gz)
        self._solver.step()
    
    def _render_frame(self, frame, hand_data_list, handles, fingers, num_hands):
        """Render all visual elements."""
        h, w = frame.shape[:2]
        visual = self.settings.visual
        
        # Draw hand landmarks
        for i, hand_data in enumerate(hand_data_list):
            self._ui_overlay.draw_hand_landmarks(
                frame, hand_data.landmarks, w, h
            )
            if i < len(fingers):
                color = (0, 255, 0) if i == 0 else (255, 0, 255)
                self._ui_overlay.draw_finger_indicator(
                    frame, (fingers[i][0], fingers[i][1]), color
                )
        
        # Draw particles
        positions_3d = self._solver.get_positions_numpy()
        velocities = self._solver.get_velocities_numpy()
        
        self._particle_renderer.draw(
            frame, positions_3d,
            (self.cube_x, self.cube_y), self.cube_scale,
            self.rotation_x, self.rotation_y,
            velocities=velocities,
            velocity_color=visual.velocity_color,
            color_slow=visual.color_slow,
            color_fast=visual.color_fast,
            velocity_scale=visual.velocity_scale,
            fake_lighting=visual.fake_lighting,
            light_intensity=visual.light_intensity,
            particle_radius=visual.particle_radius
        )
        
        # Draw UI
        self._ui_overlay.draw_title(frame)
        self._ui_overlay.draw_status(
            frame, "", num_hands,
            is_scaling=(self.hand1_handle >= 0 and self.hand2_handle >= 0),
            is_rotating=self.is_rotating,
            is_paused=self.is_paused,
            cube_scale=self.cube_scale
        )
        self._ui_overlay.draw_sph_config(
            frame,
            self._solver.mu, self._solver.k, self._solver.dt,
            self._solver.substeps, self._solver.damping, self._solver.h,
            self.settings.num_particles
        )
        self._ui_overlay.draw_footer(frame)
        
        return frame
    
    def run(self):
        """Main application loop."""
        self._running = True
        
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            
            # Detect hands
            hand_data_list = self._tracker.detect_all(frame)
            
            # Draw cube and get handle positions
            frame, handles = self._cube_renderer.draw(
                frame, (self.cube_x, self.cube_y), self.cube_scale,
                self.rotation_x, self.rotation_y,
                self.hand1_handle, self.hand2_handle,
                self.settings.visual.transparent_faces,
                self.settings.visual.face_opacity,
                tuple(self.settings.visual.face_color)
            )
            
            # Process hand input
            fingers, num_hands = self._process_hands(hand_data_list, handles, (w, h))
            
            # Update physics
            self._update_physics()
            
            # Render
            frame = self._render_frame(frame, hand_data_list, handles, fingers, num_hands)
            
            cv2.imshow('AR Fluid Simulation 3D', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key in (ord('p'), ord('P')):
                self.toggle_pause()
            elif key == ord('r'):
                self.reset()
        
        self.cleanup()
    
    def cleanup(self):
        """Clean up resources."""
        self._running = False
        if self._tracker:
            self._tracker.close()
        if self._cap:
            self._cap.release()
        cv2.destroyAllWindows()
        print("\nGoodbye!")


def main():
    """Entry point for the application."""
    app = Application()
    try:
        app.initialize()
        app.run()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        raise
    finally:
        app.cleanup()


if __name__ == "__main__":
    main()
