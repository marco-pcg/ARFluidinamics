"""
AR Fluid Simulation: Hand-Controlled 3D Particle Physics
Main entry point - Grab handles to move/rotate, use TWO HANDS to scale.
"""

import cv2
import sys
import json
import os
import numpy as np
from vision.hand_tracker import HandTracker
# Use optimized solver with spatial hashing (O(n) instead of O(n²))
from physics.sph_solver_optimized import SPHSolverOptimized as SPHSolver3D

# Load particle count from config
def load_particle_count():
    config_path = os.path.join(os.path.dirname(__file__), "physics", "sph_config.json")
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
            return config.get("num_particles", 3000)
    return 3000

# Load visual config
def load_visual_config():
    config_path = os.path.join(os.path.dirname(__file__), "physics", "sph_config.json")
    default_visual = {
        "velocity_color": False,
        "color_slow": [50, 150, 255],
        "color_fast": [255, 100, 50],
        "velocity_scale": 2.0,
        "transparent_faces": False,
        "face_opacity": 0.3,
        "face_color": [200, 220, 255],
        "fake_lighting": False,
        "light_intensity": 0.5,
        "particle_radius": 1
    }
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
            visual = config.get("visual", {})
            for key in default_visual:
                if key not in visual:
                    visual[key] = default_visual[key]
            return visual
    return default_visual


def project_3d_to_2d(points_3d: np.ndarray, center: tuple, scale: float, 
                      rotation_x: float = 0, rotation_y: float = 0) -> np.ndarray:
    """Project 3D points to 2D screen coordinates with rotation."""
    centered = points_3d - 0.5
    
    cos_x, sin_x = np.cos(rotation_x), np.sin(rotation_x)
    rot_x = np.array([[1, 0, 0], [0, cos_x, -sin_x], [0, sin_x, cos_x]])
    
    cos_y, sin_y = np.cos(rotation_y), np.sin(rotation_y)
    rot_y = np.array([[cos_y, 0, sin_y], [0, 1, 0], [-sin_y, 0, cos_y]])
    
    rotated = centered @ rot_x.T @ rot_y.T
    
    x_2d = center[0] + rotated[:, 0] * scale
    y_2d = center[1] - rotated[:, 1] * scale
    
    return np.column_stack([x_2d, y_2d]).astype(int)


def draw_cube_with_handles(frame, center, scale, rotation_x, rotation_y, grabbed=None, 
                           hand1_handle=-1, hand2_handle=-1, visual_config=None):
    """Draw cube with white edges, transparent faces, and colored handle points."""
    vertices = np.array([
        [0.1, 0.1, 0.1], [0.9, 0.1, 0.1], [0.9, 0.9, 0.1], [0.1, 0.9, 0.1],
        [0.1, 0.1, 0.9], [0.9, 0.1, 0.9], [0.9, 0.9, 0.9], [0.1, 0.9, 0.9],
    ])
    
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    
    # 6 faces of the cube (for transparency)
    faces = [
        [0, 1, 2, 3],  # Front
        [4, 5, 6, 7],  # Back
        [0, 1, 5, 4],  # Bottom
        [2, 3, 7, 6],  # Top
        [0, 3, 7, 4],  # Left
        [1, 2, 6, 5],  # Right
    ]
    
    projected = project_3d_to_2d(vertices, center, scale, rotation_x, rotation_y)
    
    # Draw transparent faces if enabled
    if visual_config and visual_config.get("transparent_faces", False):
        overlay = frame.copy()
        face_color = tuple(visual_config.get("face_color", [200, 220, 255])[::-1])  # RGB to BGR
        for face in faces:
            pts = np.array([projected[i] for i in face], dtype=np.int32)
            cv2.fillPoly(overlay, [pts], face_color)
        opacity = visual_config.get("face_opacity", 0.3)
        cv2.addWeighted(overlay, opacity, frame, 1 - opacity, 0, frame)
    
    # Draw edges (thin white lines)
    for i, j in edges:
        cv2.line(frame, tuple(projected[i]), tuple(projected[j]), (255, 255, 255), 1)
    
    # Draw corner handles
    for i, pt in enumerate(projected):
        if i == hand1_handle:
            color = (0, 255, 0)  # Green for hand 1
        elif i == hand2_handle:
            color = (255, 0, 255)  # Magenta for hand 2
        else:
            color = (0, 0, 255)  # Red for ungrabbbed
        
        cv2.circle(frame, tuple(pt), 8, color, -1)
        cv2.circle(frame, tuple(pt), 8, (255, 255, 255), 1)
    
    return frame, projected


def find_closest_handle(point, handles, threshold=50, exclude=-1):
    """Find the closest handle to a point, optionally excluding one."""
    min_dist = float('inf')
    closest_idx = -1
    
    for i, handle in enumerate(handles):
        if i == exclude:
            continue
        dist = np.sqrt((point[0] - handle[0])**2 + (point[1] - handle[1])**2)
        if dist < min_dist and dist < threshold:
            min_dist = dist
            closest_idx = i
    
    return closest_idx, min_dist


def main():
    """Main application loop with two-hand scaling."""
    print("=" * 50)
    print("AR Fluid Simulation 3D")
    print("=" * 50)
    print("\nControls:")
    print("  - ONE HAND: Touch handle + drag = Move")
    print("  - ONE HAND: Pinch + handle = Rotate")
    print("  - TWO HANDS: Grab 2 handles = Scale (expand/contract)")
    print("  - Press 'R' to reset | 'Q' to quit")
    print("=" * 50)
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam")
        sys.exit(1)
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Enable TWO hand tracking
    tracker = HandTracker(max_hands=2)
    
    print("\nInitializing 3D physics engine...")
    num_particles = load_particle_count()
    visual_config = load_visual_config()
    solver = SPHSolver3D(num_particles=num_particles)
    print(f"   Particles: {num_particles}")
    print(f"   Visual effects: velocity_color={visual_config.get('velocity_color')}, transparent_faces={visual_config.get('transparent_faces')}")
    
    print("Ready! Use ONE or TWO hands to control!\n")
    
    # Cube state
    cube_x, cube_y = 640, 360
    cube_scale = 220
    min_scale, max_scale = 100, 400
    rotation_x, rotation_y = 0.4, 0.2
    
    # Tracking state for each hand
    hand1_handle = -1
    hand2_handle = -1
    
    # For single-hand move/rotate
    grab_offset_x, grab_offset_y = 0, 0
    grab_start_rot_x, grab_start_rot_y = 0, 0
    grab_start_finger_x, grab_start_finger_y = 0, 0
    is_rotating = False
    
    # For two-hand scaling
    initial_hand_distance = 0
    initial_scale = 0
    
    # Gravity
    gravity_strength = 15.0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # Detect hands (up to 2)
        hand_data_list = tracker.detect_all(frame)
        
        # Draw cube and get handle positions
        frame, handles = draw_cube_with_handles(
            frame, (cube_x, cube_y), cube_scale, rotation_x, rotation_y,
            hand1_handle=hand1_handle, hand2_handle=hand2_handle, visual_config=visual_config
        )
        
        # Get finger positions for each hand
        fingers = []
        for hand_data in hand_data_list:
            index_tip = hand_data.landmarks[8]
            finger_x, finger_y = int(index_tip[0] * w), int(index_tip[1] * h)
            pinch = hand_data.pinch_distance
            is_pinching = pinch < 0.06
            fingers.append((finger_x, finger_y, is_pinching))
            
            # Draw all landmarks
            for i, lm in enumerate(hand_data.landmarks):
                x, y = int(lm[0] * w), int(lm[1] * h)
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
        
        num_hands = len(fingers)
        
        if num_hands == 0:
            # No hands - release everything
            hand1_handle = -1
            hand2_handle = -1
        
        elif num_hands == 1:
            # Single hand mode
            finger_x, finger_y, is_pinching = fingers[0]
            cv2.circle(frame, (finger_x, finger_y), 15, (0, 255, 255), 3)
            
            hand2_handle = -1  # Only one hand
            
            if hand1_handle == -1:
                # Try to grab
                closest, dist = find_closest_handle((finger_x, finger_y), handles, threshold=40)
                if closest >= 0 and dist < 30:
                    hand1_handle = closest
                    grab_offset_x = cube_x - finger_x
                    grab_offset_y = cube_y - finger_y
                    grab_start_rot_x = rotation_x
                    grab_start_rot_y = rotation_y
                    grab_start_finger_x = finger_x
                    grab_start_finger_y = finger_y
                    is_rotating = is_pinching
            else:
                # Holding with one hand
                if is_pinching:
                    # Rotate
                    is_rotating = True
                    dx = finger_x - grab_start_finger_x
                    dy = finger_y - grab_start_finger_y
                    rotation_y = grab_start_rot_y + dx * 0.005
                    rotation_x = grab_start_rot_x + dy * 0.005
                else:
                    # Move
                    is_rotating = False
                    cube_x = finger_x + grab_offset_x
                    cube_y = finger_y + grab_offset_y
                
                # Release if too far
                dist_to_handle = np.sqrt(
                    (finger_x - handles[hand1_handle][0])**2 + 
                    (finger_y - handles[hand1_handle][1])**2
                )
                if dist_to_handle > 100:
                    hand1_handle = -1
        
        elif num_hands >= 2:
            # Two hand mode - SCALING
            finger1_x, finger1_y, _ = fingers[0]
            finger2_x, finger2_y, _ = fingers[1]
            
            cv2.circle(frame, (finger1_x, finger1_y), 15, (0, 255, 0), 3)
            cv2.circle(frame, (finger2_x, finger2_y), 15, (255, 0, 255), 3)
            
            # Check if fingers are still near their grabbed handles
            if hand1_handle >= 0:
                dist1 = np.sqrt((finger1_x - handles[hand1_handle][0])**2 + 
                               (finger1_y - handles[hand1_handle][1])**2)
                if dist1 > 80:  # Release if too far
                    hand1_handle = -1
                    initial_hand_distance = 0
            
            if hand2_handle >= 0:
                dist2 = np.sqrt((finger2_x - handles[hand2_handle][0])**2 + 
                               (finger2_y - handles[hand2_handle][1])**2)
                if dist2 > 80:  # Release if too far
                    hand2_handle = -1
                    initial_hand_distance = 0
            
            # Try to grab handles (need to be moderately close)
            if hand1_handle == -1:
                closest1, dist1 = find_closest_handle((finger1_x, finger1_y), handles, threshold=50)
                if closest1 >= 0 and dist1 < 40:  # Grab threshold
                    hand1_handle = closest1
            
            if hand2_handle == -1:
                closest2, dist2 = find_closest_handle((finger2_x, finger2_y), handles, threshold=50, 
                                                   exclude=hand1_handle)
                if closest2 >= 0 and dist2 < 40:  # Grab threshold
                    hand2_handle = closest2
            
            # If both hands have grabbed handles, scale
            if hand1_handle >= 0 and hand2_handle >= 0:
                # Calculate current distance between hands
                current_distance = np.sqrt(
                    (finger1_x - finger2_x)**2 + (finger1_y - finger2_y)**2
                )
                
                if initial_hand_distance == 0:
                    # Just started two-hand grab
                    initial_hand_distance = current_distance
                    initial_scale = cube_scale
                else:
                    # Scale proportionally to hand distance change
                    scale_factor = current_distance / initial_hand_distance
                    cube_scale = np.clip(initial_scale * scale_factor, min_scale, max_scale)
                
                # Also move cube to center between hands
                cube_x = (finger1_x + finger2_x) // 2
                cube_y = (finger1_y + finger2_y) // 2
            else:
                initial_hand_distance = 0
        
        # Gravity follows cube rotation - water falls relative to cube tilt
        # Apply inverse rotation to gravity vector so it stays "down" in world view
        gx = np.sin(rotation_y) * gravity_strength
        gy = -np.cos(rotation_x) * np.cos(rotation_y) * gravity_strength
        gz = np.sin(rotation_x) * gravity_strength
        solver.set_gravity(gx, gy, gz)
        
        # Step physics
        solver.step()
        
        # Get and project particles
        positions_3d = solver.get_positions_numpy()
        particles_2d = project_3d_to_2d(
            positions_3d, (cube_x, cube_y), cube_scale, rotation_x, rotation_y
        )
        
        # Get velocities for color calculation
        velocities = solver.get_velocities_numpy()
        
        # Draw particles with visual effects
        particle_radius = visual_config.get("particle_radius", 1)
        
        for i, pt in enumerate(particles_2d):
            if 0 <= pt[0] < w and 0 <= pt[1] < h:
                if visual_config.get("velocity_color", False):
                    # Calculate velocity magnitude
                    vel = velocities[i]
                    vel_mag = np.sqrt(vel[0]**2 + vel[1]**2 + vel[2]**2)
                    vel_scale = visual_config.get("velocity_scale", 2.0)
                    t = min(vel_mag / vel_scale, 1.0)
                    
                    # Interpolate between slow and fast colors
                    c_slow = visual_config.get("color_slow", [50, 150, 255])
                    c_fast = visual_config.get("color_fast", [255, 100, 50])
                    r = int(c_slow[0] + t * (c_fast[0] - c_slow[0]))
                    g = int(c_slow[1] + t * (c_fast[1] - c_slow[1]))
                    b = int(c_slow[2] + t * (c_fast[2] - c_slow[2]))
                    color = (b, g, r)  # BGR
                    
                    # Fake lighting based on depth (z)
                    if visual_config.get("fake_lighting", False):
                        z_norm = (positions_3d[i][2] - 0.1) / 0.8  # Normalize z
                        light = visual_config.get("light_intensity", 0.5)
                        brightness = 0.5 + z_norm * light
                        color = (int(color[0] * brightness), int(color[1] * brightness), int(color[2] * brightness))
                else:
                    color = (255, 180, 50)
                
                cv2.circle(frame, tuple(pt), particle_radius, color, -1)
        
        # UI
        cv2.putText(frame, "AR Fluid 3D", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        if hand1_handle >= 0 and hand2_handle >= 0:
            cv2.putText(frame, f"SCALING (size: {int(cube_scale)})", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        elif hand1_handle >= 0:
            mode = "ROTATING" if is_rotating else "MOVING"
            cv2.putText(frame, f"1 HAND: {mode}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        else:
            cv2.putText(frame, f"Hands: {num_hands} | Touch RED handles", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # SPH Config info on left side
        y_start = 100
        line_h = 20
        cv2.putText(frame, "== SPH Config ==", (10, y_start), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
        cv2.putText(frame, f"mu: {solver.mu:.1f}", (10, y_start + line_h), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(frame, f"k: {solver.k:.1f}", (10, y_start + line_h*2), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(frame, f"dt: {solver.dt:.5f}", (10, y_start + line_h*3), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(frame, f"substeps: {solver.substeps}", (10, y_start + line_h*4), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(frame, f"damping: {solver.damping:.2f}", (10, y_start + line_h*5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(frame, f"h: {solver.h:.3f}", (10, y_start + line_h*6), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(frame, f"particles: {num_particles}", (10, y_start + line_h*7), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        cv2.putText(frame, "1 Hand: Move/Rotate | 2 Hands: Scale | R: Reset | Q: Quit",
                    (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        
        cv2.imshow('AR Fluid Simulation 3D', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            solver.reset()
            rotation_x, rotation_y = 0.4, 0.2
            cube_x, cube_y = 640, 360
            cube_scale = 220
            hand1_handle = -1
            hand2_handle = -1
            initial_hand_distance = 0
            print("Reset!")
    
    tracker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("\nGoodbye!")


if __name__ == "__main__":
    main()
