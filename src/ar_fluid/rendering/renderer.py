"""
Renderer Module

Handles 3D cube and particle rendering with projection to 2D screen coordinates.
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional
from dataclasses import dataclass


@dataclass
class RenderState:
    """Current state of the rendered cube."""
    center: Tuple[int, int]
    scale: float
    rotation_x: float
    rotation_y: float
    handle_positions: np.ndarray


class CubeRenderer:
    """Renders 3D cube with handles, edges, and optional transparent faces."""
    
    # Cube vertices (normalized 0.1 to 0.9 to leave margin for particles)
    VERTICES = np.array([
        [0.1, 0.1, 0.1], [0.9, 0.1, 0.1], [0.9, 0.9, 0.1], [0.1, 0.9, 0.1],
        [0.1, 0.1, 0.9], [0.9, 0.1, 0.9], [0.9, 0.9, 0.9], [0.1, 0.9, 0.9],
    ])
    
    # Cube edges (vertex index pairs)
    EDGES = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # Front face
        (4, 5), (5, 6), (6, 7), (7, 4),  # Back face
        (0, 4), (1, 5), (2, 6), (3, 7),  # Connecting edges
    ]
    
    # Cube faces (vertex indices for each face)
    FACES = [
        [0, 1, 2, 3],  # Front
        [4, 5, 6, 7],  # Back
        [0, 1, 5, 4],  # Bottom
        [2, 3, 7, 6],  # Top
        [0, 3, 7, 4],  # Left
        [1, 2, 6, 5],  # Right
    ]
    
    def __init__(self):
        """Initialize the cube renderer."""
        self.edge_color = (255, 255, 255)
        self.edge_thickness = 1
        self.handle_radius = 8
        self.handle_colors = {
            'default': (0, 0, 255),      # Red (BGR)
            'hand1': (0, 255, 0),         # Green
            'hand2': (255, 0, 255),       # Magenta
        }
    
    def project_3d_to_2d(
        self, 
        points_3d: np.ndarray, 
        center: Tuple[int, int], 
        scale: float,
        rotation_x: float = 0, 
        rotation_y: float = 0
    ) -> np.ndarray:
        """
        Project 3D points to 2D screen coordinates with rotation.
        
        Args:
            points_3d: Array of 3D points (N x 3)
            center: Center point on screen (x, y)
            scale: Scale factor for projection
            rotation_x: Rotation around X axis (radians)
            rotation_y: Rotation around Y axis (radians)
        
        Returns:
            Array of 2D points (N x 2) as integers
        """
        # Center points around origin
        centered = points_3d - 0.5
        
        # Rotation matrices
        cos_x, sin_x = np.cos(rotation_x), np.sin(rotation_x)
        rot_x = np.array([[1, 0, 0], [0, cos_x, -sin_x], [0, sin_x, cos_x]])
        
        cos_y, sin_y = np.cos(rotation_y), np.sin(rotation_y)
        rot_y = np.array([[cos_y, 0, sin_y], [0, 1, 0], [-sin_y, 0, cos_y]])
        
        # Apply rotations
        rotated = centered @ rot_x.T @ rot_y.T
        
        # Project to 2D (simple orthographic projection)
        x_2d = center[0] + rotated[:, 0] * scale
        y_2d = center[1] - rotated[:, 1] * scale  # Flip Y for screen coordinates
        
        return np.column_stack([x_2d, y_2d]).astype(int)
    
    def draw(
        self,
        frame: np.ndarray,
        center: Tuple[int, int],
        scale: float,
        rotation_x: float,
        rotation_y: float,
        hand1_handle: int = -1,
        hand2_handle: int = -1,
        transparent_faces: bool = False,
        face_opacity: float = 0.3,
        face_color: Tuple[int, int, int] = (255, 220, 200)
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Draw the cube on the frame.
        
        Args:
            frame: Image to draw on
            center: Center of cube on screen
            scale: Scale of cube
            rotation_x: X rotation
            rotation_y: Y rotation
            hand1_handle: Index of handle grabbed by hand 1 (-1 if none)
            hand2_handle: Index of handle grabbed by hand 2 (-1 if none)
            transparent_faces: Whether to draw transparent cube faces
            face_opacity: Opacity of faces (0-1)
            face_color: Color of faces (RGB)
        
        Returns:
            Tuple of (modified frame, handle positions as 2D array)
        """
        # Project vertices to 2D
        projected = self.project_3d_to_2d(
            self.VERTICES, center, scale, rotation_x, rotation_y
        )
        
        # Draw transparent faces if enabled
        if transparent_faces:
            overlay = frame.copy()
            bgr_color = (face_color[2], face_color[1], face_color[0])  # RGB to BGR
            for face in self.FACES:
                pts = np.array([projected[i] for i in face], dtype=np.int32)
                cv2.fillPoly(overlay, [pts], bgr_color)
            cv2.addWeighted(overlay, face_opacity, frame, 1 - face_opacity, 0, frame)
        
        # Draw edges
        for i, j in self.EDGES:
            cv2.line(frame, tuple(projected[i]), tuple(projected[j]), 
                     self.edge_color, self.edge_thickness)
        
        # Draw corner handles
        for i, pt in enumerate(projected):
            if i == hand1_handle:
                color = self.handle_colors['hand1']
            elif i == hand2_handle:
                color = self.handle_colors['hand2']
            else:
                color = self.handle_colors['default']
            
            cv2.circle(frame, tuple(pt), self.handle_radius, color, -1)
            cv2.circle(frame, tuple(pt), self.handle_radius, (255, 255, 255), 1)
        
        return frame, projected
    
    def find_closest_handle(
        self, 
        point: Tuple[int, int], 
        handles: np.ndarray, 
        threshold: float = 50,
        exclude: int = -1
    ) -> Tuple[int, float]:
        """
        Find the closest handle to a given point.
        
        Args:
            point: Point to check (x, y)
            handles: Array of handle positions
            threshold: Maximum distance to consider
            exclude: Handle index to exclude from search
        
        Returns:
            Tuple of (handle index, distance). Index is -1 if none found.
        """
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


class ParticleRenderer:
    """Renders fluid particles with optional velocity-based coloring."""
    
    def __init__(self, cube_renderer: CubeRenderer):
        """
        Initialize particle renderer.
        
        Args:
            cube_renderer: CubeRenderer instance for 3D projection
        """
        self.cube_renderer = cube_renderer
        self.default_color = (255, 180, 50)  # BGR
    
    def draw(
        self,
        frame: np.ndarray,
        positions_3d: np.ndarray,
        center: Tuple[int, int],
        scale: float,
        rotation_x: float,
        rotation_y: float,
        velocities: Optional[np.ndarray] = None,
        velocity_color: bool = False,
        color_slow: List[int] = None,
        color_fast: List[int] = None,
        velocity_scale: float = 2.0,
        fake_lighting: bool = False,
        light_intensity: float = 0.5,
        particle_radius: int = 1
    ) -> np.ndarray:
        """
        Draw particles on the frame.
        
        Args:
            frame: Image to draw on
            positions_3d: 3D particle positions (N x 3)
            center: Center of cube on screen
            scale: Scale of cube
            rotation_x: X rotation
            rotation_y: Y rotation
            velocities: Particle velocities for coloring (N x 3)
            velocity_color: Whether to color by velocity
            color_slow: RGB color for slow particles
            color_fast: RGB color for fast particles
            velocity_scale: Velocity normalization factor
            fake_lighting: Whether to apply depth-based lighting
            light_intensity: Lighting intensity
            particle_radius: Radius of particle circles
        
        Returns:
            Modified frame
        """
        # Default colors
        if color_slow is None:
            color_slow = [50, 150, 255]
        if color_fast is None:
            color_fast = [255, 100, 50]
        
        h, w = frame.shape[:2]
        
        # Project particles to 2D
        particles_2d = self.cube_renderer.project_3d_to_2d(
            positions_3d, center, scale, rotation_x, rotation_y
        )
        
        # Draw each particle
        for i, pt in enumerate(particles_2d):
            # Skip if outside frame
            if not (0 <= pt[0] < w and 0 <= pt[1] < h):
                continue
            
            if velocity_color and velocities is not None:
                # Calculate velocity magnitude
                vel = velocities[i]
                vel_mag = np.sqrt(vel[0]**2 + vel[1]**2 + vel[2]**2)
                t = min(vel_mag / velocity_scale, 1.0)
                
                # Interpolate between slow and fast colors
                r = int(color_slow[0] + t * (color_fast[0] - color_slow[0]))
                g = int(color_slow[1] + t * (color_fast[1] - color_slow[1]))
                b = int(color_slow[2] + t * (color_fast[2] - color_slow[2]))
                color = (b, g, r)  # BGR
                
                # Apply fake lighting based on depth
                if fake_lighting:
                    z_norm = (positions_3d[i][2] - 0.1) / 0.8
                    brightness = 0.5 + z_norm * light_intensity
                    color = (
                        int(color[0] * brightness),
                        int(color[1] * brightness),
                        int(color[2] * brightness)
                    )
            else:
                color = self.default_color
            
            cv2.circle(frame, tuple(pt), particle_radius, color, -1)
        
        return frame
