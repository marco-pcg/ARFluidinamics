"""
UI Overlay Module

Handles drawing UI elements like text, status indicators, and debug info.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


class UIOverlay:
    """Draws UI elements on top of the video frame."""
    
    def __init__(self):
        """Initialize UI overlay with default styles."""
        self.title_font = cv2.FONT_HERSHEY_SIMPLEX
        self.title_scale = 0.8
        self.title_color = (255, 255, 255)
        
        self.status_font = cv2.FONT_HERSHEY_SIMPLEX
        self.status_scale = 0.6
        
        self.debug_font = cv2.FONT_HERSHEY_SIMPLEX
        self.debug_scale = 0.4
        self.debug_color = (200, 200, 200)
        
        self.footer_font = cv2.FONT_HERSHEY_SIMPLEX
        self.footer_scale = 0.5
        self.footer_color = (150, 150, 150)
    
    def draw_title(
        self, 
        frame: np.ndarray, 
        title: str = "AR Fluid 3D",
        position: Tuple[int, int] = (10, 30)
    ) -> np.ndarray:
        """Draw the title text."""
        cv2.putText(
            frame, title, position,
            self.title_font, self.title_scale, self.title_color, 2
        )
        return frame
    
    def draw_status(
        self,
        frame: np.ndarray,
        mode: str,
        num_hands: int,
        is_scaling: bool = False,
        is_rotating: bool = False,
        cube_scale: int = 0,
        position: Tuple[int, int] = (10, 60),
        is_paused: bool = False
    ) -> np.ndarray:
        """
        Draw current interaction status.
        
        Args:
            frame: Image to draw on
            mode: Current mode description
            num_hands: Number of detected hands
            is_scaling: Whether two-hand scaling is active
            is_rotating: Whether single-hand rotation is active
            is_paused: Whether the fluid simulation is paused
            cube_scale: Current cube scale value
            position: Position to draw at
        """
        if is_paused:
            text = "PAUSED | Press P to resume"
            color = (0, 165, 255)  # Orange
        elif is_scaling:
            text = f"SCALING (size: {int(cube_scale)})"
            color = (255, 0, 255)  # Magenta
        elif is_rotating:
            text = "1 HAND: ROTATING"
            color = (0, 255, 255)  # Yellow
        elif num_hands == 1:
            text = "1 HAND: MOVING"
            color = (0, 255, 255)  # Yellow
        else:
            text = f"Hands: {num_hands} | Touch RED handles"
            color = (0, 255, 0)  # Green
        
        cv2.putText(
            frame, text, position,
            self.status_font, self.status_scale, color, 2
        )
        return frame
    
    def draw_sph_config(
        self,
        frame: np.ndarray,
        mu: float,
        k: float,
        dt: float,
        substeps: int,
        damping: float,
        h: float,
        num_particles: int,
        position: Tuple[int, int] = (10, 100),
        line_height: int = 20
    ) -> np.ndarray:
        """
        Draw SPH configuration debug info.
        
        Args:
            frame: Image to draw on
            mu: Viscosity
            k: Pressure stiffness
            dt: Time step
            substeps: Substeps per frame
            damping: Boundary damping
            h: Kernel radius
            num_particles: Particle count
            position: Starting position
            line_height: Pixels between lines
        """
        x, y = position
        
        cv2.putText(frame, "== SPH Config ==", (x, y),
                    self.debug_font, 0.45, (255, 255, 0), 1)
        
        lines = [
            f"mu: {mu:.1f}",
            f"k: {k:.1f}",
            f"dt: {dt:.5f}",
            f"substeps: {substeps}",
            f"damping: {damping:.2f}",
            f"h: {h:.3f}",
            f"particles: {num_particles}",
        ]
        
        for i, line in enumerate(lines):
            cv2.putText(
                frame, line, (x, y + (i + 1) * line_height),
                self.debug_font, self.debug_scale, self.debug_color, 1
            )
        
        return frame
    
    def draw_footer(
        self,
        frame: np.ndarray,
        text: str = "1 Hand: Move/Rotate | 2 Hands: Scale | P: Pause | R: Reset | Q: Quit"
    ) -> np.ndarray:
        """Draw footer help text at bottom of frame."""
        h = frame.shape[0]
        cv2.putText(
            frame, text, (10, h - 20),
            self.footer_font, self.footer_scale, self.footer_color, 1
        )
        return frame
    
    def draw_hand_landmarks(
        self,
        frame: np.ndarray,
        landmarks: list,
        frame_width: int,
        frame_height: int,
        color: Tuple[int, int, int] = (0, 255, 0),
        radius: int = 3
    ) -> np.ndarray:
        """
        Draw hand landmarks on frame.
        
        Args:
            frame: Image to draw on
            landmarks: List of (x, y, z) normalized landmarks
            frame_width: Frame width for denormalization
            frame_height: Frame height for denormalization
            color: Color for landmark points
            radius: Radius of landmark circles
        """
        for lm in landmarks:
            x = int(lm[0] * frame_width)
            y = int(lm[1] * frame_height)
            cv2.circle(frame, (x, y), radius, color, -1)
        return frame
    
    def draw_finger_indicator(
        self,
        frame: np.ndarray,
        position: Tuple[int, int],
        color: Tuple[int, int, int] = (0, 255, 255),
        radius: int = 15,
        thickness: int = 3
    ) -> np.ndarray:
        """Draw a ring indicator around finger position."""
        cv2.circle(frame, position, radius, color, thickness)
        return frame
