"""
Hand Tracker Module
Encapsulates MediaPipe Hand Landmarker for real-time hand detection and gesture recognition.
Uses the new MediaPipe Tasks API (0.10+).
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from dataclasses import dataclass
from typing import Optional, List, Tuple
import os


@dataclass
class HandData:
    """Data class containing processed hand information."""
    landmarks: List[Tuple[float, float, float]]  # Normalized (x, y, z) coordinates
    bounding_box: Tuple[int, int, int, int]  # (x, y, width, height) in pixels
    pinch_distance: float  # Distance between thumb and index finger
    palm_normal: Tuple[float, float, float]  # Normal vector of palm
    wrist_position: Tuple[float, float]  # Wrist position in pixels


# Hand landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9
PINKY_MCP = 17

# Hand connections for drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (5, 9), (9, 13), (13, 17)  # Palm
]


class HandTracker:
    """
    Hand tracking using MediaPipe Hand Landmarker (Tasks API).
    Provides gesture recognition and bounding box calculation.
    """
    
    def __init__(self, model_path: str = None, max_hands: int = 1, 
                 detection_confidence: float = 0.5, tracking_confidence: float = 0.5):
        """
        Initialize the hand tracker.
        
        Args:
            model_path: Path to hand_landmarker.task model file
            max_hands: Maximum number of hands to detect
            detection_confidence: Minimum confidence for hand detection
            tracking_confidence: Minimum confidence for hand tracking
        """
        # Find model path
        if model_path is None:
            # Look for model in common locations
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(base_dir, "models", "hand_landmarker.task")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Hand landmarker model not found at: {model_path}\n"
                "Please download from: https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            )
        
        # Create landmarker options
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=tracking_confidence,
            min_tracking_confidence=tracking_confidence
        )
        
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.frame_timestamp = 0
        
    def detect(self, frame: np.ndarray) -> Optional[HandData]:
        """
        Detect hand in frame and extract relevant data.
        
        Args:
            frame: BGR image from webcam
            
        Returns:
            HandData object if hand detected, None otherwise
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect hands (VIDEO mode requires timestamp)
        self.frame_timestamp += 33  # Approximate 30fps
        results = self.landmarker.detect_for_video(mp_image, self.frame_timestamp)
        
        if not results.hand_landmarks:
            return None
            
        # Get first hand
        hand_landmarks = results.hand_landmarks[0]
        h, w, _ = frame.shape
        
        # Extract landmarks as list of tuples
        landmarks = [
            (lm.x, lm.y, lm.z) 
            for lm in hand_landmarks
        ]
        
        # Calculate bounding box
        bounding_box = self._get_bounding_box(landmarks, w, h)
        
        # Calculate pinch distance (thumb to index)
        pinch_distance = self._get_pinch_distance(landmarks)
        
        # Calculate palm normal vector
        palm_normal = self._get_palm_orientation(landmarks)
        
        # Get wrist position in pixels
        wrist = landmarks[WRIST]
        wrist_position = (int(wrist[0] * w), int(wrist[1] * h))
        
        return HandData(
            landmarks=landmarks,
            bounding_box=bounding_box,
            pinch_distance=pinch_distance,
            palm_normal=palm_normal,
            wrist_position=wrist_position
        )
    
    def detect_all(self, frame: np.ndarray) -> List[HandData]:
        """
        Detect ALL hands in frame (up to max_hands).
        
        Args:
            frame: BGR image from webcam
            
        Returns:
            List of HandData objects for each detected hand
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        self.frame_timestamp += 33
        results = self.landmarker.detect_for_video(mp_image, self.frame_timestamp)
        
        if not results.hand_landmarks:
            return []
        
        h, w, _ = frame.shape
        hand_list = []
        
        for hand_landmarks in results.hand_landmarks:
            landmarks = [(lm.x, lm.y, lm.z) for lm in hand_landmarks]
            bounding_box = self._get_bounding_box(landmarks, w, h)
            pinch_distance = self._get_pinch_distance(landmarks)
            palm_normal = self._get_palm_orientation(landmarks)
            wrist = landmarks[WRIST]
            wrist_position = (int(wrist[0] * w), int(wrist[1] * h))
            
            hand_list.append(HandData(
                landmarks=landmarks,
                bounding_box=bounding_box,
                pinch_distance=pinch_distance,
                palm_normal=palm_normal,
                wrist_position=wrist_position
            ))
        
        return hand_list
    
    def _get_bounding_box(self, landmarks: List[Tuple[float, float, float]], 
                          width: int, height: int, padding: float = 0.1) -> Tuple[int, int, int, int]:
        """
        Calculate bounding box around hand landmarks.
        
        Args:
            landmarks: List of normalized landmark coordinates
            width: Frame width
            height: Frame height
            padding: Padding ratio to add around the box
            
        Returns:
            Tuple of (x, y, width, height) in pixels
        """
        x_coords = [lm[0] for lm in landmarks]
        y_coords = [lm[1] for lm in landmarks]
        
        min_x, max_x = min(x_coords), max(x_coords)
        min_y, max_y = min(y_coords), max(y_coords)
        
        # Add padding
        pad_x = (max_x - min_x) * padding
        pad_y = (max_y - min_y) * padding
        
        min_x = max(0, min_x - pad_x)
        max_x = min(1, max_x + pad_x)
        min_y = max(0, min_y - pad_y)
        max_y = min(1, max_y + pad_y)
        
        # Convert to pixel coordinates
        x = int(min_x * width)
        y = int(min_y * height)
        w = int((max_x - min_x) * width)
        h = int((max_y - min_y) * height)
        
        return (x, y, w, h)
    
    def _get_pinch_distance(self, landmarks: List[Tuple[float, float, float]]) -> float:
        """
        Calculate Euclidean distance between thumb tip and index finger tip.
        
        Args:
            landmarks: List of normalized landmark coordinates
            
        Returns:
            Distance (normalized, 0-1 range approximately)
        """
        thumb = np.array(landmarks[THUMB_TIP][:2])
        index = np.array(landmarks[INDEX_TIP][:2])
        
        return float(np.linalg.norm(thumb - index))
    
    def _get_palm_orientation(self, landmarks: List[Tuple[float, float, float]]) -> Tuple[float, float, float]:
        """
        Calculate normal vector of the palm plane using cross product.
        Uses wrist, middle MCP, and pinky MCP to define the plane.
        
        Args:
            landmarks: List of normalized landmark coordinates
            
        Returns:
            Normalized (x, y, z) normal vector
        """
        wrist = np.array(landmarks[WRIST])
        middle_mcp = np.array(landmarks[MIDDLE_MCP])
        pinky_mcp = np.array(landmarks[PINKY_MCP])
        
        # Create two vectors on the palm plane
        v1 = middle_mcp - wrist
        v2 = pinky_mcp - wrist
        
        # Cross product gives normal vector
        normal = np.cross(v1, v2)
        
        # Normalize
        norm = np.linalg.norm(normal)
        if norm > 0:
            normal = normal / norm
            
        return tuple(normal)
    
    def draw_landmarks(self, frame: np.ndarray, hand_data: HandData) -> np.ndarray:
        """
        Draw hand landmarks and bounding box on frame.
        
        Args:
            frame: BGR image to draw on
            hand_data: Hand data to visualize
            
        Returns:
            Frame with drawings
        """
        h, w, _ = frame.shape
        
        # Draw landmarks as circles
        for i, lm in enumerate(hand_data.landmarks):
            x, y = int(lm[0] * w), int(lm[1] * h)
            color = (0, 255, 0) if i in [THUMB_TIP, INDEX_TIP] else (255, 0, 0)
            cv2.circle(frame, (x, y), 5, color, -1)
        
        # Draw connections between landmarks
        for connection in HAND_CONNECTIONS:
            start_idx, end_idx = connection
            start = hand_data.landmarks[start_idx]
            end = hand_data.landmarks[end_idx]
            
            start_pt = (int(start[0] * w), int(start[1] * h))
            end_pt = (int(end[0] * w), int(end[1] * h))
            
            cv2.line(frame, start_pt, end_pt, (0, 255, 255), 2)
        
        # Draw bounding box
        x, y, bw, bh = hand_data.bounding_box
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        
        # Draw pinch indicator
        pinch_text = f"Pinch: {hand_data.pinch_distance:.2f}"
        cv2.putText(frame, pinch_text, (x, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return frame
    
    def close(self):
        """Release resources."""
        self.landmarker.close()
