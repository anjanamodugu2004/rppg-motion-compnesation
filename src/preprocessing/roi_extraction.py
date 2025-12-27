import cv2
import numpy as np
import mediapipe as mp
import yaml

class FacialLandmarkDetector:
    """Facial landmark detection class"""
    
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    
    def detect_landmarks(self, frame, face_rect=None):
        """Detect facial landmarks in the input frame
        
        Args:
            frame: Input BGR frame
            face_rect: Optional face rectangle to focus detection
            
        Returns:
            List of landmark points as (x, y) coordinates
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # If face_rect is provided, crop the frame to the face area
        if face_rect is not None:
            x, y, w, h = face_rect
            # Add margin to ensure all landmarks are included
            margin = int(0.2 * max(w, h))
            x_min = max(0, x - margin)
            y_min = max(0, y - margin)
            x_max = min(frame.shape[1], x + w + margin)
            y_max = min(frame.shape[0], y + h + margin)
            
            rgb_frame = rgb_frame[y_min:y_max, x_min:x_max]
            offset = (x_min, y_min)
        else:
            offset = (0, 0)
        
        # Process the frame
        results = self.face_mesh.process(rgb_frame)
        
        landmarks = []
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                for landmark in face_landmarks.landmark:
                    # Convert normalized coordinates to pixel coordinates
                    if face_rect is not None:
                        x = int(landmark.x * (x_max - x_min)) + offset[0]
                        y = int(landmark.y * (y_max - y_min)) + offset[1]
                    else:
                        x = int(landmark.x * frame.shape[1])
                        y = int(landmark.y * frame.shape[0])
                    landmarks.append((x, y))
        
        return landmarks

def extract_landmarks(frame, face_rect):
    """Extract facial landmarks from a detected face
    
    Args:
        frame: Input video frame
        face_rect: Face rectangle as (x, y, width, height)
        
    Returns:
        List of landmark points or None if landmarks couldn't be detected
    """
    detector = FacialLandmarkDetector()
    landmarks = detector.detect_landmarks(frame, face_rect)
    
    if not landmarks:
        return None
    
    return landmarks

def define_facial_rois(landmarks):
    """Define regions of interest based on facial landmarks
    
    Args:
        landmarks: List of facial landmark points
        
    Returns:
        Dictionary of ROIs with their bounding boxes
    """
    if not landmarks or len(landmarks) < 468:  # MediaPipe Face Mesh has 468 landmarks
        return {}
    
    # Define ROI indices based on MediaPipe Face Mesh
    # Forehead region
    forehead_indices = list(range(10, 30)) + list(range(338, 350))
    
    # Left cheek region
    left_cheek_indices = [116, 123, 147, 192, 213, 214, 215, 216]
    
    # Right cheek region
    right_cheek_indices = [346, 345, 376, 411, 422, 423, 424, 425]
    
    # Glabella region (between eyebrows)
    glabella_indices = [8, 9, 10, 151, 337, 338]
    
    # Extract points for each region
    forehead_points = [landmarks[i] for i in forehead_indices if i < len(landmarks)]
    left_cheek_points = [landmarks[i] for i in left_cheek_indices if i < len(landmarks)]
    right_cheek_points = [landmarks[i] for i in right_cheek_indices if i < len(landmarks)]
    glabella_points = [landmarks[i] for i in glabella_indices if i < len(landmarks)]
    
    # Calculate bounding boxes for each region
    rois = {}
    
    if forehead_points:
        x_min = min(point[0] for point in forehead_points)
        y_min = min(point[1] for point in forehead_points)
        x_max = max(point[0] for point in forehead_points)
        y_max = max(point[1] for point in forehead_points)
        rois['forehead'] = (x_min, y_min, x_max - x_min, y_max - y_min)
    
    if left_cheek_points:
        x_min = min(point[0] for point in left_cheek_points)
        y_min = min(point[1] for point in left_cheek_points)
        x_max = max(point[0] for point in left_cheek_points)
        y_max = max(point[1] for point in left_cheek_points)
        rois['left_cheek'] = (x_min, y_min, x_max - x_min, y_max - y_min)
    
    if right_cheek_points:
        x_min = min(point[0] for point in right_cheek_points)
        y_min = min(point[1] for point in right_cheek_points)
        x_max = max(point[0] for point in right_cheek_points)
        y_max = max(point[1] for point in right_cheek_points)
        rois['right_cheek'] = (x_min, y_min, x_max - x_min, y_max - y_min)
    
    if glabella_points:
        x_min = min(point[0] for point in glabella_points)
        y_min = min(point[1] for point in glabella_points)
        x_max = max(point[0] for point in glabella_points)
        y_max = max(point[1] for point in glabella_points)
        rois['glabella'] = (x_min, y_min, x_max - x_min, y_max - y_min)
    
    # Full face ROI
    if landmarks:
        x_min = min(point[0] for point in landmarks)
        y_min = min(point[1] for point in landmarks)
        x_max = max(point[0] for point in landmarks)
        y_max = max(point[1] for point in landmarks)
        rois['full_face'] = (x_min, y_min, x_max - x_min, y_max - y_min)
    
    return rois

def extract_roi(frame, roi_bbox):
    """Extract ROI from frame based on bounding box
    
    Args:
        frame: Input video frame
        roi_bbox: ROI bounding box as (x, y, width, height)
        
    Returns:
        ROI image
    """
    x, y, w, h = roi_bbox
    
    # Ensure coordinates are within frame boundaries
    x = max(0, x)
    y = max(0, y)
    w = min(w, frame.shape[1] - x)
    h = min(h, frame.shape[0] - y)
    
    # Extract ROI
    roi = frame[y:y+h, x:x+w]
    
    return roi