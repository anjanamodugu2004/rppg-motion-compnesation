import cv2
import numpy as np
import yaml

class MotionQuantifier:
    """Motion quantification class"""
    
    def __init__(self, config_path="config/algorithm_config.yaml"):
        # Load configuration
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)['motion_compensation']
        
        self.method = self.config.get('quantification_method', 'feature_displacement')
    
    def quantify(self, prev_frame, curr_frame, roi_bbox=None):
        """Quantify motion between two consecutive frames
        
        Args:
            prev_frame: Previous video frame
            curr_frame: Current video frame
            roi_bbox: Optional ROI bounding box to focus on
            
        Returns:
            Motion vectors and magnitude
        """
        if self.method == 'feature_displacement':
            return self._quantify_feature_displacement(prev_frame, curr_frame, roi_bbox)
        elif self.method == 'optical_flow':
            return self._quantify_optical_flow(prev_frame, curr_frame, roi_bbox)
        elif self.method == 'landmark_movement':
            return self._quantify_landmark_movement(prev_frame, curr_frame, roi_bbox)
        else:
            raise ValueError(f"Unsupported motion quantification method: {self.method}")
    
    def _quantify_feature_displacement(self, prev_frame, curr_frame, roi_bbox=None):
        """Quantify motion using feature point tracking"""
        # Convert frames to grayscale
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        
        # If ROI is provided, focus on that region
        if roi_bbox is not None:
            x, y, w, h = roi_bbox
            prev_gray = prev_gray[y:y+h, x:x+w]
            curr_gray = curr_gray[y:y+h, x:x+w]
            offset = (x, y)
        else:
            offset = (0, 0)
        
        # Parameters for Shi-Tomasi corner detection
        feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
        
        # Detect feature points in the previous frame
        prev_pts = cv2.goodFeaturesToTrack(prev_gray, **feature_params)
        
        if prev_pts is None:
            # No features detected
            return [], 0.0
        
        # Parameters for Lucas-Kanade optical flow
        lk_params = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        
        # Calculate optical flow
        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None, **lk_params)
        
        # Filter out points where the flow wasn't found
        good_prev = prev_pts[status == 1]
        good_curr = curr_pts[status == 1]
        
        # Calculate motion vectors
        motion_vectors = []
        for i, (prev_pt, curr_pt) in enumerate(zip(good_prev, good_curr)):
            # Add offset if ROI was used
            prev_x, prev_y = prev_pt.ravel()
            curr_x, curr_y = curr_pt.ravel()
            
            prev_x += offset[0]
            prev_y += offset[1]
            curr_x += offset[0]
            curr_y += offset[1]
            
            # Calculate displacement vector
            dx = curr_x - prev_x
            dy = curr_y - prev_y
            
            motion_vectors.append({
                'start_point': (prev_x, prev_y),
                'end_point': (curr_x, curr_y),
                'displacement': (dx, dy),
                'magnitude': np.sqrt(dx**2 + dy**2)
            })
        
        # Calculate overall motion magnitude
        if motion_vectors:
            motion_magnitude = np.mean([vector['magnitude'] for vector in motion_vectors])
        else:
            motion_magnitude = 0.0
        
        return motion_vectors, motion_magnitude
    
    def _quantify_optical_flow(self, prev_frame, curr_frame, roi_bbox=None):
        """Quantify motion using dense optical flow"""
        # Convert frames to grayscale
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        
        # If ROI is provided, focus on that region
        if roi_bbox is not None:
            x, y, w, h = roi_bbox
            prev_gray = prev_gray[y:y+h, x:x+w]
            curr_gray = curr_gray[y:y+h, x:x+w]
            offset = (x, y)
        else:
            offset = (0, 0)
        
        # Calculate dense optical flow using Farneback method
        flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        
        # Calculate motion magnitude
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        motion_magnitude = np.mean(magnitude)
        
        # Sample motion vectors for visualization (not all pixels)
        h, w = prev_gray.shape
        step = 16  # Sample every 16 pixels
        motion_vectors = []
        
        for y in range(0, h, step):
            for x in range(0, w, step):
                dx = flow[y, x, 0]
                dy = flow[y, x, 1]
                
                # Add offset if ROI was used
                start_x = x + offset[0]
                start_y = y + offset[1]
                end_x = start_x + dx
                end_y = start_y + dy
                
                mag = np.sqrt(dx**2 + dy**2)
                
                if mag > 1.0:  # Filter out small movements
                    motion_vectors.append({
                        'start_point': (start_x, start_y),
                        'end_point': (end_x, end_y),
                        'displacement': (dx, dy),
                        'magnitude': mag
                    })
        
        return motion_vectors, motion_magnitude
    
    def _quantify_landmark_movement(self, prev_frame, curr_frame, roi_bbox=None):
        """Quantify motion using facial landmark movement"""
        from src.preprocessing.face_detection import detect_face
        from src.preprocessing.roi_extraction import extract_landmarks
        
        # Detect face in both frames
        prev_face = detect_face(prev_frame)
        curr_face = detect_face(curr_frame)
        
        if prev_face is None or curr_face is None:
            return [], 0.0
        
        # Extract landmarks
        prev_landmarks = extract_landmarks(prev_frame, prev_face)
        curr_landmarks = extract_landmarks(curr_frame, curr_face)
        
        if prev_landmarks is None or curr_landmarks is None or len(prev_landmarks) != len(curr_landmarks):
            return [], 0.0
        
        # Calculate displacement for each landmark
        motion_vectors = []
        for i, (prev_pt, curr_pt) in enumerate(zip(prev_landmarks, curr_landmarks)):
            # Calculate displacement vector
            dx = curr_pt[0] - prev_pt[0]
            dy = curr_pt[1] - prev_pt[1]
            
            motion_vectors.append({
                'start_point': prev_pt,
                'end_point': curr_pt,
                'displacement': (dx, dy),
                'magnitude': np.sqrt(dx**2 + dy**2)
            })
        
        # Calculate overall motion magnitude
        if motion_vectors:
            motion_magnitude = np.mean([vector['magnitude'] for vector in motion_vectors])
        else:
            motion_magnitude = 0.0
        
        return motion_vectors, motion_magnitude

def calculate_stability(rois, motion_vectors):
    """Calculate stability score for each ROI based on motion vectors
    
    Args:
        rois: Dictionary of ROIs with their bounding boxes
        motion_vectors: List of motion vectors
        
    Returns:
        Dictionary of stability scores for each ROI
    """
    stability_scores = {}
    
    for roi_name, roi_bbox in rois.items():
        x, y, w, h = roi_bbox
        roi_area = (x, y, x + w, y + h)
        
        # Count vectors within this ROI
        roi_vectors = []
        for vector in motion_vectors:
            start_x, start_y = vector['start_point']
            
            # Check if the vector starts within this ROI
            if (roi_area[0] <= start_x <= roi_area[2] and 
                roi_area[1] <= start_y <= roi_area[3]):
                roi_vectors.append(vector)
        
        # Calculate stability score (inverse of average magnitude)
        if roi_vectors:
            avg_magnitude = np.mean([vector['magnitude'] for vector in roi_vectors])
            # Normalize to 0-1 range (higher is more stable)
            stability = 1.0 / (1.0 + avg_magnitude)
        else:
            stability = 1.0  # No motion detected, assume stable
        
        stability_scores[roi_name] = stability
    
    return stability_scores

def select_roi_by_stability(rois, stability_scores, threshold=0.6):
    """Select the most stable ROI based on stability scores
    
    Args:
        rois: Dictionary of ROIs with their bounding boxes
        stability_scores: Dictionary of stability scores for each ROI
        threshold: Stability threshold for selection
        
    Returns:
        Selected ROI bounding box
    """
    # Find the most stable ROI
    most_stable_roi = max(stability_scores.items(), key=lambda x: x[1])
    
    # Check if the most stable ROI meets the threshold
    if most_stable_roi[1] >= threshold:
        return rois[most_stable_roi[0]]
    
    # If no ROI meets the threshold, return the full face ROI if available
    if 'full_face' in rois:
        return rois['full_face']
    
    # Otherwise, return the first available ROI
    return next(iter(rois.values()))