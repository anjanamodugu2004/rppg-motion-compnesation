import cv2
import numpy as np
import yaml

class SkinSegmenter:
    """Skin pixel segmentation class"""
    
    def __init__(self, config_path="config/algorithm_config.yaml"):
        # Load configuration
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)['preprocessing']['skin_segmentation']
        
        self.enabled = self.config.get('enabled', True)
        self.method = self.config.get('method', 'ycrcb')
    
    def segment(self, frame):
        """Segment skin pixels in the input frame
        
        Args:
            frame: Input BGR frame
            
        Returns:
            Binary mask of skin pixels
        """
        if not self.enabled:
            # Return a mask with all pixels enabled
            return np.ones(frame.shape[:2], dtype=np.uint8) * 255
        
        if self.method == 'ycrcb':
            return self._segment_ycrcb(frame)
        elif self.method == 'hsv':
            return self._segment_hsv(frame)
        elif self.method == 'rgb':
            return self._segment_rgb(frame)
        else:
            raise ValueError(f"Unsupported skin segmentation method: {self.method}")
    
    def _segment_ycrcb(self, frame):
        """Segment skin pixels using YCrCb color space"""
        # Convert BGR to YCrCb
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        
        # Define skin color range in YCrCb
        lower = np.array([0, 133, 77], dtype=np.uint8)
        upper = np.array([255, 173, 127], dtype=np.uint8)
        
        # Create binary mask
        mask = cv2.inRange(ycrcb, lower, upper)
        
        # Apply morphological operations to remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        return mask
    
    def _segment_hsv(self, frame):
        """Segment skin pixels using HSV color space"""
        # Convert BGR to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define skin color range in HSV
        lower = np.array([0, 48, 80], dtype=np.uint8)
        upper = np.array([20, 255, 255], dtype=np.uint8)
        
        # Create binary mask for first range
        mask1 = cv2.inRange(hsv, lower, upper)
        
        # Define second range for skin color
        lower = np.array([170, 48, 80], dtype=np.uint8)
        upper = np.array([180, 255, 255], dtype=np.uint8)
        
        # Create binary mask for second range
        mask2 = cv2.inRange(hsv, lower, upper)
        
        # Combine masks
        mask = cv2.bitwise_or(mask1, mask2)
        
        # Apply morphological operations to remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        return mask
    
    def _segment_rgb(self, frame):
        """Segment skin pixels using RGB color space"""
        # Define skin color rules in RGB
        b, g, r = cv2.split(frame)
        
        # Rule 1: R > 95 and G > 40 and B > 20
        rule1 = np.logical_and(r > 95, np.logical_and(g > 40, b > 20))
        
        # Rule 2: max(R, G, B) - min(R, G, B) > 15
        max_rgb = np.maximum(r, np.maximum(g, b))
        min_rgb = np.minimum(r, np.minimum(g, b))
        rule2 = (max_rgb - min_rgb) > 15
        
        # Rule 3: |R - G| > 15 and R > G and R > B
        rule3 = np.logical_and(np.abs(r.astype(int) - g.astype(int)) > 15, 
                              np.logical_and(r > g, r > b))
        
        # Combine rules
        mask = np.logical_and(rule1, np.logical_and(rule2, rule3))
        
        # Convert to uint8
        mask = mask.astype(np.uint8) * 255
        
        # Apply morphological operations to remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        return mask

def apply_skin_mask(frame, roi_bbox):
    """Apply skin segmentation to a specific ROI
    
    Args:
        frame: Input video frame
        roi_bbox: ROI bounding box as (x, y, width, height)
        
    Returns:
        Masked ROI with only skin pixels
    """
    # Extract ROI
    x, y, w, h = roi_bbox
    roi = frame[y:y+h, x:x+w]
    
    # Apply skin segmentation
    segmenter = SkinSegmenter()
    mask = segmenter.segment(roi)
    
    # Apply mask to ROI
    masked_roi = cv2.bitwise_and(roi, roi, mask=mask)
    
    return masked_roi