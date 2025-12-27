import numpy as np
import cv2

class BaselineMethod:
    """Base class for baseline rPPG methods"""
    
    def __init__(self, name):
        self.name = name
    
    def extract_signal(self, frames, rois):
        """Extract rPPG signal from video frames
        
        Args:
            frames: List of video frames
            rois: List of ROI bounding boxes for each frame
            
        Returns:
            Extracted rPPG signal
        """
        raise NotImplementedError("Subclasses must implement this method")

class GreenMethod(BaselineMethod):
    """Green channel method
    
    Reference: Verkruysse, W., Svaasand, L. O., & Nelson, J. S. (2008).
    Remote plethysmographic imaging using ambient light.
    """
    
    def __init__(self):
        super().__init__("Green")
    
    def extract_signal(self, frames, rois):
        """Extract rPPG signal using green channel"""
        # Initialize signal array
        signal = []
        
        # Process each frame
        for i, (frame, roi) in enumerate(zip(frames, rois)):
            if roi is None:
                # Skip frames with no ROI
                continue
            
            # Extract ROI
            x, y, w, h = roi
            roi_pixels = frame[y:y+h, x:x+w]
            
            # Apply skin segmentation
            from src.preprocessing.skin_segmentation import SkinSegmenter
            segmenter = SkinSegmenter()
            mask = segmenter.segment(roi_pixels)
            
            # Apply mask
            masked_roi = cv2.bitwise_and(roi_pixels, roi_pixels, mask=mask)
            
            # Extract green channel and calculate average
            if np.sum(mask) > 0:  # Check if any skin pixels were detected
                g = masked_roi[:, :, 1]
                g_avg = np.sum(g) / np.sum(mask)
                signal.append(g_avg)
        
        return np.array(signal)

class ChromMethod(BaselineMethod):
    """CHROM method
    
    Reference: De Haan, G., & Jeanne, V. (2013).
    Robust pulse rate from chrominance-based rPPG.
    """
    
    def __init__(self):
        super().__init__("CHROM")
    
    def extract_signal(self, frames, rois):
        """Extract rPPG signal using CHROM method"""
        # Extract raw RGB signals
        from src.signal_processing.color_transforms import extract_raw_signal
        raw_signal = extract_raw_signal(frames, rois)
        
        if len(raw_signal) < 2:
            return np.array([])
        
        # Split channels
        b = raw_signal[:, 0].astype(float)
        g = raw_signal[:, 1].astype(float)
        r = raw_signal[:, 2].astype(float)
        
        # Normalize
        b_n = b / np.mean(b)
        g_n = g / np.mean(g)
        r_n = r / np.mean(r)
        
        # Calculate X and Y signals
        x = 3 * r_n - 2 * g_n
        y = 1.5 * r_n + g_n - 1.5 * b_n
        
        # Calculate alpha
        alpha = np.std(x) / np.std(y)
        
        # Calculate final signal
        signal = x - alpha * y
        
        return signal

class PBVMethod(BaselineMethod):
    """PBV method
    
    Reference: Wang, W., den Brinker, A. C., Stuijk, S., & de Haan, G. (2017).
    Algorithmic principles of remote PPG.
    """
    
    def __init__(self):
        super().__init__("PBV")
    
    def extract_signal(self, frames, rois):
        """Extract rPPG signal using PBV method"""
        # Extract raw RGB signals
        from src.signal_processing.color_transforms import extract_raw_signal
        raw_signal = extract_raw_signal(frames, rois)
        
        if len(raw_signal) < 2:
            return np.array([])
        
        # Split channels
        b = raw_signal[:, 0].astype(float)
        g = raw_signal[:, 1].astype(float)
        r = raw_signal[:, 2].astype(float)
        
        # Normalize
        b_n = b / np.mean(b)
        g_n = g / np.mean(g)
        r_n = r / np.mean(r)
        
        # Stack channels
        C = np.vstack((r_n, g_n, b_n))
        
        # Blood volume pulse vector (approximate)
        pbv = np.array([0.3, 0.6, 0.1])  # Simplified PBV vector
        
        # Project onto PBV direction
        signal = np.dot(pbv, C)
        
        return signal

class POSMethod(BaselineMethod):
    """POS method
    
    Reference: Wang, W., den Brinker, A. C., Stuijk, S., & de Haan, G. (2017).
    Robust heart rate from fitness videos.
    """
    
    def __init__(self):
        super().__init__("POS")
    
    def extract_signal(self, frames, rois):
        """Extract rPPG signal using POS method"""
        # Extract raw RGB signals
        from src.signal_processing.color_transforms import extract_raw_signal
        raw_signal = extract_raw_signal(frames, rois)
        
        if len(raw_signal) < 2:
            return np.array([])
        
        # Split channels
        b = raw_signal[:, 0].astype(float)
        g = raw_signal[:, 1].astype(float)
        r = raw_signal[:, 2].astype(float)
        
        # Normalize
        b_n = b / np.mean(b)
        g_n = g / np.mean(g)
        r_n = r / np.mean(r)
        
        # Calculate S1 and S2
        S1 = r_n - g_n
        S2 = 0.5 * r_n + 0.5 * g_n - b_n
        
        # Calculate alpha
        alpha = np.std(S1) / np.std(S2)
        
        # Calculate final signal
        signal = S1 - alpha * S2
        
        return signal

class ICAMethod(BaselineMethod):
    """ICA method
    
    Reference: Poh, M. Z., McDuff, D. J., & Picard, R. W. (2010).
    Non-contact, automated cardiac pulse measurements using video imaging and blind source separation.
    """
    
    def __init__(self):
        super().__init__("ICA")
    
    def extract_signal(self, frames, rois):
        """Extract rPPG signal using ICA method"""
        # Extract raw RGB signals
        from src.signal_processing.color_transforms import extract_raw_signal
        raw_signal = extract_raw_signal(frames, rois)
        
        if len(raw_signal) < 10:  # Need enough samples for ICA
            # Fall back to green channel
            return raw_signal[:, 1] if len(raw_signal) > 0 else np.array([])
        
        # Apply ICA
        from src.signal_processing.bss import apply_bss
        signal = apply_bss(raw_signal, method='ica')
        
        return signal

def get_baseline_method(method_name):
    """Get baseline method by name
    
    Args:
        method_name: Name of the method
        
    Returns:
        BaselineMethod instance
    """
    methods = {
        'green': GreenMethod(),
        'chrom': ChromMethod(),
        'pbv': PBVMethod(),
        'pos': POSMethod(),
        'ica': ICAMethod()
    }
    
    method_name = method_name.lower()
    if method_name in methods:
        return methods[method_name]
    else:
        raise ValueError(f"Unknown method: {method_name}")

def run_baseline_method(frames, rois, method_name, apply_filtering=True):
    """Run baseline method on video frames
    
    Args:
        frames: List of video frames
        rois: List of ROI bounding boxes for each frame
        method_name: Name of the method to use
        apply_filtering: Whether to apply filtering to the signal
        
    Returns:
        Extracted rPPG signal
    """
    # Get method
    method = get_baseline_method(method_name)
    
    # Extract signal
    signal = method.extract_signal(frames, rois)
    
    if len(signal) < 2:
        return np.array([])
    
    # Apply filtering if requested
    if apply_filtering:
        from src.signal_processing.filtering import process_signal
        signal = process_signal(signal)
    
    return signal