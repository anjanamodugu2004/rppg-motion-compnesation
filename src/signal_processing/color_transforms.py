import numpy as np
import cv2
import yaml

class ColorTransformer:
    """Color transformation methods for rPPG signal extraction"""
    
    def __init__(self, config_path="config/algorithm_config.yaml"):
        # Load configuration
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)['signal_processing']
        
        self.method = self.config.get('color_transform', 'chrom')
    
    def transform(self, roi_pixels):
        """Apply color transformation to extract rPPG signal
        
        Args:
            roi_pixels: ROI pixel values (can be multiple frames)
            
        Returns:
            Extracted rPPG signal
        """
        if self.method == 'green':
            return self._green_channel(roi_pixels)
        elif self.method == 'chrom':
            return self._chrom(roi_pixels)
        elif self.method == 'pbv':
            return self._pbv(roi_pixels)
        elif self.method == 'pos':
            return self._pos(roi_pixels)
        else:
            raise ValueError(f"Unsupported color transform method: {self.method}")
    
    def _green_channel(self, roi_pixels):
        """Extract rPPG signal using green channel"""
        # Extract green channel
        green = roi_pixels[:, 1]
        
        # Average green channel values
        if len(green.shape) > 1:
            green_avg = np.mean(green, axis=tuple(range(1, len(green.shape))))
        else:
            green_avg = green
        
        return green_avg
    
    def _chrom(self, roi_pixels):
        """Extract rPPG signal using CHROM method
        
        Reference: De Haan, G., & Jeanne, V. (2013). Robust pulse rate from 
        chrominance-based rPPG. IEEE Transactions on Biomedical Engineering.
        """
        # Split channels
        b = roi_pixels[:, 0].astype(float)
        g = roi_pixels[:, 1].astype(float)
        r = roi_pixels[:, 2].astype(float)
        
        # Average each channel
        if len(b.shape) > 1:
            b_avg = np.mean(b, axis=tuple(range(1, len(b.shape))))
            g_avg = np.mean(g, axis=tuple(range(1, len(g.shape))))
            r_avg = np.mean(r, axis=tuple(range(1, len(r.shape))))
        else:
            b_avg = b
            g_avg = g
            r_avg = r
        
        # Calculate X and Y signals
        x = 3 * r_avg - 2 * g_avg
        y = 1.5 * r_avg + g_avg - 1.5 * b_avg
        
        # Normalize
        xn = x / np.mean(x)
        yn = y / np.mean(y)
        
        # Calculate alpha
        alpha = np.std(xn) / np.std(yn)
        
        # Calculate final signal
        signal = xn - alpha * yn
        
        return signal
    
    def _pbv(self, roi_pixels):
        """Extract rPPG signal using PBV method
        
        Reference: Wang, W., den Brinker, A. C., Stuijk, S., & de Haan, G. (2017).
        Algorithmic principles of remote PPG. IEEE Transactions on Biomedical Engineering.
        """
        # Split channels
        b = roi_pixels[:, 0].astype(float)
        g = roi_pixels[:, 1].astype(float)
        r = roi_pixels[:, 2].astype(float)
        
        # Average each channel
        if len(b.shape) > 1:
            b_avg = np.mean(b, axis=tuple(range(1, len(b.shape))))
            g_avg = np.mean(g, axis=tuple(range(1, len(g.shape))))
            r_avg = np.mean(r, axis=tuple(range(1, len(r.shape))))
        else:
            b_avg = b
            g_avg = g
            r_avg = r
        
        # Normalize
        b_n = b_avg / np.mean(b_avg)
        g_n = g_avg / np.mean(g_avg)
        r_n = r_avg / np.mean(r_avg)
        
        # Stack channels
        C = np.vstack((r_n, g_n, b_n))
        
        # Blood volume pulse vector (approximate)
        pbv = np.array([0.3, 0.6, 0.1])  # Simplified PBV vector
        
        # Project onto PBV direction
        signal = np.dot(pbv, C)
        
        return signal
    
    def _pos(self, roi_pixels):
        """Extract rPPG signal using POS method
        
        Reference: Wang, W., den Brinker, A. C., Stuijk, S., & de Haan, G. (2017).
        Robust heart rate from fitness videos. Physiological Measurement.
        """
        # Split channels
        b = roi_pixels[:, 0].astype(float)
        g = roi_pixels[:, 1].astype(float)
        r = roi_pixels[:, 2].astype(float)
        
        # Average each channel
        if len(b.shape) > 1:
            b_avg = np.mean(b, axis=tuple(range(1, len(b.shape))))
            g_avg = np.mean(g, axis=tuple(range(1, len(g.shape))))
            r_avg = np.mean(r, axis=tuple(range(1, len(r.shape))))
        else:
            b_avg = b
            g_avg = g
            r_avg = r
        
        # Normalize
        b_n = b_avg / np.mean(b_avg)
        g_n = g_avg / np.mean(g_avg)
        r_n = r_avg / np.mean(r_avg)
        
        # Calculate S1 and S2
        S1 = r_n - g_n
        S2 = 0.5 * r_n + 0.5 * g_n - b_n
        
        # Calculate alpha
        alpha = np.std(S1) / np.std(S2)
        
        # Calculate final signal
        signal = S1 - alpha * S2
        
        return signal

def extract_raw_signal(frames, rois):
    """Extract raw RGB signals from a sequence of frames and ROIs
    
    Args:
        frames: List of video frames
        rois: List of ROI bounding boxes for each frame
        
    Returns:
        Raw RGB signals
    """
    # Initialize signal arrays
    signals = []
    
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
        
        # Calculate average RGB values (only from skin pixels)
        if np.sum(mask) > 0:  # Check if any skin pixels were detected
            b, g, r = cv2.split(masked_roi)
            b_avg = np.sum(b) / np.sum(mask)
            g_avg = np.sum(g) / np.sum(mask)
            r_avg = np.sum(r) / np.sum(mask)
            signals.append([b_avg, g_avg, r_avg])
    
    return np.array(signals)

def transform_signal(raw_signal, method='chrom'):
    """Transform raw RGB signal to rPPG signal
    
    Args:
        raw_signal: Raw RGB signal
        method: Color transformation method
        
    Returns:
        Transformed rPPG signal
    """
    transformer = ColorTransformer()
    transformer.method = method
    
    return transformer.transform(raw_signal)