import os
import argparse
import yaml
import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.preprocessing.face_detection import detect_face
from src.tracking.adaptive_roi import adaptive_roi_tracking, get_adaptive_roi
from src.preprocessing.motion_quantification import MotionQuantifier
from src.methods.baseline_methods import run_baseline_method
from src.methods.motion_compensation import MotionCompensatedRPPG, compare_methods_with_motion
from src.evaluation.metrics import evaluate_rppg, calculate_heart_rate
from src.evaluation.visualization import plot_signals, plot_spectrum, plot_heart_rate_comparison
from utils.data_loader import load_dataset_sample
from utils.video_utils import read_video, create_visualization_video

def process_video(video_path, output_dir, method='motion_compensated', visualize=True):
    """Process a video file to extract rPPG signal
    
    Args:
        video_path: Path to video file
        output_dir: Directory to save results
        method: rPPG method to use
        visualize: Whether to create visualization
        
    Returns:
        Extracted rPPG signal and heart rate
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Read video
    frames, fps = read_video(video_path)
    
    if not frames:
        print(f"Error: Could not read frames from {video_path}")
        return None, None
    
    print(f"Processing video: {video_path}")
    print(f"Number of frames: {len(frames)}")
    print(f"FPS: {fps}")
    
    # Extract rPPG signal
    if method == 'motion_compensated':
        # Use motion-compensated method
        rppg = MotionCompensatedRPPG()
        signal = rppg.extract_signal(frames)
    else:
        # Use baseline method
        signal = run_baseline_method(frames, [None] * len(frames), method)
    
    if len(signal) == 0:
        print(f"Error: Could not extract rPPG signal from {video_path}")
        return None, None
    
    # Calculate heart rate
    hr = calculate_heart_rate(signal, fps)
    print(f"Estimated heart rate: {hr:.1f} BPM")
    
    # Save signal to file
    signal_path = os.path.join(output_dir, 'rppg_signal.txt')
    np.savetxt(signal_path, signal)
    
    # Create visualizations
    if visualize:
        # Plot signal
        fig_signal = plot_signals([signal], ['rPPG'], fps, "rPPG Signal")
        fig_signal.savefig(os.path.join(output_dir, 'rppg_signal.png'))
        
        # Plot spectrum
        fig_spectrum = plot_spectrum(signal, fps, "rPPG Frequency Spectrum")
        fig_spectrum.savefig(os.path.join(output_dir, 'rppg_spectrum.png'))
        
        # Create visualization video
        if method == 'motion_compensated':
            # Track ROIs for visualization
            rois = [None] * len(frames)
            prev_roi = None
            
            for i in range(len(frames)):
                if i == 0:
                    # Detect face in the first frame
                    face_rect = detect_face(frames[i])
                    if face_rect is not None:
                        rois[i] = face_rect
                        prev_roi = face_rect
                else:
                    # Track ROI in subsequent frames
                    if prev_roi is not None:
                        # Quantify motion
                        motion_quantifier = MotionQuantifier()
                        motion_vectors, _ = motion_quantifier.quantify(frames[i-1], frames[i], prev_roi)
                        
                        # Track ROI
                        current_roi = adaptive_roi_tracking(frames[i], prev_roi, motion_vectors)
                        rois[i] = current_roi
                        prev_roi = current_roi
            
            # Create visualization video
            vis_path = os.path.join(output_dir, 'visualization.avi')
            create_visualization_video(frames, rois, {'rPPG': signal}, vis_path, fps)
    
    return signal, hr

def compare_methods(video_path, output_dir, visualize=True):
    """Compare different rPPG methods on a video
    
    Args:
        video_path: Path to video file
        output_dir: Directory to save results
        visualize: Whether to create visualization
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Read video
    frames, fps = read_video(video_path)
    
    if not frames:
        print(f"Error: Could not read frames from {video_path}")
        return
    
    print(f"Comparing methods on video: {video_path}")
    print(f"Number of frames: {len(frames)}")
    print(f"FPS: {fps}")
    
    # Compare methods
    results = compare_methods_with_motion(video_path)
    
    if not results:
        print(f"Error: Could not compare methods on {video_path}")
        return
    
    # Calculate heart rates
    heart_rates = {}
    for method, signal in results.items():
        if len(signal) > 0:
            hr = calculate_heart_rate(signal, fps)
            heart_rates[method] = hr
            print(f"{method}: {hr:.1f} BPM")
    
    # Create visualizations
    if visualize:
        # Plot signals
        fig_signals = plot_signals(
            [results[method] for method in results if len(results[method]) > 0],
            [method for method in results if len(results[method]) > 0],
            fps,
            "rPPG Signal Comparison"
        )
        fig_signals.savefig(os.path.join(output_dir, 'rppg_signals_comparison.png'))
        
        # Plot heart rates
        methods = list(heart_rates.keys())
        hrs = [heart_rates[method] for method in methods]
        
        plt.figure(figsize=(10, 6))
        plt.bar(methods, hrs)
        plt.xlabel('Method')
        plt.ylabel('Heart Rate (BPM)')
        plt.title('Heart Rate Comparison')
        plt.savefig(os.path.join(output_dir, 'heart_rates_comparison.png'))

def process_dataset(dataset_name, output_dir, method='motion_compensated', num_subjects=5):
    """Process multiple subjects from a dataset
    
    Args:
        dataset_name: Name of the dataset
        output_dir: Directory to save results
        method: rPPG method to use
        num_subjects: Number of subjects to process
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Load dataset configuration
    with open("config/dataset_config.yaml", 'r') as file:
        config = yaml.safe_load(file)['datasets']
    
    if dataset_name not in config:
        print(f"Error: Unknown dataset {dataset_name}")
        return
    
    # Process subjects
    results = []
    
    for i in range(num_subjects):
        subject_id = f"subject_{i+1}"
        
        try:
            # Load sample
            frames, ground_truth = load_dataset_sample(dataset_name, subject_id)
            
            if not frames:
                print(f"Error: Could not load frames for {subject_id}")
                continue
            
            # Create subject output directory
            subject_dir = os.path.join(output_dir, subject_id)
            os.makedirs(subject_dir, exist_ok=True)
            
            # Process video
            signal, hr = process_video(None, subject_dir, method, visualize=True)
            
            if signal is None:
                continue
            
            # Evaluate if ground truth is available
            if ground_truth is not None:
                # Ensure signals have the same length
                min_length = min(len(signal), len(ground_truth))
                signal = signal[:min_length]
                ground_truth = ground_truth[:min_length]
                
                # Evaluate
                eval_results = evaluate_rppg(signal, ground_truth)
                
                # Save results
                results.append({
                    'subject_id': subject_id,
                    'heart_rate': hr,
                    'ground_truth_hr': eval_results['ground_truth_hr'],
                    'bpm_error': eval_results['bpm_error'],
                    'pearson': eval_results['pearson'],
                    'snr': eval_results['snr']
                })
                
                # Print results
                print(f"Subject: {subject_id}")
                print(f"Estimated HR: {hr:.1f} BPM")
                print(f"Ground Truth HR: {eval_results['ground_truth_hr']:.1f} BPM")
                print(f"BPM Error: {eval_results['bpm_error']:.1f}")
                print(f"Pearson Correlation: {eval_results['pearson']:.3f}")
                print(f"SNR: {eval_results['snr']:.1f} dB")
                print()
                
                # Create comparison plot
                fig_comparison = plot_heart_rate_comparison(
                    [hr] * len(signal),
                    [eval_results['ground_truth_hr']] * len(signal),
                    title=f"Heart Rate Comparison - {subject_id}"
                )
                fig_comparison.savefig(os.path.join(subject_dir, 'hr_comparison.png'))
        
        except Exception as e:
            print(f"Error processing {subject_id}: {e}")
    
    # Save overall results
    if results:
        # Calculate average metrics
        avg_bpm_error = np.mean([r['bpm_error'] for r in results])
        avg_pearson = np.mean([r['pearson'] for r in results])
        avg_snr = np.mean([r['snr'] for r in results])
        
        print("Overall Results:")
        print(f"Average BPM Error: {avg_bpm_error:.1f}")
        print(f"Average Pearson Correlation: {avg_pearson:.3f}")
        print(f"Average SNR: {avg_snr:.1f} dB")
        
        # Create summary plot
        plt.figure(figsize=(10, 6))
        plt.bar([r['subject_id'] for r in results], [r['bpm_error'] for r in results])
        plt.xlabel('Subject')
        plt.ylabel('BPM Error')
        plt.title('BPM Error by Subject')
        plt.savefig(os.path.join(output_dir, 'bpm_error_summary.png'))

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='rPPG Motion Compensation')
    parser.add_argument('--mode', type=str, default='process', choices=['process', 'compare', 'dataset'],
                        help='Mode: process a single video, compare methods, or process a dataset')
    parser.add_argument('--input', type=str, required=True,
                        help='Input video file or dataset name')
    parser.add_argument('--output', type=str, default='results',
                        help='Output directory')
    parser.add_argument('--method', type=str, default='motion_compensated',
                        choices=['green', 'chrom', 'pos', 'pbv', 'ica', 'motion_compensated'],
                        help='rPPG method to use')
    parser.add_argument('--visualize', action='store_true',
                        help='Create visualizations')
    parser.add_argument('--num_subjects', type=int, default=5,
                        help='Number of subjects to process from dataset')
    
    args = parser.parse_args()
    
    if args.mode == 'process':
        process_video(args.input, args.output, args.method, args.visualize)
    elif args.mode == 'compare':
        compare_methods(args.input, args.output, args.visualize)
    elif args.mode == 'dataset':
        process_dataset(args.input, args.output, args.method, args.num_subjects)

if __name__ == '__main__':
    main()