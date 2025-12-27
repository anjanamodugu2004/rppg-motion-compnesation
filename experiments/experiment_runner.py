import os
import argparse
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from src.methods.baseline_methods import run_baseline_method
from src.methods.motion_compensation import MotionCompensatedRPPG, compare_methods_with_motion
from src.evaluation.metrics import evaluate_rppg, calculate_heart_rate
from src.evaluation.visualization import plot_signals, plot_spectrum, plot_heart_rate_comparison, plot_bland_altman
from src.evaluation.statistical_analysis import paired_t_test, wilcoxon_test, anova_test, create_boxplot, analyze_motion_impact, plot_motion_impact
from utils.data_loader import load_dataset_sample

class ExperimentRunner:
    """Class for running rPPG experiments"""
    
    def __init__(self, config_path="experiments/experiment_configs/default.yaml"):
        # Load configuration
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.dataset_name = self.config.get('dataset', 'ubfc_rppg')
        self.methods = self.config.get('methods', ['green', 'chrom', 'motion_compensated'])
        self.num_subjects = self.config.get('num_subjects', 10)
        self.output_dir = self.config.get('output_dir', 'experiment_results')
        self.metrics = self.config.get('metrics', ['bpm_error', 'pearson', 'snr'])
        self.visualize = self.config.get('visualize', True)
    
    def run(self):
        """Run the experiment"""
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Initialize results
        results = {method: [] for method in self.methods}
        motion_levels = []
        
        # Process each subject
        for i in range(self.num_subjects):
            subject_id = f"subject_{i+1}"
            
            try:
                # Load sample
                frames, ground_truth = load_dataset_sample(self.dataset_name, subject_id)
                
                if not frames or ground_truth is None:
                    print(f"Error: Could not load data for {subject_id}")
                    continue
                
                # Create subject output directory
                subject_dir = os.path.join(self.output_dir, subject_id)
                os.makedirs(subject_dir, exist_ok=True)
                
                # Quantify motion
                from src.preprocessing.motion_quantification import MotionQuantifier
                motion_quantifier = MotionQuantifier()
                
                motion_magnitudes = []
                for j in range(1, len(frames)):
                    _, motion_magnitude = motion_quantifier.quantify(frames[j-1], frames[j])
                    motion_magnitudes.append(motion_magnitude)
                
                avg_motion = np.mean(motion_magnitudes) if motion_magnitudes else 0
                motion_levels.append(avg_motion)
                
                print(f"Processing {subject_id} (Motion level: {avg_motion:.2f})")
                
                # Process with each method
                signals = {}
                
                for method in self.methods:
                    print(f"  Method: {method}")
                    
                    # Measure execution time
                    start_time = time.time()
                    
                    if method == 'motion_compensated':
                        # Use motion-compensated method
                        rppg = MotionCompensatedRPPG()
                        signal = rppg.extract_signal(frames)
                    else:
                        # Use baseline method
                        signal = run_baseline_method(frames, [None] * len(frames), method)
                    
                    execution_time = time.time() - start_time
                    
                    if len(signal) == 0:
                        print(f"    Error: Could not extract signal")
                        continue
                    
                    signals[method] = signal
                    
                    # Ensure signals have the same length
                    min_length = min(len(signal), len(ground_truth))
                    signal = signal[:min_length]
                    gt = ground_truth[:min_length]
                    
                    # Evaluate
                    eval_results = evaluate_rppg(signal, gt)
                    eval_results['execution_time'] = execution_time
                    eval_results['subject_id'] = subject_id
                    eval_results['motion_level'] = avg_motion
                    
                    # Add to results
                    results[method].append(eval_results)
                    
                    # Print results
                    print(f"    HR: {eval_results['predicted_hr']:.1f} BPM (GT: {eval_results['ground_truth_hr']:.1f} BPM)")
                    print(f"    Error: {eval_results['bpm_error']:.1f} BPM")
                    print(f"    Pearson: {eval_results['pearson']:.3f}")
                    print(f"    SNR: {eval_results['snr']:.1f} dB")
                    print(f"    Time: {execution_time:.2f} s")
                
                # Create visualizations for this subject
                if self.visualize and signals:
                    # Plot signals
                    fig_signals = plot_signals(
                        [signals[method] for method in signals],
                        list(signals.keys()),
                        30,  # Assuming 30 FPS
                        f"rPPG Signal Comparison - {subject_id}"
                    )
                    fig_signals.savefig(os.path.join(subject_dir, 'signal_comparison.png'))
                    plt.close(fig_signals)
                    
                    # Plot heart rates
                    hrs = [results[method][-1]['predicted_hr'] for method in self.methods if method in signals]
                    gt_hr = results[self.methods[0]][-1]['ground_truth_hr'] if self.methods[0] in signals else 0
                    
                    plt.figure(figsize=(10, 6))
                    plt.bar(list(signals.keys()), hrs)
                    plt.axhline(gt_hr, color='r', linestyle='--', label='Ground Truth')
                    plt.xlabel('Method')
                    plt.ylabel('Heart Rate (BPM)')
                    plt.title(f'Heart Rate Comparison - {subject_id}')
                    plt.legend()
                    plt.savefig(os.path.join(subject_dir, 'hr_comparison.png'))
                    plt.close()
            
            except Exception as e:
                print(f"Error processing {subject_id}: {e}")
        
        # Analyze results
        self._analyze_results(results, motion_levels)
    
    def _analyze_results(self, results, motion_levels):
        """Analyze experiment results"""
        # Check if we have results
        if not all(results.values()):
            print("Error: No results to analyze")
            return
        
        # Create summary DataFrame
        summary_data = []
        
        for method in self.methods:
            if not results[method]:
                continue
            
            # Calculate average metrics
            avg_bpm_error = np.mean([r['bpm_error'] for r in results[method]])
            avg_pearson = np.mean([r['pearson'] for r in results[method]])
            avg_snr = np.mean([r['snr'] for r in results[method]])
            avg_time = np.mean([r['execution_time'] for r in results[method]])
            
            summary_data.append({
                'Method': method,
                'BPM Error': avg_bpm_error,
                'Pearson': avg_pearson,
                'SNR': avg_snr,
                'Time (s)': avg_time
            })
        
        summary_df = pd.DataFrame(summary_data)
        
        # Print summary
        print("\nSummary Results:")
        print(summary_df.to_string(index=False))
        
        # Save summary to CSV
        summary_df.to_csv(os.path.join(self.output_dir, 'summary.csv'), index=False)
        
        # Create summary plots
        if self.visualize:
            # BPM error by method
            plt.figure(figsize=(10, 6))
            plt.bar(summary_df['Method'], summary_df['BPM Error'])
            plt.xlabel('Method')
            plt.ylabel('BPM Error')
            plt.title('Average BPM Error by Method')
            plt.savefig(os.path.join(self.output_dir, 'bpm_error_summary.png'))
            plt.close()
            
            # Pearson correlation by method
            plt.figure(figsize=(10, 6))
            plt.bar(summary_df['Method'], summary_df['Pearson'])
            plt.xlabel('Method')
            plt.ylabel('Pearson Correlation')
            plt.title('Average Pearson Correlation by Method')
            plt.savefig(os.path.join(self.output_dir, 'pearson_summary.png'))
            plt.close()
            
            # SNR by method
            plt.figure(figsize=(10, 6))
            plt.bar(summary_df['Method'], summary_df['SNR'])
            plt.xlabel('Method')
            plt.ylabel('SNR (dB)')
            plt.title('Average SNR by Method')
            plt.savefig(os.path.join(self.output_dir, 'snr_summary.png'))
            plt.close()
            
            # Execution time by method
            plt.figure(figsize=(10, 6))
            plt.bar(summary_df['Method'], summary_df['Time (s)'])
            plt.xlabel('Method')
            plt.ylabel('Execution Time (s)')
            plt.title('Average Execution Time by Method')
            plt.savefig(os.path.join(self.output_dir, 'time_summary.png'))
            plt.close()
            
            # Boxplot of BPM errors
            fig_boxplot = create_boxplot(
                [results[method] for method in self.methods if results[method]],
                [method for method in self.methods if results[method]],
                'bpm_error',
                'BPM Error Distribution by Method'
            )
            fig_boxplot.savefig(os.path.join(self.output_dir, 'bpm_error_boxplot.png'))
            plt.close(fig_boxplot)
            
            # Motion impact analysis
            if len(self.methods) > 0 and results[self.methods[0]]:
                # Analyze motion impact for each method
                for method in self.methods:
                    if not results[method]:
                        continue
                    
                    # Extract BPM errors
                    bpm_errors = [r['bpm_error'] for r in results[method]]
                    
                    # Plot motion impact
                    fig_motion = plot_motion_impact(
                        results[method],
                        motion_levels[:len(results[method])],
                        'bpm_error'
                    )
                    fig_motion.savefig(os.path.join(self.output_dir, f'motion_impact_{method}.png'))
                    plt.close(fig_motion)
        
        # Statistical tests
        if len(self.methods) >= 2:
            # Paired t-test between first two methods
            method1 = self.methods[0]
            method2 = self.methods[1]
            
            if results[method1] and results[method2]:
                t_test_result = paired_t_test(results[method1], results[method2], 'bpm_error')
                
                print(f"\nPaired t-test ({method1} vs {method2}):")
                print(f"t-statistic: {t_test_result['t_statistic']:.3f}")
                print(f"p-value: {t_test_result['p_value']:.4f}")
                print(f"Significant: {t_test_result['significant']}")
                print(f"Better method: {t_test_result['better_method']}")
                
                # Wilcoxon test
                w_test_result = wilcoxon_test(results[method1], results[method2], 'bpm_error')
                
                print(f"\nWilcoxon test ({method1} vs {method2}):")
                print(f"W-statistic: {w_test_result['w_statistic']:.3f}")
                print(f"p-value: {w_test_result['p_value']:.4f}")
                print(f"Significant: {w_test_result['significant']}")
                print(f"Better method: {w_test_result['better_method']}")
        
        if len(self.methods) > 2:
            # ANOVA test for all methods
            valid_methods = [method for method in self.methods if results[method]]
            valid_results = [results[method] for method in valid_methods]
            
            if len(valid_methods) > 2:
                anova_result = anova_test(valid_results, valid_methods, 'bpm_error')
                
                print(f"\nANOVA test (all methods):")
                print(f"F-statistic: {anova_result['f_statistic']:.3f}")
                print(f"p-value: {anova_result['p_value']:.4f}")
                print(f"Significant: {anova_result['significant']}")
                print(f"Best method: {anova_result['best_method']}")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='rPPG Experiment Runner')
    parser.add_argument('--config', type=str, default='experiments/experiment_configs/default.yaml',
                        help='Path to experiment configuration file')
    
    args = parser.parse_args()
    
    # Run experiment
    runner = ExperimentRunner(args.config)
    runner.run()

if __name__ == '__main__':
    main()