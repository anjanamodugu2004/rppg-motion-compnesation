import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

def paired_t_test(method1_results, method2_results, metric='bpm_error', alpha=0.05):
    """Perform paired t-test to compare two methods
    
    Args:
        method1_results: Results from first method
        method2_results: Results from second method
        metric: Metric to compare
        alpha: Significance level
        
    Returns:
        Dictionary with t-statistic, p-value, and significance
    """
    # Extract the metric values
    values1 = np.array([result[metric] for result in method1_results])
    values2 = np.array([result[metric] for result in method2_results])
    
    # Perform paired t-test
    t_stat, p_value = stats.ttest_rel(values1, values2)
    
    # Determine significance
    significant = p_value < alpha
    
    return {
        't_statistic': t_stat,
        'p_value': p_value,
        'significant': significant,
        'better_method': 'method1' if np.mean(values1) < np.mean(values2) else 'method2'
    }

def wilcoxon_test(method1_results, method2_results, metric='bpm_error', alpha=0.05):
    """Perform Wilcoxon signed-rank test to compare two methods
    
    Args:
        method1_results: Results from first method
        method2_results: Results from second method
        metric: Metric to compare
        alpha: Significance level
        
    Returns:
        Dictionary with test statistic, p-value, and significance
    """
    # Extract the metric values
    values1 = np.array([result[metric] for result in method1_results])
    values2 = np.array([result[metric] for result in method2_results])
    
    # Perform Wilcoxon signed-rank test
    w_stat, p_value = stats.wilcoxon(values1, values2)
    
    # Determine significance
    significant = p_value < alpha
    
    return {
        'w_statistic': w_stat,
        'p_value': p_value,
        'significant': significant,
        'better_method': 'method1' if np.mean(values1) < np.mean(values2) else 'method2'
    }

def anova_test(method_results_list, method_names, metric='bpm_error', alpha=0.05):
    """Perform one-way ANOVA to compare multiple methods
    
    Args:
        method_results_list: List of results from different methods
        method_names: Names of the methods
        metric: Metric to compare
        alpha: Significance level
        
    Returns:
        Dictionary with F-statistic, p-value, and significance
    """
    # Extract the metric values for each method
    values_list = []
    for results in method_results_list:
        values = np.array([result[metric] for result in results])
        values_list.append(values)
    
    # Perform one-way ANOVA
    f_stat, p_value = stats.f_oneway(*values_list)
    
    # Determine significance
    significant = p_value < alpha
    
    # Find the best method (lowest mean value)
    mean_values = [np.mean(values) for values in values_list]
    best_method_idx = np.argmin(mean_values)
    best_method = method_names[best_method_idx]
    
    return {
        'f_statistic': f_stat,
        'p_value': p_value,
        'significant': significant,
        'best_method': best_method
    }

def create_boxplot(method_results_list, method_names, metric='bpm_error', title=None):
    """Create boxplot to compare methods
    
    Args:
        method_results_list: List of results from different methods
        method_names: Names of the methods
        metric: Metric to compare
        title: Plot title
        
    Returns:
        Matplotlib figure
    """
    # Extract the metric values for each method
    data = []
    for results in method_results_list:
        values = [result[metric] for result in results]
        data.append(values)
    
    # Create figure
    plt.figure(figsize=(10, 6))
    
    # Create boxplot
    sns.boxplot(data=data)
    
    # Set labels
    plt.xticks(range(len(method_names)), method_names)
    plt.ylabel(metric)
    
    if title is None:
        title = f"{metric} Comparison"
    plt.title(title)
    
    # Add mean values as text
    for i, values in enumerate(data):
        mean_val = np.mean(values)
        plt.text(i, np.max(values) * 1.05, f"Mean: {mean_val:.2f}", 
                 ha='center', va='bottom', fontweight='bold')
    
    return plt.gcf()

def create_correlation_matrix(results, metrics):
    """Create correlation matrix between different metrics
    
    Args:
        results: List of result dictionaries
        metrics: List of metrics to include
        
    Returns:
        Matplotlib figure
    """
    # Extract metrics into a DataFrame
    data = {}
    for metric in metrics:
        data[metric] = [result[metric] for result in results if metric in result]
    
    df = pd.DataFrame(data)
    
    # Calculate correlation matrix
    corr_matrix = df.corr()
    
    # Create figure
    plt.figure(figsize=(10, 8))
    
    # Create heatmap
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
    
    plt.title('Correlation Matrix of Metrics')
    
    return plt.gcf()

def analyze_motion_impact(results, motion_levels):
    """Analyze the impact of motion on performance
    
    Args:
        results: List of result dictionaries
        motion_levels: List of motion magnitude values for each result
        
    Returns:
        Dictionary with analysis results
    """
    # Ensure same length
    if len(results) != len(motion_levels):
        raise ValueError("Results and motion levels must have the same length")
    
    # Group results by motion level
    low_motion_idx = [i for i, m in enumerate(motion_levels) if m < 0.5]
    medium_motion_idx = [i for i, m in enumerate(motion_levels) if 0.5 <= m < 1.0]
    high_motion_idx = [i for i, m in enumerate(motion_levels) if m >= 1.0]
    
    # Extract BPM errors for each group
    low_motion_errors = [results[i]['bpm_error'] for i in low_motion_idx if 'bpm_error' in results[i]]
    medium_motion_errors = [results[i]['bpm_error'] for i in medium_motion_idx if 'bpm_error' in results[i]]
    high_motion_errors = [results[i]['bpm_error'] for i in high_motion_idx if 'bpm_error' in results[i]]
    
    # Calculate statistics
    stats_low = {
        'count': len(low_motion_errors),
        'mean': np.mean(low_motion_errors) if low_motion_errors else None,
        'std': np.std(low_motion_errors) if low_motion_errors else None
    }
    
    stats_medium = {
        'count': len(medium_motion_errors),
        'mean': np.mean(medium_motion_errors) if medium_motion_errors else None,
        'std': np.std(medium_motion_errors) if medium_motion_errors else None
    }
    
    stats_high = {
        'count': len(high_motion_errors),
        'mean': np.mean(high_motion_errors) if high_motion_errors else None,
        'std': np.std(high_motion_errors) if high_motion_errors else None
    }
    
    # Perform ANOVA if all groups have data
    anova_result = None
    if low_motion_errors and medium_motion_errors and high_motion_errors:
        f_stat, p_value = stats.f_oneway(low_motion_errors, medium_motion_errors, high_motion_errors)
        anova_result = {
            'f_statistic': f_stat,
            'p_value': p_value,
            'significant': p_value < 0.05
        }
    
    return {
        'low_motion': stats_low,
        'medium_motion': stats_medium,
        'high_motion': stats_high,
        'anova': anova_result
    }

def plot_motion_impact(results, motion_levels, metric='bpm_error'):
    """Plot the impact of motion on performance
    
    Args:
        results: List of result dictionaries
        motion_levels: List of motion magnitude values for each result
        metric: Metric to analyze
        
    Returns:
        Matplotlib figure
    """
    # Extract metric values
    metric_values = [result[metric] for result in results if metric in result]
    
    # Ensure same length
    if len(metric_values) != len(motion_levels):
        motion_levels = motion_levels[:len(metric_values)]
    
    # Create scatter plot
    plt.figure(figsize=(10, 6))
    
    plt.scatter(motion_levels, metric_values, alpha=0.7)
    
    # Add trend line
    z = np.polyfit(motion_levels, metric_values, 1)
    p = np.poly1d(z)
    plt.plot(motion_levels, p(motion_levels), "r--", alpha=0.7)
    
    # Calculate correlation
    corr, p_value = stats.pearsonr(motion_levels, metric_values)
    
    plt.xlabel('Motion Magnitude')
    plt.ylabel(metric)
    plt.title(f'Impact of Motion on {metric}')
    plt.grid(True)
    
    # Add correlation information
    plt.figtext(0.15, 0.85, 
                f'Correlation: {corr:.2f}\n'
                f'p-value: {p_value:.4f}\n'
                f'Significant: {\'Yes\' if p_value < 0.05 else \'No\'}', 
                bbox=dict(facecolor='white', alpha=0.8))
    
    return plt.gcf()