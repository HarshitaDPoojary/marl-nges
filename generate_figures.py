#!/usr/bin/env python3
"""
NGES Battle Figure Generator (v4 - Battle Optimized)
=====================================================
Generate publication-quality figures for ICLR 2026 workshop submissions.
Handles Battle environment specifics (map_size=18, dynamic agents, ~12-16 per side).

Usage:
    python generate_figures_battle.py --results ./results_battle --output ./figures_battle

Author: Manish Reddy Vuyyuru
"""

import argparse
import warnings
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy import stats

warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════════
# STYLE CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    try:
        plt.style.use('seaborn-whitegrid')
    except:
        plt.style.use('ggplot')

COLORS = {
    'independent': '#7f7f7f',
    'share_all': '#1f77b4',
    'super': '#ff7f0e',
    'nges': '#2ca02c',
    'novelty_only': '#9467bd',
    'random': '#d62728',
}

LABELS = {
    'independent': 'Independent DQN',
    'share_all': 'Share-All (100%)',
    'super': 'SUPER (TD-error)',
    'nges': 'NGES (Ours)',
    'novelty_only': 'Novelty Only',
    'random': 'Random 10%',
}

METHOD_ORDER = ['independent', 'random', 'novelty_only', 'share_all', 'super', 'nges']

plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'lines.linewidth': 2,
})


# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def load_eval_data(results_dir: Path, method: str, seeds: List[int], tau: int = 3):
    """Load evaluation data with support for tau suffixes."""
    all_rewards, steps = [], None
    
    for seed in seeds:
        # Try different filename patterns
        patterns = [
            f"{method}_seed{seed}_eval.csv",
            f"{method}_tau{tau}_seed{seed}_eval.csv",
        ]
        
        for pattern in patterns:
            path = results_dir / pattern
            if path.exists():
                try:
                    df = pd.read_csv(path)
                    if 'reward' in df.columns and len(df) > 0:
                        all_rewards.append(df['reward'].values)
                        if steps is None and 'step' in df.columns:
                            steps = df['step'].values
                        break
                except Exception as e:
                    print(f"Warning: Failed to load {path}: {e}")
    
    if not all_rewards:
        return None, None, None
    
    # Align lengths
    min_len = min(len(r) for r in all_rewards)
    if min_len == 0:
        return None, None, None
    
    all_rewards = np.array([r[:min_len] for r in all_rewards])
    if steps is not None:
        steps = steps[:min_len]
    
    return steps, np.mean(all_rewards, axis=0), np.std(all_rewards, axis=0)


def load_scatter_data(results_dir: Path, method: str, seed: int, tau: int = 3):
    """Load scatter data for TD vs novelty analysis."""
    patterns = [
        f"{method}_seed{seed}_scatter.csv",
        f"{method}_tau{tau}_seed{seed}_scatter.csv",
    ]
    
    for pattern in patterns:
        path = results_dir / pattern
        if path.exists():
            try:
                df = pd.read_csv(path)
                if len(df) > 0:
                    return df
            except Exception as e:
                print(f"Warning: Failed to load {path}: {e}")
    
    return None


def load_sharing_data(results_dir: Path, method: str, seed: int, tau: int = 3):
    """Load sharing statistics over time."""
    patterns = [
        f"{method}_seed{seed}_sharing.csv",
        f"{method}_tau{tau}_seed{seed}_sharing.csv",
    ]
    
    for pattern in patterns:
        path = results_dir / pattern
        if path.exists():
            try:
                df = pd.read_csv(path)
                if len(df) > 0:
                    return df
            except Exception as e:
                print(f"Warning: Failed to load {path}: {e}")
    
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1: LEARNING CURVES
# ═══════════════════════════════════════════════════════════════════════════════

def plot_learning_curves(results_dir: Path, output_dir: Path, methods: List[str], seeds: List[int], tau: int = 3):
    """Plot learning curves comparing all methods."""
    print("\n[Figure 1] Learning Curves...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    plotted_any = False
    
    for method in methods:
        steps, mean_r, std_r = load_eval_data(results_dir, method, seeds, tau)
        if steps is None:
            print(f"  Warning: No data for {method}")
            continue
        
        if len(steps) == 0:
            continue
        
        plotted_any = True
        print(f"  Loaded {method}: {len(steps)} evaluation points")
        
        # Use thousands for small step counts, millions for large
        if steps[-1] < 100_000:
            steps_display = steps / 1000
            xlabel = 'Training Steps (Thousands)'
        else:
            steps_display = steps / 1e6
            xlabel = 'Training Steps (Millions)'
        
        # Add big markers when we have few points
        marker = 'o' if len(steps) < 10 else None
        markersize = 10 if len(steps) < 10 else 0
        
        ax.plot(steps_display, mean_r, label=LABELS[method], color=COLORS[method], 
                linewidth=2.5, marker=marker, markersize=markersize, 
                markeredgecolor='white', markeredgewidth=1.5)
        
        if len(seeds) > 1 and std_r is not None:
            ax.fill_between(steps_display, mean_r - std_r, mean_r + std_r, 
                            color=COLORS[method], alpha=0.2)
    
    if not plotted_any:
        print("  Error: No data!")
        plt.close()
        return
    
    ax.set_xlabel(xlabel, fontweight='bold')
    ax.set_ylabel('Episode Reward', fontweight='bold')
    ax.set_title('Learning Curves: MAgent2 Battle (map_size=18)', fontweight='bold', pad=20)
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = output_dir / 'fig1_learning_curves.pdf'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {output_path}")
    plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: FAMILIARITY PARADOX (TD vs NOVELTY)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_familiarity_paradox(results_dir: Path, output_dir: Path, seeds: List[int], tau: int = 3):
    """Plot NGES scatter showing familiar high-TD experiences."""
    print("\n[Figure 2] Familiarity Paradox...")
    
    # Load NGES scatter data
    all_data = []
    for seed in seeds:
        df = load_scatter_data(results_dir, 'nges', seed, tau)
        if df is not None:
            all_data.append(df)
    
    if not all_data:
        print("  Warning: No NGES scatter data found")
        return
    
    # Combine all seeds
    combined = pd.concat(all_data, ignore_index=True)
    
    # Sample for visualization (too many points slow down plotting)
    if len(combined) > 10000:
        combined = combined.sample(10000, random_state=42)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Categorize experiences
    passes_td = combined['passes_td'] == 1
    is_novel = combined['is_novel'] == 1
    
    # Four categories
    novel_low_td = ~passes_td & is_novel
    novel_high_td = passes_td & is_novel
    familiar_low_td = ~passes_td & ~is_novel
    familiar_high_td = passes_td & ~is_novel
    
    # Plot each category
    alpha = 0.4
    s = 20
    
    ax.scatter(combined.loc[novel_low_td, 'visit_count'], 
              combined.loc[novel_low_td, 'td_error'],
              c='lightblue', s=s, alpha=alpha, label='Novel, Low TD')
    
    ax.scatter(combined.loc[novel_high_td, 'visit_count'], 
              combined.loc[novel_high_td, 'td_error'],
              c='green', s=s, alpha=alpha, label='Novel, High TD (Shared)')
    
    ax.scatter(combined.loc[familiar_low_td, 'visit_count'], 
              combined.loc[familiar_low_td, 'td_error'],
              c='lightgray', s=s, alpha=alpha, label='Familiar, Low TD')
    
    ax.scatter(combined.loc[familiar_high_td, 'visit_count'], 
              combined.loc[familiar_high_td, 'td_error'],
              c='red', s=s, alpha=alpha, label='Familiar, High TD (Blocked)')
    
    # Add threshold lines
    if len(combined) > 0:
        td_threshold = combined['td_error'].quantile(0.90)
        ax.axhline(y=td_threshold, color='orange', linestyle='--', linewidth=1.5, 
                  label=f'TD Threshold (90%ile)', alpha=0.7)
    
    ax.axvline(x=tau, color='purple', linestyle='--', linewidth=1.5,
              label=f'Novelty Threshold (τ={tau})', alpha=0.7)
    
    # Statistics
    n_total = len(combined)
    n_blocked = familiar_high_td.sum()
    n_shared = novel_high_td.sum()
    blocking_rate = (n_blocked / n_total * 100) if n_total > 0 else 0
    
    ax.set_xlabel('Visit Count', fontweight='bold')
    ax.set_ylabel('TD Error', fontweight='bold')
    ax.set_title(f'Familiarity Paradox: NGES Blocking Rate = {blocking_rate:.1f}%', 
                fontweight='bold', pad=20)
    ax.legend(loc='upper right', framealpha=0.9, fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    
    plt.tight_layout()
    output_path = output_dir / 'fig2_familiarity_paradox.pdf'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {output_path}")
    print(f"    Blocking rate: {blocking_rate:.1f}% ({n_blocked:,} / {n_total:,})")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3: BLOCKING RATE OVER TIME
# ═══════════════════════════════════════════════════════════════════════════════

def plot_blocking_rate(results_dir: Path, output_dir: Path, seeds: List[int], tau: int = 3):
    """Plot how NGES blocking rate evolves during training."""
    print("\n[Figure 3] Blocking Rate Over Time...")
    
    # Load sharing data
    all_data = []
    for seed in seeds:
        df = load_sharing_data(results_dir, 'nges', seed, tau)
        if df is not None:
            all_data.append(df)
    
    if not all_data:
        print("  Warning: No NGES sharing data found")
        return
    
    # Find common step range
    min_len = min(len(df) for df in all_data)
    aligned = [df.iloc[:min_len].copy() for df in all_data]
    
    # Extract steps and blocking rates
    steps = aligned[0]['step'].values / 1e6  # Convert to millions
    blocking_rates = np.array([df['blocking_rate'].values * 100 for df in aligned])
    
    mean_br = blocking_rates.mean(axis=0)
    std_br = blocking_rates.std(axis=0)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(steps, mean_br, color=COLORS['nges'], linewidth=2, label='NGES Blocking Rate')
    ax.fill_between(steps, mean_br - std_br, mean_br + std_br, 
                    color=COLORS['nges'], alpha=0.2)
    
    # Add reference line at 50%
    ax.axhline(y=50, color='gray', linestyle='--', linewidth=1, alpha=0.5, label='50% Reference')
    
    ax.set_xlabel('Training Steps (Millions)', fontweight='bold')
    ax.set_ylabel('Blocking Rate (%)', fontweight='bold')
    ax.set_title('NGES Blocking Rate Evolution', fontweight='bold', pad=20)
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)
    
    plt.tight_layout()
    output_path = output_dir / 'fig3_blocking_rate.pdf'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {output_path}")
    print(f"    Final blocking rate: {mean_br[-1]:.1f}% ± {std_br[-1]:.1f}%")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4: FINAL RESULTS BAR CHART
# ═══════════════════════════════════════════════════════════════════════════════

def plot_final_results(results_dir: Path, output_dir: Path, methods: List[str], seeds: List[int], tau: int = 3):
    """Bar chart of final performance for all methods."""
    print("\n[Figure 4] Final Results Comparison...")
    
    final_rewards = {}
    
    for method in methods:
        steps, mean_r, std_r = load_eval_data(results_dir, method, seeds, tau)
        if steps is None:
            continue
        
        # Take last 20% of training for stable estimate
        last_20pct = int(len(mean_r) * 0.8)
        final_mean = mean_r[last_20pct:].mean()
        final_std = std_r[last_20pct:].mean()
        
        final_rewards[method] = (final_mean, final_std)
    
    if not final_rewards:
        print("  Warning: No data found")
        return
    
    # Sort by performance
    sorted_methods = sorted(final_rewards.keys(), key=lambda m: final_rewards[m][0], reverse=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x_pos = np.arange(len(sorted_methods))
    means = [final_rewards[m][0] for m in sorted_methods]
    stds = [final_rewards[m][1] for m in sorted_methods]
    colors_list = [COLORS[m] for m in sorted_methods]
    labels_list = [LABELS[m] for m in sorted_methods]
    
    bars = ax.bar(x_pos, means, yerr=stds, color=colors_list, alpha=0.8, 
                  capsize=5, error_kw={'linewidth': 2})
    
    # Add value labels on bars
    for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + std + 1,
                f'{mean:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels_list, rotation=15, ha='right')
    ax.set_ylabel('Final Episode Reward', fontweight='bold')
    ax.set_title('Final Performance Comparison (Last 20% of Training)', fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_path = output_dir / 'fig4_final_results.pdf'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {output_path}")
    
    # Print results table
    print("\n  Final Results:")
    for method in sorted_methods:
        mean, std = final_rewards[method]
        print(f"    {LABELS[method]:25s}: {mean:6.1f} ± {std:5.1f}")
    
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 5: BANDWIDTH VS PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════════

def plot_bandwidth_performance(results_dir: Path, output_dir: Path, methods: List[str], seeds: List[int], tau: int = 3):
    """Scatter plot: share rate vs performance."""
    print("\n[Figure 5] Bandwidth vs Performance...")
    
    data_points = []
    
    for method in methods:
        # Get final performance
        steps, mean_r, std_r = load_eval_data(results_dir, method, seeds, tau)
        if steps is None:
            continue
        
        last_20pct = int(len(mean_r) * 0.8)
        final_perf = mean_r[last_20pct:].mean()
        
        # Get average share rate
        share_rates = []
        for seed in seeds:
            df = load_sharing_data(results_dir, method, seed, tau)
            if df is not None and 'share_rate' in df.columns:
                share_rates.append(df['share_rate'].iloc[-100:].mean() * 100)
        
        if share_rates:
            avg_share_rate = np.mean(share_rates)
            data_points.append((method, avg_share_rate, final_perf))
    
    if not data_points:
        print("  Warning: No data found")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for method, share_rate, perf in data_points:
        ax.scatter(share_rate, perf, s=200, color=COLORS[method], 
                  label=LABELS[method], alpha=0.8, edgecolors='black', linewidth=1.5)
        
        # Add method name next to point
        ax.annotate(method.upper(), (share_rate, perf), 
                   xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    ax.set_xlabel('Share Rate (%)', fontweight='bold')
    ax.set_ylabel('Final Performance', fontweight='bold')
    ax.set_title('Bandwidth vs Performance Trade-off', fontweight='bold', pad=20)
    ax.legend(loc='best', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = output_dir / 'fig5_bandwidth_performance.pdf'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.savefig(output_path.with_suffix('.png'), dpi=150, bbox_inches='tight')
    print(f"  ✓ Saved: {output_path}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# TABLE: RESULTS SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

def generate_results_table(results_dir: Path, output_dir: Path, methods: List[str], seeds: List[int], tau: int = 3):
    """Generate LaTeX table of results."""
    print("\n[Table] Results Summary...")
    
    results = {}
    
    for method in methods:
        # Performance
        steps, mean_r, std_r = load_eval_data(results_dir, method, seeds, tau)
        if steps is None:
            continue
        
        last_20pct = int(len(mean_r) * 0.8)
        final_perf = mean_r[last_20pct:].mean()
        final_std = std_r[last_20pct:].mean()
        
        # Share rate
        share_rates = []
        for seed in seeds:
            df = load_sharing_data(results_dir, method, seed, tau)
            if df is not None and 'share_rate' in df.columns:
                share_rates.append(df['share_rate'].iloc[-100:].mean() * 100)
        
        avg_share = np.mean(share_rates) if share_rates else 0
        
        # Blocking rate (for NGES)
        blocking_rate = 0
        if method == 'nges':
            blocking_rates = []
            for seed in seeds:
                df = load_sharing_data(results_dir, method, seed, tau)
                if df is not None and 'blocking_rate' in df.columns:
                    blocking_rates.append(df['blocking_rate'].iloc[-100:].mean() * 100)
            blocking_rate = np.mean(blocking_rates) if blocking_rates else 0
        
        results[method] = {
            'perf': final_perf,
            'std': final_std,
            'share': avg_share,
            'block': blocking_rate
        }
    
    # Generate LaTeX table
    latex = []
    latex.append("\\begin{table}[h]")
    latex.append("\\centering")
    latex.append("\\caption{MAgent2 Battle Results (map\\_size=18, $\\tau$=" + str(tau) + ")}")
    latex.append("\\begin{tabular}{lccc}")
    latex.append("\\toprule")
    latex.append("Method & Final Reward & Share Rate (\\%) & Blocking Rate (\\%) \\\\")
    latex.append("\\midrule")
    
    for method in METHOD_ORDER:
        if method not in results:
            continue
        
        r = results[method]
        label = LABELS[method]
        perf_str = f"{r['perf']:.1f} $\\pm$ {r['std']:.1f}"
        share_str = f"{r['share']:.1f}"
        block_str = f"{r['block']:.1f}" if method == 'nges' else "---"
        
        # Bold the best performance
        if method == max(results.keys(), key=lambda m: results[m]['perf']):
            perf_str = f"\\textbf{{{perf_str}}}"
        
        latex.append(f"{label} & {perf_str} & {share_str} & {block_str} \\\\")
    
    latex.append("\\bottomrule")
    latex.append("\\end{tabular}")
    latex.append("\\end{table}")
    
    # Save
    output_path = output_dir / 'results_table.tex'
    with open(output_path, 'w') as f:
        f.write('\n'.join(latex))
    
    print(f"  ✓ Saved: {output_path}")
    
    # Also print to console
    print("\n  Results Table:")
    print(f"  {'Method':<25} {'Reward':<20} {'Share %':<10} {'Block %':<10}")
    print("  " + "-" * 65)
    for method in METHOD_ORDER:
        if method not in results:
            continue
        r = results[method]
        print(f"  {LABELS[method]:<25} {r['perf']:6.1f} ± {r['std']:4.1f}      {r['share']:6.1f}     {r['block']:6.1f}")

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Generate NGES Battle Figures')
    parser.add_argument('--results', type=str, default='./results_battle',
                       help='Results directory')
    parser.add_argument('--output', type=str, default='./figures_battle',
                       help='Output directory for figures')
    parser.add_argument('--methods', nargs='+', 
                       default=['independent', 'share_all', 'random', 'novelty_only', 'super', 'nges'],
                       help='Methods to plot')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44],
                       help='Seeds to aggregate')
    parser.add_argument('--tau', type=int, default=3,
                       help='Novelty threshold tau')
    args = parser.parse_args()
    
    results_dir = Path(args.results)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("NGES Battle Figure Generation")
    print("=" * 70)
    print(f"Results: {results_dir}")
    print(f"Output: {output_dir}")
    print(f"Methods: {args.methods}")
    print(f"Seeds: {args.seeds}")
    print(f"Tau: {args.tau}")
    
    # Generate figures
    plot_learning_curves(results_dir, output_dir, args.methods, args.seeds, args.tau)
    plot_familiarity_paradox(results_dir, output_dir, args.seeds, args.tau)
    plot_blocking_rate(results_dir, output_dir, args.seeds, args.tau)
    plot_final_results(results_dir, output_dir, args.methods, args.seeds, args.tau)
    plot_bandwidth_performance(results_dir, output_dir, args.methods, args.seeds, args.tau)
    generate_results_table(results_dir, output_dir, args.methods, args.seeds, args.tau)
    
    print("\n" + "=" * 70)
    print("Figure generation complete! ✓")
    print("=" * 70)
    print(f"\nGenerated figures in: {output_dir}")
    print("  • fig1_learning_curves.pdf")
    print("  • fig2_familiarity_paradox.pdf")
    print("  • fig3_blocking_rate.pdf")
    print("  • fig4_final_results.pdf")
    print("  • fig5_bandwidth_performance.pdf")
    print("  • results_table.tex")
    print()
    
if __name__ == '__main__':
    main()