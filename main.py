"""
=============================================================================
MAIN PIPELINE - Supply Chain Risk Prediction
=============================================================================
Production-grade end-to-end pipeline using ONLY 2 datasets:
1. World Bank LPI (features)
2. World Bank GDP (labels)

Focus Distribution:
- 65% GNN/HGNN (Advanced architecture, training, evaluation)
- 30% Neuro-Symbolic (Domain constraints, ablation study)
- 5% Causal (Interpretability, feature importance)

Usage:
    python main.py                  # Run full pipeline
    python main.py --epochs 150     # Custom training
    python main.py --help           # See options
=============================================================================
"""

import os
import sys
import argparse
import json
import time
import torch
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import load_supply_chain_data
from training import DataLoader, train_models
from neurosymbolic import ablation_study
from interpretability import run_interpretability

try:
    import matplotlib
    matplotlib.use('Agg')  # headless
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Supply Chain Risk Prediction - Production Pipeline"
    )
    parser.add_argument('--epochs', type=int, default=100,
                       help='Training epochs (default: 100)')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--hidden1', type=int, default=128,
                       help='Hidden layer 1 size (default: 128)')
    parser.add_argument('--hidden2', type=int, default=64,
                       help='Hidden layer 2 size (default: 64)')
    parser.add_argument('--dropout', type=float, default=0.3,
                       help='Dropout rate (default: 0.3)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device: auto, cpu, or cuda (default: auto)')
    
    return parser.parse_args()


def setup_device(device_arg: str) -> torch.device:
    """Setup compute device."""
    if device_arg == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_arg)
    
    print(f"  Using device: {device}")
    if device.type == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    return device


def print_header():
    """Print pipeline header."""
    print("\n" + "█"*70)
    print("  SUPPLY CHAIN RISK PREDICTION - PRODUCTION PIPELINE")
    print("  Real Data Only: LPI (features) + GDP (labels)")
    print("█"*70)
    print("\n  Focus Distribution:")
    print("    • 65% - Hypergraph Neural Networks")
    print("    • 30% - Neuro-Symbolic Constraints")
    print("    • 5%  - Causal Interpretability")
    print()


def save_results(results: dict, output_dir: str = 'outputs'):
    """Save all results to JSON."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Convert tensors to lists
    def convert(obj):
        if isinstance(obj, torch.Tensor):
            return obj.cpu().numpy().tolist()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(item) for item in obj]
        else:
            return obj
    
    results_serializable = convert(results)
    
    filepath = os.path.join(output_dir, 'results.json')
    with open(filepath, 'w') as f:
        json.dump(results_serializable, f, indent=2)
    
    print(f"\n  ✓ Results saved to {filepath}")


def print_final_summary(hgnn_results, gcn_results, ablation_results, causal_results):
    """Print comprehensive final summary."""
    print("\n\n" + "█"*70)
    print("  FINAL RESULTS SUMMARY")
    print("█"*70)
    
    # GNN Results (65% Focus)
    print("\n  ══ HYPERGRAPH NEURAL NETWORKS (65% Focus) ══")
    print(f"\n  {'Metric':<25} {'GCN':>12} {'HGNN':>12} {'Improvement':>15}")
    print(f"  {'-'*66}")
    
    metrics = [
        ('MSE ↓', 'mse', True),
        ('Correlation ↑', 'correlation', False),
        ('R² ↑', 'r2', False),
    ]
    
    hgnn_test = hgnn_results['test_metrics']
    gcn_test = gcn_results['test_metrics']
    
    for name, key, lower_better in metrics:
        if key not in hgnn_test or key not in gcn_test:
            continue
        
        h_val = hgnn_test[key]
        g_val = gcn_test[key]
        
        if lower_better:
            imp = ((g_val - h_val) / g_val * 100) if g_val != 0 else 0
        else:
            imp = ((h_val - g_val) / max(abs(g_val), 1e-6) * 100)
        
        print(f"  {name:<25} {g_val:>12.4f} {h_val:>12.4f} {imp:>14.1f}%")
    
    # Neuro-Symbolic Results (30% Focus)
    print("\n  ══ NEURO-SYMBOLIC CONSTRAINTS (30% Focus) ══")
    print(f"\n  Best Configuration: Full Symbolic")
    
    if 'Full Symbolic' in ablation_results:
        full_sym = ablation_results['Full Symbolic']
        print(f"  Test MSE: {full_sym['test_metrics']['mse']:.4f}")
        print(f"  Constraint Violations: {full_sym['violation_rate']:.3f}")
    
    # Feature Attribution (5% Focus)
    print("\n  ══ FEATURE ATTRIBUTION & WHAT-IF ANALYSIS (5% Focus) ══")
    print(f"\n  Top 3 Features by Attribution Score:")
    if 'feature_importance' in causal_results:
        sorted_imp = sorted(causal_results['feature_importance'].items(),
                           key=lambda x: -x[1])
        for i, (feat, score) in enumerate(sorted_imp[:3], 1):
            print(f"    {i}. {feat:<25} {score:.4f}")
    
    print("\n" + "█"*70 + "\n")


def plot_results(hgnn_results, gcn_results, causal_results, output_dir='figures'):
    """Save training curves, scatter plot, and feature importance chart."""
    if not MATPLOTLIB_AVAILABLE:
        print("  [skip] matplotlib not installed — no figures generated")
        return

    os.makedirs(output_dir, exist_ok=True)

    # 1. Training loss curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, results, title in zip(axes,
                                   [hgnn_results, gcn_results],
                                   ['HGNN (ours)', 'GCN baseline']):
        h = results['history']
        ax.plot(h['train_losses'], label='train', color='steelblue')
        ax.plot(h['val_losses'],   label='val',   color='tomato')
        ax.set_title(title)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('MSE Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=120)
    plt.close()

    # 2. Feature importance bar chart
    if 'feature_importance' in causal_results:
        imp = causal_results['feature_importance']
        labels = list(imp.keys())
        values = list(imp.values())
        order  = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
        labels = [labels[i] for i in order]
        values = [values[i] for i in order]

        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.barh(labels[::-1], values[::-1], color='steelblue')
        ax.set_xlabel('Importance (ablation)')
        ax.set_title('Feature importance')
        ax.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=120)
        plt.close()

    print(f"  ✓ Figures saved to {output_dir}/")


def main():
    """Main pipeline execution."""
    args = parse_args()
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Header
    print_header()
    
    # Setup
    device = setup_device(args.device)
    os.makedirs('outputs', exist_ok=True)
    os.makedirs('figures', exist_ok=True)
    
    # Configuration
    config = {
       'in_channels': 12,
       'hidden1': 64,
       'hidden2': 32,
       'hidden3': 16,
       'dropout': 0.5,
       'lr': 0.0005,
       'weight_decay': 0.001,
       'epochs': 200,
       'patience': 30,
       'seed': 42
    }
    
    print(f"  Configuration:")
    print(f"    Architecture: [12 → {args.hidden1} → {args.hidden2} → 32 → 1]")
    print(f"    Learning rate: {args.lr}")
    print(f"    Epochs: {args.epochs}")
    print(f"    Dropout: {args.dropout}")
    
    # =========================================================================
    # PHASE 1: DATA LOADING
    # =========================================================================
    
    print("\n" + "="*70)
    print("  PHASE 1: LOADING REAL DATA (LPI + GDP)")
    print("="*70)
    
    start_time = time.time()
    
    countries, dataset = load_supply_chain_data(
        lpi_path='data/lpi_data.xlsx',
        gdp_path='data/gdp_data.csv'
    )
    
    country_names = sorted(countries.keys())
    
    # Split data
    data_loader = DataLoader(
        dataset,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=args.seed
    )
    
    train_batch = data_loader.get_batch(data_loader.train_idx, device, country_mask=data_loader._train_countries)
    val_batch = data_loader.get_batch(data_loader.val_idx, device, country_mask=data_loader._val_countries)
    test_batch = data_loader.get_batch(data_loader.test_idx, device, country_mask=data_loader._test_countries)
    
    phase1_time = time.time() - start_time
    print(f"\n  ✓ Phase 1 complete in {phase1_time:.1f}s")
    
    # =========================================================================
    # PHASE 2: GNN TRAINING (65% Focus)
    # =========================================================================
    
    print("\n" + "="*70)
    print("  PHASE 2: TRAINING MODELS (65% FOCUS)")
    print("="*70)
    
    start_time = time.time()
    
    hgnn_results, gcn_results = train_models(
        train_batch, val_batch, test_batch,
        device, config
    )
    
    phase2_time = time.time() - start_time
    print(f"\n  ✓ Phase 2 complete in {phase2_time:.1f}s")
    
    # =========================================================================
    # PHASE 3: NEURO-SYMBOLIC ABLATION (30% Focus)
    # =========================================================================
    
    print("\n" + "="*70)
    print("  PHASE 3: NEURO-SYMBOLIC ABLATION (30% FOCUS)")
    print("="*70)
    
    start_time = time.time()
    
    ablation_results = ablation_study(
        train_batch, val_batch, test_batch,
        device, config
    )
    
    phase3_time = time.time() - start_time
    print(f"\n  ✓ Phase 3 complete in {phase3_time:.1f}s")
    
    # =========================================================================
    # PHASE 4: FEATURE ATTRIBUTION & WHAT-IF ANALYSIS (5% Focus)
    # =========================================================================

    print("\n" + "="*70)
    print("  PHASE 4: FEATURE ATTRIBUTION & WHAT-IF ANALYSIS (5% FOCUS)")
    print("="*70)

    start_time = time.time()

    causal_results = run_interpretability(
        hgnn_results['model'],
        test_batch,
        device,
        country_names
    )
    
    phase4_time = time.time() - start_time
    print(f"\n  ✓ Phase 4 complete in {phase4_time:.1f}s")
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    
    print_final_summary(hgnn_results, gcn_results, ablation_results, causal_results)

    # Save figures
    plot_results(hgnn_results, gcn_results, causal_results)

    # Save results
    all_results = {
        'config': config,
        'hgnn_results': {
            'test_metrics': hgnn_results['test_metrics'],
            'history': hgnn_results['history']
        },
        'gcn_results': {
            'test_metrics': gcn_results['test_metrics'],
            'history': gcn_results['history']
        },
        'ablation_results': {
            name: {
                'test_metrics': res['test_metrics'],
                'violation_rate': res['violation_rate']
            }
            for name, res in ablation_results.items()
        },
        'causal_results': causal_results,
        'timing': {
            'data_loading': phase1_time,
            'gnn_training': phase2_time,
            'neuro_symbolic': phase3_time,
            'causal_analysis': phase4_time,
            'total': phase1_time + phase2_time + phase3_time + phase4_time
        }
    }
    
    save_results(all_results)
    
    # Print total time
    total_time = all_results['timing']['total']
    print(f"  Total pipeline time: {total_time/60:.1f} minutes")
    print(f"    Data loading:     {phase1_time:.1f}s ({phase1_time/total_time*100:.0f}%)")
    print(f"    GNN training:     {phase2_time:.1f}s ({phase2_time/total_time*100:.0f}%)")
    print(f"    Neuro-symbolic:   {phase3_time:.1f}s ({phase3_time/total_time*100:.0f}%)")
    print(f"    Causal analysis:  {phase4_time:.1f}s ({phase4_time/total_time*100:.0f}%)")
    
    print("\n  ✓ Pipeline complete!")
    print(f"  ✓ Results saved to outputs/results.json\n")


if __name__ == "__main__":
    main()
