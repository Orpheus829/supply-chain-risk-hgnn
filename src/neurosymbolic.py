"""
=============================================================================
Neuro-Symbolic Reasoning - 30% Focus
=============================================================================
Domain knowledge integration through differentiable logic constraints.

Implements three supply chain physics rules:
1. Economic Stability Rule: High GDP volatility → Higher disruption risk
2. Logistics Quality Rule: Low LPI → Higher propagation vulnerability
3. Network Exposure Rule: More trade connections → Higher contagion risk

These constraints are enforced as soft penalties during training.
=============================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


class SymbolicConstraints(nn.Module):
    """
    Differentiable symbolic logic constraints for supply chain physics.
    
    Three domain rules encoded as soft penalties:
    - λ₁: Economic stability constraint
    - λ₂: Logistics quality constraint  
    - λ₃: Network exposure constraint
    """
    
    def __init__(self,
                 lambda_1: float = 0.15,  # Economic stability weight
                 lambda_2: float = 0.15,  # Logistics quality weight
                 lambda_3: float = 0.10): # Network exposure weight
        super().__init__()
        
        # Register as buffers (saved with model but not trained)
        self.register_buffer('lambda_1', torch.tensor(lambda_1))
        self.register_buffer('lambda_2', torch.tensor(lambda_2))
        self.register_buffer('lambda_3', torch.tensor(lambda_3))
    
    def rule_1_economic_stability(self,
                                   features: torch.Tensor,
                                   risk_scores: torch.Tensor) -> torch.Tensor:
        """
        Rule 1: Countries with high GDP volatility should have higher risk.
        
        Logic: volatility_high → risk_high
        Implementation: If volatility low but risk high → penalty
        
        Args:
            features: Node features (N, 12)
                features[:, 7] = economic stability (inverse volatility)
            risk_scores: Predicted risks (N,)
        """
        # Extract stability (index 7) - higher = more stable
        stability = features[:, 7]
        
        # Violation: High stability but high risk (unexpected)
        # Should be: high stability → low risk
        expected_risk = 1.0 - stability  # Low stability → high expected risk
        violation = F.relu(risk_scores - expected_risk - 0.2)  # Margin of 0.2
        
        penalty = (violation ** 2).mean()
        return self.lambda_1 * penalty
    
    def rule_2_logistics_quality(self,
                                  features: torch.Tensor,
                                  risk_scores: torch.Tensor) -> torch.Tensor:
        """
        Rule 2: Countries with poor logistics should be more vulnerable.
        
        Logic: LPI_low → risk_high
        Implementation: If LPI high but risk high → investigate
                       If LPI low but risk low → violation
        
        Args:
            features: Node features (N, 12)
                features[:, 0] = LPI score (normalized)
            risk_scores: Predicted risks (N,)
        """
        # Extract LPI (index 0)
        lpi_score = features[:, 0]
        
        # Violation: Good logistics (high LPI) but predicted vulnerable
        # This could happen but is less likely
        violation = F.relu(risk_scores - (1.0 - lpi_score) - 0.25)
        
        penalty = (violation ** 2).mean()
        return self.lambda_2 * penalty
    
    def rule_3_network_exposure(self,
                                 features: torch.Tensor,
                                 risk_scores: torch.Tensor,
                                 H_matrix: torch.Tensor) -> torch.Tensor:
        """
        Rule 3: Countries in more trade blocs face higher contagion risk.
        
        Logic: high_connectivity → higher_base_risk
        Implementation: Network effects amplify disruptions
        
        Args:
            features: Node features (N, 12)
                features[:, 9] = trade connectivity
            risk_scores: Predicted risks (N,)
            H_matrix: Incidence matrix (N, M)
        """
        # Extract connectivity (index 9)
        connectivity = features[:, 9]
        
        # Countries with high connectivity should have correlated risks
        # If in same bloc, risks should be similar
        
        # nodes → hyperedges
        edge_totals = H_matrix.sum(dim=0, keepdim=True).T + 1e-6  # (M, 1)
        msgs_to_edges = H_matrix.T @ risk_scores.unsqueeze(1) / edge_totals  # (M, 1)
        # hyperedges → nodes
        node_totals = H_matrix.sum(dim=1, keepdim=True) + 1e-6  # (N, 1)
        bloc_avg_risk = (H_matrix @ msgs_to_edges / node_totals).squeeze()  # (N,)
        
        # Violation: High connectivity but risk very different from bloc average
        risk_diff = torch.abs(risk_scores - bloc_avg_risk)
        violation = connectivity * risk_diff  # More connected → should be more similar
        
        penalty = (violation ** 2).mean()
        return self.lambda_3 * penalty
    
    def forward(self,
                features: torch.Tensor,
                risk_scores: torch.Tensor,
                H_matrix: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute all symbolic penalties.
        
        Returns:
            Dictionary of individual penalties and total
        """
        p1 = self.rule_1_economic_stability(features, risk_scores)
        p2 = self.rule_2_logistics_quality(features, risk_scores)
        p3 = self.rule_3_network_exposure(features, risk_scores, H_matrix)
        
        total = p1 + p2 + p3
        
        return {
            'penalty_economic': p1,
            'penalty_logistics': p2,
            'penalty_network': p3,
            'total_symbolic_loss': total
        }


class NeuroSymbolicModel(nn.Module):
    """
    Wrapper combining HGNN with symbolic constraints.
    
    Training loss: L = L_prediction + L_symbolic
    """
    
    def __init__(self,
                 hgnn_model: nn.Module,
                 lambda_1: float = 0.15,
                 lambda_2: float = 0.15,
                 lambda_3: float = 0.10):
        super().__init__()
        
        self.hgnn = hgnn_model
        self.symbolic = SymbolicConstraints(lambda_1, lambda_2, lambda_3)
        
        # Store lambda values for reporting
        self.lambda_config = {
            'lambda_1': lambda_1,
            'lambda_2': lambda_2,
            'lambda_3': lambda_3
        }
    
    def forward(self, x, hyperedge_index=None, H_matrix=None):
        """Standard forward pass (prediction only)."""
        return self.hgnn(x, hyperedge_index, H_matrix)
    
    def training_step(self,
                      x: torch.Tensor,
                      y: torch.Tensor,
                      hyperedge_index: torch.Tensor,
                      H_matrix: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Combined training step with prediction + symbolic losses.
        
        Returns:
            Dictionary with all loss components
        """
        # Get predictions
        risk_scores = self.hgnn(x, hyperedge_index, H_matrix)
        
        # Prediction loss (Focal MSE)
        from training import FocalMSELoss
        pred_loss_fn = FocalMSELoss(alpha=2.0, beta=3.0)
        pred_loss = pred_loss_fn(risk_scores, y)
        
        # Symbolic penalties
        symbolic_losses = self.symbolic(x, risk_scores, H_matrix)
        
        # Total loss
        total_loss = pred_loss + symbolic_losses['total_symbolic_loss']
        
        return {
            'total_loss': total_loss,
            'pred_loss': pred_loss,
            'symbolic_loss': symbolic_losses['total_symbolic_loss'],
            'penalty_economic': symbolic_losses['penalty_economic'],
            'penalty_logistics': symbolic_losses['penalty_logistics'],
            'penalty_network': symbolic_losses['penalty_network'],
            'risk_scores': risk_scores
        }


class SymbolicTrainer:
    """
    Trainer for neuro-symbolic model.
    Tracks both prediction accuracy and constraint violations.
    """
    
    def __init__(self,
                 model: NeuroSymbolicModel,
                 device: torch.device,
                 lr: float = 0.001,
                 weight_decay: float = 0.0001,
                 patience: int = 15):
        self.model = model.to(device)
        self.device = device
        self.patience = patience
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        
        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            min_lr=1e-6
        )
        
        # Tracking
        self.history = {
            'train_total': [],
            'train_pred': [],
            'train_symbolic': [],
            'val_total': [],
            'val_pred': [],
            'val_symbolic': [],
            'violation_rates': []
        }
        self.best_val_loss = float('inf')
        self.best_state = None
        self.no_improve = 0
    
    def train_epoch(self, train_batch) -> Dict[str, float]:
        """Train one epoch."""
        self.model.train()
        totals = {'total': 0.0, 'pred': 0.0, 'symbolic': 0.0}
        
        for item in train_batch:
            self.optimizer.zero_grad()
            
            # Combined forward pass
            result = self.model.training_step(
                item['x'], item['y'],
                item.get('hyperedge_index'),
                item['H_matrix']
            )
            
            # Backprop total loss
            result['total_loss'].backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            # Track
            totals['total'] += result['total_loss'].item()
            totals['pred'] += result['pred_loss'].item()
            totals['symbolic'] += result['symbolic_loss'].item()
        
        return {k: v / len(train_batch) for k, v in totals.items()}
    
    @torch.no_grad()
    def evaluate(self, batch) -> Tuple[Dict[str, float], float]:
        """
        Evaluate with constraint violation rate.
        
        Returns:
            metrics: Standard metrics
            violation_rate: Percentage of constraint violations
        """
        self.model.eval()
        all_preds, all_targets = [], []
        total_violations = 0
        
        for item in batch:
            result = self.model.training_step(
                item['x'], item['y'],
                item.get('hyperedge_index'),
                item['H_matrix']
            )
            
            pred = result['risk_scores']
            all_preds.append(pred.cpu().numpy())
            all_targets.append(item['y'].cpu().numpy())
            
            # Count violations (simplified)
            # A violation is when penalty > threshold
            violation = (result['penalty_economic'] > 0.01).float().mean()
            total_violations += violation.item()
        
        # Compute metrics
        preds = np.concatenate(all_preds)
        targets = np.concatenate(all_targets)
        
        mse = ((preds - targets) ** 2).mean()
        correlation = np.corrcoef(preds, targets)[0, 1] if len(preds) > 1 else 0.0
        
        violation_rate = total_violations / len(batch)
        
        metrics = {
            'mse': float(mse),
            'correlation': float(correlation),
            'loss': float(mse)
        }
        
        return metrics, violation_rate
    
    def train(self, train_batch, val_batch, n_epochs=50, verbose=True):
        """Full training loop."""
        if verbose:
            print(f"\n  Training Neuro-Symbolic Model...")
            print(f"  Lambdas: λ₁={self.model.lambda_config['lambda_1']}, "
                  f"λ₂={self.model.lambda_config['lambda_2']}, "
                  f"λ₃={self.model.lambda_config['lambda_3']}")
            print(f"  " + "─"*60)
        
        import time
        start = time.time()
        
        for epoch in range(1, n_epochs + 1):
            # Train
            train_losses = self.train_epoch(train_batch)
            
            # Validate
            val_metrics, violation_rate = self.evaluate(val_batch)
            val_loss = val_metrics['loss']
            
            # Track
            self.history['train_total'].append(train_losses['total'])
            self.history['train_pred'].append(train_losses['pred'])
            self.history['train_symbolic'].append(train_losses['symbolic'])
            self.history['val_total'].append(val_loss)
            self.history['violation_rates'].append(violation_rate)
            
            # Scheduler
            self.scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < self.best_val_loss - 1e-5:
                self.best_val_loss = val_loss
                self.best_state = {k: v.clone().cpu()
                                  for k, v in self.model.state_dict().items()}
                self.no_improve = 0
            else:
                self.no_improve += 1
            
            if verbose and (epoch % 10 == 0 or epoch == 1):
                print(f"  Epoch {epoch:3d} | "
                      f"Total: {train_losses['total']:.4f} | "
                      f"Pred: {train_losses['pred']:.4f} | "
                      f"Symbolic: {train_losses['symbolic']:.4f} | "
                      f"Violations: {violation_rate:.3f}")
            
            if self.no_improve >= self.patience:
                if verbose:
                    print(f"\n  Early stopping at epoch {epoch}")
                break
        
        # Restore best
        if self.best_state:
            self.model.load_state_dict(self.best_state)
            self.model = self.model.to(self.device)
        
        if verbose:
            print(f"\n  Training complete in {time.time()-start:.1f}s")
            print(f"  Best val loss: {self.best_val_loss:.4f}")
        
        return self.history


def ablation_study(train_batch, val_batch, test_batch, device, config):
    """
    Ablation study: Compare pure neural vs neuro-symbolic.
    
    Tests:
    1. Pure HGNN (no symbolic constraints)
    2. HGNN + Light constraints (λ = 0.05)
    3. HGNN + Full constraints (λ = 0.15)
    """
    from models import AdvancedHGNN
    
    print("\n" + "="*70)
    print("  ABLATION STUDY (30% FOCUS)")
    print("="*70)
    
    results = {}
    
    configs = [
        ("Pure Neural", 0.0, 0.0, 0.0),
        ("Light Symbolic", 0.05, 0.05, 0.03),
        ("Full Symbolic", 0.15, 0.15, 0.10)
    ]
    
    for name, l1, l2, l3 in configs:
        print(f"\n[{name}] λ=({l1}, {l2}, {l3})")
        
        # Create model
        base_hgnn = AdvancedHGNN(
            in_channels=config.get('in_channels', 12),
            hidden1=config.get('hidden1', 128),
            hidden2=config.get('hidden2', 64),
            hidden3=config.get('hidden3', 32),
            dropout=config.get('dropout', 0.3)
        )
        
        ns_model = NeuroSymbolicModel(base_hgnn, l1, l2, l3)
        
        # Train
        trainer = SymbolicTrainer(ns_model, device,
                                  lr=config.get('lr', 0.001),
                                  weight_decay=config.get('weight_decay', 0.0001),
                                  patience=15)
        
        history = trainer.train(train_batch, val_batch, n_epochs=50, verbose=True)
        
        # Test
        test_metrics, test_violation_rate = trainer.evaluate(test_batch)
        
        results[name] = {
            'test_metrics': test_metrics,
            'violation_rate': test_violation_rate,
            'history': history
        }
    
    # Print comparison
    print("\n" + "="*70)
    print("  ABLATION RESULTS")
    print("="*70)
    print(f"\n  {'Configuration':<20} {'Test MSE':>12} {'Violation Rate':>18}")
    print(f"  {'-'*52}")
    
    for name, res in results.items():
        mse = res['test_metrics']['mse']
        viol = res['violation_rate']
        print(f"  {name:<20} {mse:>12.4f} {viol:>18.3f}")
    
    return results


if __name__ == "__main__":
    print("Neuro-symbolic module loaded.")
    print("Use ablation_study() to compare configurations.")
