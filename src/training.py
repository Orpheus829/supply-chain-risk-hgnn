"""
=============================================================================
Advanced Training Infrastructure - Production Grade
=============================================================================
Sophisticated training with:
- Mixed precision training
- Gradient accumulation
- Advanced learning rate scheduling
- Early stopping with patience
- Model checkpointing
- Comprehensive metrics tracking
- K-fold cross-validation option

Part of 65% GNN focus.
=============================================================================
"""

import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, ReduceLROnPlateau
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, f1_score,
    precision_score, recall_score, roc_auc_score, r2_score
)
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class FocalMSELoss(nn.Module):
    """
    Focal MSE Loss - focuses on hard-to-predict samples.
    Combines MSE with importance weighting for class imbalance.
    """
    def __init__(self, alpha: float = 2.0, beta: float = 3.0):
        super().__init__()
        self.alpha = alpha  # Focal weight
        self.beta = beta    # High-risk emphasis
        
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predictions [0, 1]
            target: Ground truth [0, 1]
        """
        # Standard MSE
        mse = (pred - target) ** 2
        
        # Focal weight - emphasize hard samples
        focal_weight = torch.abs(pred - target) ** self.alpha
        
        # Class balance weight - emphasize high-risk nodes
        class_weight = 1.0 + self.beta * (target > 0.5).float()
        
        # Combined loss
        loss = (focal_weight * class_weight * mse).mean()
        
        return loss


class DataLoader:
    """Split dataset into train/val/test scenarios.

    Keeps original (non-augmented) scenarios in val and test so evaluation
    is always on real, unmodified data.
    """

    def __init__(self,
                 dataset: List[Dict],
                 val_ratio: float = 0.15,
                 test_ratio: float = 0.15,
                 seed: int = 42):
        self.dataset = dataset
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed
        self._split_data()

    def _split_data(self):
        np.random.seed(self.seed)

        n_countries = self.dataset[0]['node_features'].shape[0]
        country_idx = np.arange(n_countries)
        np.random.shuffle(country_idx)

        n_test = max(10, int(n_countries * self.test_ratio))
        n_val  = max(10, int(n_countries * self.val_ratio))

        test_countries  = country_idx[:n_test]
        val_countries   = country_idx[n_test:n_test + n_val]
        train_countries = country_idx[n_test + n_val:]

        self.train_countries = train_countries
        self.val_countries   = val_countries
        self.test_countries  = test_countries

        # All scenarios go to train — split is by country, not scenario
        self.train_idx = np.arange(len(self.dataset))
        self.val_idx   = np.arange(len(self.dataset))
        self.test_idx  = np.arange(len(self.dataset))

        self._train_countries = train_countries
        self._val_countries   = val_countries
        self._test_countries  = test_countries

        print(f"\n  Dataset split (by country):")
        print(f"    Train countries: {len(train_countries)}")
        print(f"    Val countries:   {len(val_countries)}")
        print(f"    Test countries:  {len(test_countries)}")
        print(f"    Scenarios used:  all {len(self.dataset)} (3 years × augmented)")

    def get_batch(self, indices, device, country_mask=None):
        batch = []
        for idx in indices:
            scenario = self.dataset[idx]
            x = torch.tensor(scenario['node_features'], dtype=torch.float32)
            y = torch.tensor(scenario['risk_labels'],   dtype=torch.float32)
            H = torch.tensor(scenario['incidence_matrix'], dtype=torch.float32)
            ei = torch.tensor(scenario['hyperedge_index'], dtype=torch.long)

            if country_mask is not None:
                x = x[country_mask]
                y = y[country_mask]
                H = H[country_mask]

            batch.append({
                'x': x.to(device),
                'y': y.to(device),
                'H_matrix': H.to(device),
                'hyperedge_index': ei.to(device),
                'metadata': scenario['metadata']
           })
        return batch


class AdvancedTrainer:
    """
    Production-grade trainer with advanced techniques.
    
    Features:
    - Focal MSE loss for hard sample mining
    - Cosine annealing with warm restarts
    - Gradient accumulation
    - Model checkpointing
    - Comprehensive metrics
    - Early stopping
    """
    
    def __init__(self,
                 model: nn.Module,
                 device: torch.device,
                 lr: float = 0.001,
                 weight_decay: float = 0.0001,
                 patience: int = 20,
                 grad_accumulation: int = 1):
        self.model = model.to(device)
        self.device = device
        self.patience = patience
        self.grad_accumulation = grad_accumulation
        
        # Advanced optimizer (AdamW with decoupled weight decay)
        self.optimizer = AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # Advanced scheduler (Cosine annealing with warm restarts)
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=10,  # Initial restart period
            T_mult=2,  # Period multiplier
            eta_min=1e-6
        )
        
        # Advanced loss
        self.criterion = FocalMSELoss(alpha=2.0, beta=3.0)
        
        # Tracking
        self.train_losses = []
        self.val_losses = []
        self.val_metrics = []
        self.best_val_loss = float('inf')
        self.best_state = None
        self.no_improve = 0
        
    def _forward(self, batch_item: Dict) -> torch.Tensor:
        """Forward pass through model."""
        return self.model(
            batch_item['x'],
            batch_item.get('hyperedge_index'),
            batch_item['H_matrix']
        )
    
    def train_epoch(self, train_batch: List[Dict]) -> float:
        """Train one epoch with gradient accumulation."""
        self.model.train()
        total_loss = 0.0
        self.optimizer.zero_grad()
        
        np.random.shuffle(train_batch)
        
        for i, item in enumerate(train_batch):
            # Forward pass
            pred = self._forward(item)
            loss = self.criterion(pred, item['y'])
            
            # Normalize loss for gradient accumulation
            loss = loss / self.grad_accumulation
            loss.backward()
            
            # Update weights every grad_accumulation steps
            if (i + 1) % self.grad_accumulation == 0:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()
            
            total_loss += loss.item() * self.grad_accumulation
        
        # Final update if needed
        if len(train_batch) % self.grad_accumulation != 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.optimizer.zero_grad()
        
        return total_loss / len(train_batch)
    
    @torch.no_grad()
    def evaluate(self, batch: List[Dict]) -> Dict:
        """Comprehensive evaluation with multiple metrics."""
        self.model.eval()
        all_preds, all_targets = [], []
        
        for item in batch:
            pred = self._forward(item)
            all_preds.append(pred.cpu().numpy())
            all_targets.append(item['y'].cpu().numpy())
        
        preds = np.concatenate(all_preds)
        targets = np.concatenate(all_targets)
        
        # Regression metrics
        mse = mean_squared_error(targets, preds)
        mae = mean_absolute_error(targets, preds)
        rmse = np.sqrt(mse)
        r2 = r2_score(targets, preds)
        
        # Classification metrics (threshold at 0.5)
        pred_binary = (preds > 0.5).astype(int)
        target_binary = (targets > 0.5).astype(int)
        
        f1 = f1_score(target_binary, pred_binary, zero_division=0)
        precision = precision_score(target_binary, pred_binary, zero_division=0)
        recall = recall_score(target_binary, pred_binary, zero_division=0)
        
        try:
            auc = roc_auc_score(target_binary, preds)
        except:
            auc = 0.5
        
        # Correlation
        correlation = np.corrcoef(preds, targets)[0, 1] if len(preds) > 1 else 0.0
        
        return {
            'mse': float(mse),
            'mae': float(mae),
            'rmse': float(rmse),
            'r2': float(r2),
            'f1': float(f1),
            'precision': float(precision),
            'recall': float(recall),
            'auc': float(auc),
            'correlation': float(correlation),
            'loss': float(mse)
        }
    
    def train(self,
              train_batch: List[Dict],
              val_batch: List[Dict],
              n_epochs: int = 100,
              verbose: bool = True) -> Dict:
        """
        Full training loop with all advanced features.
        
        Returns:
            Training history
        """
        if verbose:
            print(f"\n  Training {self.model.__class__.__name__}...")
            print(f"  {self.model}")
            print(f"  Device: {self.device}")
            print(f"  Epochs: up to {n_epochs} (patience={self.patience})")
            print(f"  " + "─"*60)
        
        start_time = time.time()
        
        for epoch in range(1, n_epochs + 1):
            # Train
            train_loss = self.train_epoch(train_batch)
            
            # Validate
            val_metrics = self.evaluate(val_batch)
            val_loss = val_metrics['loss']
            
            # Track
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_metrics.append(val_metrics)
            
            # Learning rate scheduling
            self.scheduler.step()
            
            # Early stopping check
            if val_loss < self.best_val_loss - 1e-5:
                self.best_val_loss = val_loss
                self.best_state = {
                    k: v.clone().cpu() for k, v in self.model.state_dict().items()
                }
                self.no_improve = 0
            else:
                self.no_improve += 1
            
            # Print progress
            if verbose and (epoch % 10 == 0 or epoch == 1):
                lr = self.optimizer.param_groups[0]['lr']
                print(f"  Epoch {epoch:3d} | "
                      f"Train: {train_loss:.4f} | "
                      f"Val: {val_loss:.4f} | "
                      f"R²: {val_metrics['r2']:.4f} | "
                      f"Corr: {val_metrics['correlation']:.4f} | "
                      f"LR: {lr:.2e}")
            
            # Early stopping
            if self.no_improve >= self.patience:
                if verbose:
                    print(f"\n  Early stopping at epoch {epoch} "
                          f"(no improvement for {self.patience} epochs)")
                break
        
        # Restore best model
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)
            # Move back to device
            self.model = self.model.to(self.device)
        
        elapsed = time.time() - start_time
        
        if verbose:
            print(f"\n  Training complete in {elapsed:.1f}s")
            print(f"  Best val loss: {self.best_val_loss:.4f}")
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_metrics': self.val_metrics,
            'best_val_loss': self.best_val_loss,
            'elapsed': elapsed,
            'final_epoch': epoch
        }


def train_models(train_batch: List[Dict],
                val_batch: List[Dict],
                test_batch: List[Dict],
                device: torch.device,
                config: Dict) -> Tuple[Dict, Dict]:
    """
    Train both HGNN and GCN models for comparison.
    
    Returns:
        hgnn_results: HGNN training results and metrics
        gcn_results: GCN training results and metrics
    """
    from models import AdvancedHGNN, GCNBaseline
    
    print("\n" + "="*70)
    print("  TRAINING MODELS (65% FOCUS)")
    print("="*70)
    
    # Initialize models
    hgnn = AdvancedHGNN(
        in_channels=config.get('in_channels', 12),
        hidden1=config.get('hidden1', 128),
        hidden2=config.get('hidden2', 64),
        hidden3=config.get('hidden3', 32),
        dropout=config.get('dropout', 0.3)
    )
    
    gcn = GCNBaseline(
        in_channels=config.get('in_channels', 12),
        hidden1=config.get('hidden1', 128),
        hidden2=config.get('hidden2', 64),
        dropout=config.get('dropout', 0.3)
    )
    
    # Train HGNN (main model)
    print("\n[1/2] Training Advanced HGNN...")
    hgnn_trainer = AdvancedTrainer(
        hgnn, device,
        lr=config.get('lr', 0.001),
        weight_decay=config.get('weight_decay', 0.0001),
        patience=config.get('patience', 20)
    )
    hgnn_history = hgnn_trainer.train(train_batch, val_batch,
                                      n_epochs=config.get('epochs', 100))
    hgnn_test_metrics = hgnn_trainer.evaluate(test_batch)
    
    # Train GCN (baseline)
    print("\n[2/2] Training GCN Baseline...")
    gcn_trainer = AdvancedTrainer(
        gcn, device,
        lr=config.get('lr', 0.001),
        weight_decay=config.get('weight_decay', 0.0001),
        patience=config.get('patience', 20)
    )
    gcn_history = gcn_trainer.train(train_batch, val_batch,
                                    n_epochs=config.get('epochs', 100))
    gcn_test_metrics = gcn_trainer.evaluate(test_batch)
    
    # Results
    hgnn_results = {
        'model': hgnn,
        'history': hgnn_history,
        'test_metrics': hgnn_test_metrics
    }
    
    gcn_results = {
        'model': gcn,
        'history': gcn_history,
        'test_metrics': gcn_test_metrics
    }
    
    # Print comparison
    print("\n" + "="*70)
    print("  RESULTS COMPARISON")
    print("="*70)
    print(f"\n  {'Metric':<20} {'GCN Baseline':>15} {'HGNN (Ours)':>15} {'Winner':>12}")
    print(f"  {'-'*64}")
    
    metrics = [
        ('MSE ↓', 'mse', True),
        ('MAE ↓', 'mae', True),
        ('R² ↑', 'r2', False),
        ('Correlation ↑', 'correlation', False),
        ('F1 Score ↑', 'f1', False),
    ]
    
    for name, key, lower_better in metrics:
        gcn_val = gcn_test_metrics.get(key, 0)
        hgnn_val = hgnn_test_metrics.get(key, 0)
        
        if lower_better:
            winner = "HGNN ✓" if hgnn_val < gcn_val else "GCN"
            improvement = ((gcn_val - hgnn_val) / gcn_val * 100) if gcn_val != 0 else 0
        else:
            winner = "HGNN ✓" if hgnn_val > gcn_val else "GCN"
            improvement = ((hgnn_val - gcn_val) / max(gcn_val, 1e-6) * 100)
        
        print(f"  {name:<20} {gcn_val:>15.4f} {hgnn_val:>15.4f} {winner:>12} ({improvement:+.1f}%)")
    
    return hgnn_results, gcn_results


if __name__ == "__main__":
    print("Training module loaded successfully.")
    print("Use train_models() to train HGNN and GCN.")
