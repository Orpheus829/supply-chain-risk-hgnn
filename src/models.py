"""
=============================================================================
Advanced Hypergraph Neural Network - 65% Focus
=============================================================================
Production-grade HGNN with:
- Multi-head attention mechanisms
- Residual connections
- Layer normalization
- Sophisticated aggregation
- Uncertainty quantification

This is the MAIN component (65% of project effort).
=============================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

try:
    from torch_geometric.nn import HypergraphConv, GCNConv
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False
    print("[WARN] PyTorch Geometric not available. Using manual implementation.")


# =============================================================================
# MANUAL HYPERGRAPH CONV (Fallback)
# =============================================================================

class ManualHypergraphConv(nn.Module):
    """
    Manual hypergraph convolution for when PyG is not available.
    
    Implements: h' = σ(D_v^{-1/2} H W D_e^{-1} H^T D_v^{-1/2} h W)
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.xavier_uniform_(self.weight)
        
    def forward(self, x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Node features (N, in_channels)
            H: Incidence matrix (N, M)
        """
        # Degree matrices
        D_v = torch.sum(H, dim=1, keepdim=True) + 1e-6
        D_e = torch.sum(H, dim=0, keepdim=True) + 1e-6
        
        # Normalized hypergraph Laplacian propagation
        H_norm = H / torch.sqrt(D_v)
        x_transformed = x @ self.weight
        
        # Message passing: nodes → hyperedges → nodes
        messages_to_edges = H_norm.T @ x_transformed  # (M, out)
        messages_to_edges = messages_to_edges / D_e.T
        messages_to_nodes = H_norm @ messages_to_edges  # (N, out)
        
        return messages_to_nodes + self.bias


# =============================================================================
# ATTENTION MECHANISMS
# =============================================================================

class HyperedgeAttention(nn.Module):
    """
    Multi-head attention for hyperedge aggregation.
    
    Learns importance weights for different hyperedges dynamically.
    """
    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(self, x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Node features (N, hidden_dim)
            H: Incidence matrix (N, M)
        Returns:
            Attention-weighted node features
        """
        batch_size = x.size(0)
        
        # Multi-head projections
        Q = self.query(x).view(batch_size, self.num_heads, self.head_dim)
        K = self.key(x).view(batch_size, self.num_heads, self.head_dim)
        V = self.value(x).view(batch_size, self.num_heads, self.head_dim)
        
        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        
        # Apply attention
        attended = torch.matmul(attn_weights, V)
        attended = attended.view(batch_size, -1)
        
        return self.out_proj(attended)


class FeatureAttention(nn.Module):
    """
    Channel-wise attention to emphasize important features.
    """
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply squeeze-and-excitation style attention."""
        # Global pooling
        gap = x.mean(dim=0, keepdim=True)
        
        # Excitation
        attn = F.relu(self.fc1(gap))
        attn = torch.sigmoid(self.fc2(attn))
        
        return x * attn


# =============================================================================
# ADVANCED HGNN MODEL (Main - 65% Focus)
# =============================================================================

class AdvancedHGNN(nn.Module):
    """
    Production-grade Hypergraph Neural Network.
    
    Architecture:
    - 3-layer HGNN with residual connections
    - Multi-head attention mechanisms
    - Layer normalization
    - Dropout for regularization
    - Feature attention
    - Uncertainty estimation via MC Dropout
    
    This is the PRIMARY model (65% project focus).
    """
    
    def __init__(self,
                 in_channels: int = 12,
                 hidden1: int = 128,
                 hidden2: int = 64,
                 hidden3: int = 32,
                 dropout: float = 0.3,
                 num_attention_heads: int = 4):
        super().__init__()
        
        self.dropout_rate = dropout
        
        # Hypergraph convolution layers
        if PYG_AVAILABLE:
            self.conv1 = HypergraphConv(in_channels, hidden1)
            self.conv2 = HypergraphConv(hidden1, hidden2)
            self.conv3 = HypergraphConv(hidden2, hidden3)
        else:
            self.conv1 = ManualHypergraphConv(in_channels, hidden1)
            self.conv2 = ManualHypergraphConv(hidden1, hidden2)
            self.conv3 = ManualHypergraphConv(hidden2, hidden3)
        
        # Attention mechanisms
        self.attn1 = HyperedgeAttention(hidden1, num_attention_heads)
        self.attn2 = HyperedgeAttention(hidden2, num_attention_heads)
        
        # Feature attention
        self.feat_attn1 = FeatureAttention(hidden1)
        self.feat_attn2 = FeatureAttention(hidden2)
        
        # Layer normalization
        self.ln1 = nn.LayerNorm(hidden1)
        self.ln2 = nn.LayerNorm(hidden2)
        self.ln3 = nn.LayerNorm(hidden3)
        
        # Residual projection layers
        self.residual1 = nn.Linear(in_channels, hidden1)
        self.residual2 = nn.Linear(hidden1, hidden2)
        
        # Output layers
        self.fc1 = nn.Linear(hidden3, 16)
        self.fc2 = nn.Linear(16, 1)
        
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
    
    def _init_weights(self):
        """Xavier initialization for better convergence."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self,
                x: torch.Tensor,
                hyperedge_index: Optional[torch.Tensor] = None,
                H_matrix: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass with advanced architecture.
        
        Args:
            x: Node features (N, 12)
            hyperedge_index: PyG format (2, E)
            H_matrix: Incidence matrix (N, M)
            
        Returns:
            Risk predictions (N,) in [0, 1]
        """
        # Layer 1: Conv + Attention + Residual
        if PYG_AVAILABLE and hyperedge_index is not None:
            h1 = self.conv1(x, hyperedge_index)
        else:
            h1 = self.conv1(x, H_matrix)
        
        # Apply attention
        h1_attn = self.attn1(h1, H_matrix if H_matrix is not None else torch.eye(h1.size(0)))
        
        # Residual connection
        h1 = h1 + h1_attn + self.residual1(x)
        h1 = self.ln1(h1)
        h1 = F.relu(h1)
        h1 = self.feat_attn1(h1)
        h1 = self.dropout(h1)
        
        # Layer 2: Conv + Attention + Residual
        if PYG_AVAILABLE and hyperedge_index is not None:
            h2 = self.conv2(h1, hyperedge_index)
        else:
            h2 = self.conv2(h1, H_matrix)
        
        h2_attn = self.attn2(h2, H_matrix if H_matrix is not None else torch.eye(h2.size(0)))
        h2 = h2 + h2_attn + self.residual2(h1)
        h2 = self.ln2(h2)
        h2 = F.relu(h2)
        h2 = self.feat_attn2(h2)
        h2 = self.dropout(h2)
        
        # Layer 3: Final conv
        if PYG_AVAILABLE and hyperedge_index is not None:
            h3 = self.conv3(h2, hyperedge_index)
        else:
            h3 = self.conv3(h2, H_matrix)
        
        h3 = self.ln3(h3)
        h3 = F.relu(h3)
        h3 = self.dropout(h3)
        
        # Output layers
        out = F.relu(self.fc1(h3))
        out = torch.sigmoid(self.fc2(out)).squeeze(-1)
        
        return out
    
    def predict_with_uncertainty(self,
                                  x: torch.Tensor,
                                  hyperedge_index: Optional[torch.Tensor],
                                  H_matrix: Optional[torch.Tensor],
                                  n_samples: int = 20) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        MC Dropout for uncertainty quantification.

        Temporarily enables dropout for stochastic forward passes,
        then restores the original eval/train mode.

        Returns:
            mean: Mean prediction
            std:  Standard deviation (uncertainty)
        """
        was_training = self.training
        self.train()  # enable dropout for MC sampling

        predictions = []
        with torch.no_grad():
            for _ in range(n_samples):
                pred = self.forward(x, hyperedge_index, H_matrix)
                predictions.append(pred.unsqueeze(0))

        # Restore original mode
        if not was_training:
            self.eval()

        predictions = torch.cat(predictions, dim=0)
        return predictions.mean(dim=0), predictions.std(dim=0)
    
    def __repr__(self):
        total = sum(p.numel() for p in self.parameters())
        return (f"AdvancedHGNN("
                f"params={total:,}, "
                f"layers=[12→128→64→32→16→1], "
                f"attention=multi-head, "
                f"residual=True)")


# =============================================================================
# GCN BASELINE (For Comparison)
# =============================================================================

class GCNBaseline(nn.Module):
    """
    GCN baseline using clique expansion of the hypergraph.

    Proper graph propagation: h' = ReLU(D^{-1/2} A D^{-1/2} h W)
    so the comparison against HGNN is honest.
    """

    def __init__(self,
                 in_channels: int = 12,
                 hidden1: int = 128,
                 hidden2: int = 64,
                 dropout: float = 0.3):
        super().__init__()

        if PYG_AVAILABLE:
            self.conv1 = GCNConv(in_channels, hidden1)
            self.conv2 = GCNConv(hidden1, hidden2)
        else:
            # Manual GCN: two weight matrices + graph propagation
            self.W1 = nn.Linear(in_channels, hidden1, bias=False)
            self.W2 = nn.Linear(hidden1, hidden2, bias=False)

        self.ln1 = nn.LayerNorm(hidden1)
        self.ln2 = nn.LayerNorm(hidden2)
        self.output = nn.Linear(hidden2, 1)
        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _gcn_propagate(self, x: torch.Tensor, A_norm: torch.Tensor) -> torch.Tensor:
        """Symmetric normalised adjacency propagation."""
        return torch.mm(A_norm, x)

    def _build_adj_from_H(self, H: torch.Tensor) -> torch.Tensor:
        """
        Clique-expand hypergraph to pairwise adjacency, then symmetrically normalise.
        A = H H^T (clamped to binary), then D^{-1/2} A D^{-1/2}
        """
        A = torch.mm(H, H.t())
        A = (A > 0).float()
        A.fill_diagonal_(0)  # remove self-loops (added implicitly below)
        # Add self-loops for stability
        A = A + torch.eye(A.size(0), device=A.device)
        deg = A.sum(dim=1, keepdim=True).clamp(min=1)
        deg_inv_sqrt = deg.pow(-0.5)
        A_norm = deg_inv_sqrt * A * deg_inv_sqrt.t()
        return A_norm

    def forward(self,
                x: torch.Tensor,
                edge_index: Optional[torch.Tensor] = None,
                H_matrix: Optional[torch.Tensor] = None) -> torch.Tensor:

        if PYG_AVAILABLE and edge_index is not None:
            h = F.relu(self.ln1(self.conv1(x, edge_index)))
            h = self.dropout(h)
            h = F.relu(self.ln2(self.conv2(h, edge_index)))
        else:
            # Build adjacency from incidence matrix
            A_norm = self._build_adj_from_H(H_matrix)
            h = F.relu(self.ln1(self._gcn_propagate(self.W1(x), A_norm)))
            h = self.dropout(h)
            h = F.relu(self.ln2(self._gcn_propagate(self.W2(h), A_norm)))

        h = self.dropout(h)
        out = torch.sigmoid(self.output(h)).squeeze(-1)
        return out

    def __repr__(self):
        total = sum(p.numel() for p in self.parameters())
        return f"GCNBaseline(params={total:,}, layers=[12→128→64→1])"


if __name__ == "__main__":
    # Test model
    print("Testing Advanced HGNN...")
    
    model = AdvancedHGNN(in_channels=12, hidden1=128, hidden2=64, hidden3=32)
    print(model)
    
    # Dummy data
    x = torch.randn(100, 12)
    H = torch.randint(0, 2, (100, 8)).float()
    
    # Forward pass
    out = model(x, H_matrix=H)
    print(f"\nOutput shape: {out.shape}")
    print(f"Output range: [{out.min():.3f}, {out.max():.3f}]")
    
    # Uncertainty
    mean, std = model.predict_with_uncertainty(x, None, H, n_samples=10)
    print(f"\nUncertainty shape: {std.shape}")
    print(f"Avg uncertainty: {std.mean():.3f}")
