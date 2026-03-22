"""
Tests for models.py
Run: python -m pytest tests/ -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import numpy as np
import pytest
from models import AdvancedHGNN, GCNBaseline


N = 40   # dummy country count
M = 5    # dummy hyperedge count
IN = 12


@pytest.fixture
def dummy_data():
    torch.manual_seed(0)
    x = torch.rand(N, IN)
    H = torch.randint(0, 2, (N, M)).float()
    # Ensure every node belongs to at least one hyperedge
    H[torch.arange(N), torch.randint(0, M, (N,))] = 1.0
    return x, H


def test_hgnn_output_shape(dummy_data):
    x, H = dummy_data
    model = AdvancedHGNN(in_channels=IN)
    out = model(x, H_matrix=H)
    assert out.shape == (N,), f"Expected ({N},), got {out.shape}"


def test_hgnn_output_in_range(dummy_data):
    x, H = dummy_data
    model = AdvancedHGNN(in_channels=IN)
    out = model(x, H_matrix=H)
    assert torch.all(out >= 0.0) and torch.all(out <= 1.0), \
        "HGNN output should be in [0, 1] (sigmoid)"


def test_hgnn_gradients_flow(dummy_data):
    x, H = dummy_data
    model = AdvancedHGNN(in_channels=IN)
    model.train()
    out = model(x, H_matrix=H)
    loss = out.mean()
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(p.grad).any(), f"NaN gradient in {name}"


def test_gcn_output_shape(dummy_data):
    x, H = dummy_data
    model = GCNBaseline(in_channels=IN)
    out = model(x, H_matrix=H)
    assert out.shape == (N,), f"Expected ({N},), got {out.shape}"


def test_gcn_output_in_range(dummy_data):
    x, H = dummy_data
    model = GCNBaseline(in_channels=IN)
    out = model(x, H_matrix=H)
    assert torch.all(out >= 0.0) and torch.all(out <= 1.0), \
        "GCN output should be in [0, 1] (sigmoid)"


def test_gcn_uses_graph_structure(dummy_data):
    """GCN with real graph propagation should differ from identity propagation."""
    x, H = dummy_data
    model = GCNBaseline(in_channels=IN)
    model.eval()

    # Output with real H
    out_real = model(x, H_matrix=H).detach()

    # Output with identity-ish H (single isolated hyperedge per node)
    H_diag = torch.eye(N, N).float()[:, :min(N, M*5)]
    H_diag = torch.zeros(N, M)
    for i in range(N):
        H_diag[i, i % M] = 1.0
    out_diag = model(x, H_matrix=H_diag).detach()

    # They should differ — graph structure matters
    assert not torch.allclose(out_real, out_diag, atol=1e-4), \
        "GCN output identical regardless of graph — propagation may not be working"


def test_mc_dropout_uncertainty(dummy_data):
    x, H = dummy_data
    model = AdvancedHGNN(in_channels=IN, dropout=0.4)
    mean, std = model.predict_with_uncertainty(x, None, H, n_samples=20)

    assert mean.shape == (N,)
    assert std.shape == (N,)
    assert torch.all(std >= 0), "Std dev should be non-negative"
    assert std.mean() > 1e-6, "Expected non-zero uncertainty with dropout=0.4"


def test_mc_dropout_restores_eval_mode(dummy_data):
    x, H = dummy_data
    model = AdvancedHGNN(in_channels=IN)
    model.eval()
    model.predict_with_uncertainty(x, None, H, n_samples=5)
    assert not model.training, "Model should return to eval mode after uncertainty estimation"


def test_hgnn_deterministic_in_eval(dummy_data):
    x, H = dummy_data
    model = AdvancedHGNN(in_channels=IN)
    model.eval()
    with torch.no_grad():
        out1 = model(x, H_matrix=H)
        out2 = model(x, H_matrix=H)
    assert torch.allclose(out1, out2), "Eval mode should be deterministic"
