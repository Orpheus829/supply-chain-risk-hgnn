"""
Tests for neurosymbolic.py
Run: python -m pytest tests/ -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import pytest
from neurosymbolic import SymbolicConstraints


N = 30
M = 4


@pytest.fixture
def dummy_inputs():
    torch.manual_seed(1)
    features = torch.rand(N, 12)
    risk    = torch.rand(N)
    H       = torch.randint(0, 2, (N, M)).float()
    H[torch.arange(N), torch.randint(0, M, (N,))] = 1.0
    return features, risk, H


def test_penalties_non_negative(dummy_inputs):
    features, risk, H = dummy_inputs
    sc = SymbolicConstraints()
    result = sc(features, risk, H)
    for key in ('penalty_economic', 'penalty_logistics', 'penalty_network', 'total_symbolic_loss'):
        assert result[key].item() >= 0.0, f"{key} is negative"


def test_total_equals_sum_of_parts(dummy_inputs):
    features, risk, H = dummy_inputs
    sc = SymbolicConstraints()
    result = sc(features, risk, H)
    expected = result['penalty_economic'] + result['penalty_logistics'] + result['penalty_network']
    assert torch.isclose(result['total_symbolic_loss'], expected, atol=1e-6), \
        "total_symbolic_loss != sum of individual penalties"


def test_penalties_are_differentiable(dummy_inputs):
    features, risk, H = dummy_inputs
    risk = risk.requires_grad_(True)
    sc = SymbolicConstraints()
    result = sc(features, risk, H)
    result['total_symbolic_loss'].backward()
    assert risk.grad is not None, "Penalties should be differentiable w.r.t. risk scores"
    assert not torch.isnan(risk.grad).any(), "NaN in gradient through symbolic loss"


def test_perfect_predictions_low_penalty(dummy_inputs):
    """If predictions exactly follow domain rules, penalties should be near zero."""
    features, _, H = dummy_inputs
    sc = SymbolicConstraints()

    # Rule 1: risk = 1 - stability (exact match)
    stability = features[:, 7]
    perfect_risk = 1.0 - stability

    result_perfect = sc(features, perfect_risk.clamp(0, 1), H)
    result_random  = sc(features, torch.rand(N), H)

    assert result_perfect['penalty_economic'].item() <= result_random['penalty_economic'].item(), \
        "Perfect predictions should yield lower economic penalty than random"


def test_lambda_weights_scale_penalty(dummy_inputs):
    features, risk, H = dummy_inputs

    sc_light = SymbolicConstraints(lambda_1=0.01, lambda_2=0.01, lambda_3=0.01)
    sc_heavy = SymbolicConstraints(lambda_1=1.0,  lambda_2=1.0,  lambda_3=1.0)

    light = sc_light(features, risk, H)['total_symbolic_loss'].item()
    heavy = sc_heavy(features, risk, H)['total_symbolic_loss'].item()

    assert heavy > light, "Higher lambda weights should produce larger total penalty"
