"""
Feature Attribution and What-If Analysis
=========================================
Lightweight model interpretability using:

- Feature importance via mean-substitution ablation
  (measures how much each feature affects predictions)
- Counterfactual / what-if scenarios
  (what happens to predicted risk if a country improves logistics?)
- Root cause ranking
  (which countries drive the most prediction error?)

Note: this is sensitivity analysis / feature attribution, not causal
inference in the do-calculus sense. No DAG or causal graph is assumed.
"""

import numpy as np
import torch
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

FEATURE_NAMES = [
    'LPI Score', 'Infrastructure', 'Customs', 'Shipments',
    'Competence', 'Timeliness', 'Tracking', 'Economic Stability',
    'Growth Trend', 'Connectivity', 'Vulnerability', 'Resilience'
]

FEATURE_MAP = {
    'LPI Score': 0, 'Infrastructure': 1, 'Customs': 2,
    'Shipments': 3, 'Competence': 4, 'Timeliness': 5,
    'Tracking': 6, 'Economic Stability': 7, 'Growth Trend': 8,
    'Connectivity': 9, 'Vulnerability': 10, 'Resilience': 11,
}


class FeatureAttributor:
    """
    Mean-substitution ablation for feature importance.

    For each feature, replaces it with the dataset mean and measures
    the average change in predicted risk across all countries.
    Larger change = feature matters more to the model.
    """

    def __init__(self, model: torch.nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self.model.eval()

    @torch.no_grad()
    def feature_importance(self,
                           x: torch.Tensor,
                           hyperedge_index,
                           H_matrix: torch.Tensor) -> Dict[str, float]:
        baseline = self.model(x, hyperedge_index, H_matrix)
        importance = {}
        for i, name in enumerate(FEATURE_NAMES):
            x_abl = x.clone()
            x_abl[:, i] = x[:, i].mean()
            ablated = self.model(x_abl, hyperedge_index, H_matrix)
            importance[name] = torch.abs(ablated - baseline).mean().item()

        total = sum(importance.values())
        if total > 0:
            importance = {k: v / total for k, v in importance.items()}
        return importance

    @torch.no_grad()
    def what_if(self,
                country_idx: int,
                x: torch.Tensor,
                hyperedge_index,
                H_matrix: torch.Tensor,
                feature_changes: Dict[str, float]) -> Dict:
        """
        What-if scenario: apply hypothetical feature improvements
        to one country and measure the change in predicted risk.

        Example: what if country improved Infrastructure to 0.9?
        """
        original_risk = self.model(x, hyperedge_index, H_matrix)[country_idx].item()

        x_cf = x.clone()
        for feat_name, new_val in feature_changes.items():
            if feat_name in FEATURE_MAP:
                x_cf[country_idx, FEATURE_MAP[feat_name]] = new_val

        cf_risk = self.model(x_cf, hyperedge_index, H_matrix)[country_idx].item()

        return {
            'original_risk': original_risk,
            'counterfactual_risk': cf_risk,
            'risk_change': cf_risk - original_risk,
            'changes_applied': feature_changes,
        }

    @torch.no_grad()
    def top_risk_countries(self,
                           x: torch.Tensor,
                           hyperedge_index,
                           H_matrix: torch.Tensor,
                           country_names: List[str],
                           top_k: int = 5) -> List[Dict]:
        """Return countries with highest predicted risk."""
        preds = self.model(x, hyperedge_index, H_matrix)
        top_idx = torch.topk(preds, min(top_k, len(preds))).indices
        return [
            {'country': country_names[i], 'predicted_risk': preds[i].item()}
            for i in top_idx
        ]


def run_interpretability(model, test_batch, device, country_names):
    """Run feature attribution and what-if analysis on the test set."""

    print("\n" + "=" * 70)
    print("  FEATURE ATTRIBUTION & WHAT-IF ANALYSIS")
    print("=" * 70)

    attributor = FeatureAttributor(model, device)
    test_item = test_batch[0]

    # 1. Feature importance
    print("\n  [1/3] Feature importance (mean-substitution ablation)...")
    importance = attributor.feature_importance(
        test_item['x'], test_item.get('hyperedge_index'), test_item['H_matrix']
    )
    print("\n  Top 5 features by attribution score:")
    for i, (feat, score) in enumerate(
            sorted(importance.items(), key=lambda x: -x[1])[:5], 1):
        print(f"    {i}. {feat:<25} {score:.4f}")

    # 2. What-if: Singapore improves nothing (already top-ranked)
    #    Use Ireland (EU member, moderate LPI) as a more interesting example
    country_list = sorted(country_names)

    # Use index 0 — safe regardless of how many countries are in the batch
    example_idx = 0

    print(f"\n  [2/3] What-if: top country improves infrastructure to top-tier (0.92)...")
    what_if_result = attributor.what_if(
        example_idx,
        test_item['x'],
        test_item.get('hyperedge_index'),
        test_item['H_matrix'],
        feature_changes={'Infrastructure': 0.92, 'Tracking': 0.88}
    )
    
    print(f"    Current predicted risk:      {what_if_result['original_risk']:.4f}")
    print(f"    After infrastructure upgrade: {what_if_result['counterfactual_risk']:.4f}")
    delta = -what_if_result['risk_change']
    print(f"    Predicted risk reduction:    {delta:+.4f}")

    # 3. Top risk countries
    print(f"\n  [3/3] Highest-risk countries in test scenario...")
    top_countries = attributor.top_risk_countries(
        test_item['x'], test_item.get('hyperedge_index'),
        test_item['H_matrix'], country_list, top_k=5
    )
    for i, entry in enumerate(top_countries, 1):
        print(f"    {i}. {entry['country']:<30} risk={entry['predicted_risk']:.4f}")

    print("\n" + "=" * 70)

    return {
        'feature_importance': importance,
        'what_if_example': what_if_result,
        'top_risk_countries': top_countries,
    }
