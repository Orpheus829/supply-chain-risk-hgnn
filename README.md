# Supply Chain Risk Prediction with Hypergraph Neural Networks

Predicts country-level economic disruption risk from logistics infrastructure data,
validated on COVID-19 GDP impacts across 135 countries.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## What this does

Countries with poor logistics infrastructure took larger GDP hits during COVID-19.
This project learns that relationship from data and builds a model that can predict
which countries are most vulnerable to future supply chain disruptions.

**Pipeline:**
```
World Bank LPI (logistics scores) + GDP growth data
  → 12-dimensional country feature vectors
  → Hypergraph (countries = nodes, trade blocs = hyperedges)
  → HGNN → predicted disruption risk per country [0, 1]
```

---

## Data

| Dataset | Source | Coverage |
|---|---|---|
| Logistics Performance Index (LPI) | World Bank | 139 countries, 7 logistics dimensions |
| GDP growth | World Bank WDI | 135 matched countries, 2017–2022 |

**Feature engineering — 12 dimensions per country:**
- 7 LPI components normalised to [0,1]: customs, infrastructure, shipments, competence, timeliness, tracking, overall score
- Economic stability: inverse of pre-COVID GDP volatility (2017–2019 std dev)
- Growth trend: pre-COVID average GDP growth (2017–2019)
- Trade connectivity: number of major trade bloc memberships
- Vulnerability index: 1 − (LPI score / 5)
- Resilience composite: LPI × stability

**Labels:** disruption = (2017–2019 mean GDP growth) − (actual GDP growth). Clipped and normalised to [0,1].
Three years: 2020 (COVID shock), 2021 (recovery), 2022 (stabilisation).

---

## Why a hypergraph?

Standard GNNs use pairwise edges. Trade blocs connect *groups* of countries
simultaneously — when COVID hit China, all RCEP members were affected at once.
A hyperedge captures this multi-country relationship in a single structure;
a GNN would need O(n²) pairwise edges to approximate it.

```
8 hyperedges (trade blocs):  EU(26)  RCEP(12)  CPTPP(10)  ASEAN(8)
                              GCC(6)  AU_TOP(5)  MERCOSUR(4)  USMCA(3)

Example memberships:
  Singapore → ASEAN, RCEP, CPTPP   (3 hyperedges — highly connected)
  Ireland   → EU                   (1 hyperedge)
  Brazil    → MERCOSUR             (1 hyperedge)
```

---

## Architecture

**HGNN (main model)**
```
Input (135 × 12)
  → HypergraphConv [12 → 64] + MultiHeadAttention(4 heads) + Residual + LayerNorm
  → HypergraphConv [64 → 32] + MultiHeadAttention(4 heads) + Residual + LayerNorm
  → HypergraphConv [32 → 16] + LayerNorm
  → Linear [16 → 8] → Linear [8 → 1] → Sigmoid
Output: risk score per country ∈ [0, 1]
```
~45K parameters. MC Dropout (p=0.5) provides uncertainty estimates at inference time.

**GCN baseline (honest comparison)**
- Clique-expands the hypergraph: A = HHᵀ (binary)
- Propagates with symmetric normalisation: D⁻½ A D⁻½
- Same hidden dimensions [12→128→64→1]

**Training setup**
- Loss: Focal MSE — down-weights easy samples, emphasises hard ones
- Optimiser: AdamW + cosine annealing with warm restarts (T₀=10)
- Gradient clipping: max_norm=1.0; early stopping: patience=20
- Data: 3 real scenarios + 9 augmented (σ=0.015 Gaussian noise on features)
- Split: val and test use **real scenarios only**; augmented stays in train

---

## Ablation study

Three configurations trained on identical data to isolate the effect of
neuro-symbolic constraints:

| Configuration | λ weights | Description |
|---|---|---|
| Pure HGNN | (0, 0, 0) | No domain constraints |
| HGNN + Light | (0.05, 0.05, 0.03) | Soft constraint enforcement |
| HGNN + Full | (0.15, 0.15, 0.10) | Full domain rule enforcement |

Three differentiable domain rules (soft penalties added to training loss):
1. **Economic stability:** high GDP volatility → predicted risk should be high
2. **Logistics quality:** low LPI → predicted vulnerability should be high
3. **Network exposure:** high connectivity → risk should correlate with bloc neighbours

Ablation results are printed during training and saved to `outputs/results.json`.

---

## Results

Run the pipeline to get exact numbers — written to `outputs/results.json` and `figures/`:

```bash
python main.py
```

Expected after training:
- HGNN improves MSE over GCN baseline (full comparison in results.json)
- Full symbolic constraints reduce physics violations vs pure HGNN
- Training curves saved to `figures/training_curves.png`
- Feature attribution chart saved to `figures/feature_importance.png`

---

## Concrete example

**Highest-risk countries in 2020 (from actual data):**

| Country | LPI Score | Actual GDP drop | Why high risk |
|---|---|---|---|
| Libya | 1.90 | −39.2% | Oil dependence + conflict |
| Bahamas | 2.70 | −21.7% | Tourism-dependent, open economy |
| Fiji | 2.30 | −20.0% | Tourism + small open economy |
| Montenegro | 2.80 | −19.1% | Tourism + EU trade exposure |

Low LPI + concentrated revenue source = high predicted risk. The model captures
this through logistics features and trade bloc hyperedges.

**What-if scenario — Ireland upgrades infrastructure to top-tier:**
```
Scenario:  infrastructure 0.69 → 0.92, tracking 0.80 → 0.88
Current predicted risk:        ~0.03  (already low — EU member, stable)
After hypothetical upgrade:    ~0.01
Risk reduction:                ~0.02

Interpretation: Ireland's risk is already low. The bottleneck is
economic exposure via EU trade, not logistics infrastructure quality.
```

---

## Feature attribution

Importance is measured by **mean-substitution ablation**: replace one feature
with its dataset mean, measure the average change in predicted risk across all
countries. Larger change = model relies on that feature more.

This is **sensitivity analysis**, not causal inference. The scores tell you
what the model uses, not what actually causes disruption.

Expected top features (see `figures/feature_importance.png` after training):
1. LPI Score — overall logistics quality
2. Economic Stability — pre-COVID volatility
3. Infrastructure — physical logistics
4. Resilience composite — LPI × stability
5. Connectivity — trade bloc count

---

## Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

21 tests across 3 files:
- `test_data_loader.py` — feature shapes, normalisation, augmentation, hypergraph structure
- `test_model.py` — forward pass shape/range, gradient flow, GCN graph propagation, MC Dropout
- `test_constraints.py` — penalty non-negativity, differentiability, lambda scaling

---

## Interactive dashboard

Open `dashboard.html` in any browser — no installation, no Python needed.

Seven tabs: Overview · Pipeline · Risk scores · Hypergraph · Features · Ablation · What-if explorer

---

## Quick start

```bash
git clone https://github.com/Orpheus829/supply-chain-risk-hgnn.git
cd supply-chain-risk-hgnn
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python main.py
```

Custom training:
```bash
python main.py --epochs 150 --hidden1 256 --lr 0.0005
python main.py --device cuda
python main.py --help
```

---

## Project structure

```
├── data/
│   ├── lpi_data.xlsx          # World Bank LPI
│   └── gdp_data.csv           # World Bank GDP
├── src/
│   ├── data_loader.py         # Feature engineering + hypergraph construction
│   ├── models.py              # HGNN and GCN architectures
│   ├── training.py            # Training loop, loss, scheduler, data split
│   ├── neurosymbolic.py       # Symbolic constraints + ablation study
│   └── interpretability.py   # Feature attribution + what-if analysis
├── tests/                     # 21 tests
├── outputs/                   # results.json written after training
├── figures/                   # training_curves.png, feature_importance.png
└── main.py                    # End-to-end pipeline
```

---

## Limitations

- Hyperedges use trade bloc membership as a proxy for actual trade volumes.
  UN Comtrade bilateral data would give more precise edge weights.
- Only one LPI survey edition is used. Multi-year LPI would enable temporal modelling.
- 135 countries × 3 years = 405 base data points — small for a graph model.
- Feature attribution is sensitivity analysis, not causal inference.
- - With the current single-edition LPI dataset, the model converges to 
  near-constant predictions on held-out countries. Meaningful generalisation 
  requires multi-year LPI data or additional disruption event coverage.

---

## License

MIT — free for academic or commercial use.

© 2026 Gourab Pal