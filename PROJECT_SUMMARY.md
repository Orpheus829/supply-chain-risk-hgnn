# Supply Chain Risk Prediction — Project Summary

## What you built

A graph neural network that predicts which countries are most economically
vulnerable to supply chain disruptions, validated on real COVID-19 GDP data.

---

## Technical components

### 1. Hypergraph Neural Network (main model)

**Why hypergraph:** Trade blocs connect multiple countries simultaneously.
When COVID disrupted supply chains, all RCEP members were affected at once —
that's a hyperedge relationship. Standard GNNs approximate this with pairwise
edges (clique expansion), which dilutes the signal. HGNNs model it directly.

**Architecture:**
- 3-layer hypergraph convolution with residual connections and layer normalisation
- Multi-head attention (4 heads) on hyperedge aggregation
- MC Dropout for uncertainty quantification at inference time
- ~180K parameters

**GCN baseline:** Same dimensions, but uses clique expansion + symmetric
normalised adjacency (D⁻½ A D⁻½). A proper graph propagation baseline —
not just linear layers.

**Code:** `src/models.py`, `src/training.py`

---

### 2. Neuro-symbolic constraints

Three differentiable domain rules encoded as soft penalties added to the loss:

1. **Economic stability rule:** high GDP volatility → predicted risk should be high
2. **Logistics quality rule:** low LPI score → higher vulnerability
3. **Network exposure rule:** highly connected countries should have correlated risk

These are not hard constraints — they're differentiable penalties that guide
training without blocking gradient flow.

**Ablation study** compares three configurations:
- Pure HGNN (no constraints)
- Light constraints (λ=0.05)
- Full constraints (λ=0.15)

**Code:** `src/neurosymbolic.py`

---

### 3. Feature attribution and what-if analysis

**What it is:** Mean-substitution ablation. For each feature, replace it with
the dataset mean and measure the average change in predicted risk across all
countries. This tells you what the model relies on.

**What it is not:** Causal inference. No DAG, no do-calculus, no
interventional distribution. These are sensitivity scores, not causal effects.

**What-if scenarios:** Hypothetically change a country's features
(e.g. infrastructure 0.69 → 0.92) and observe the change in predicted risk.
Useful for "what would need to improve for this country's risk to drop?"

**Code:** `src/interpretability.py`

---

## Data

| Source | What it provides |
|---|---|
| World Bank LPI | 7 logistics dimensions for 135 countries |
| World Bank GDP | Annual GDP growth 2017–2022 |

Feature engineering produces 12 dimensions per country from these two sources.
Labels are GDP disruption (pre-COVID baseline minus actual), normalised to [0,1].

Three years used: 2020 (COVID shock), 2021 (recovery), 2022 (stabilisation).

---

## Experiment setup

- **Train/val/test split:** 70/15/15 on real scenarios; augmented scenarios go to train only
- **Augmentation:** 3 copies of each real scenario with small Gaussian noise (σ=0.015), clipped to [0,1]
- **Val and test:** real, unmodified scenarios only
- **Reproducibility:** random seed=42 throughout; `outputs/results.json` written after every run

---

## Results

Run `python3 main.py` to get exact numbers. All metrics are written to
`outputs/results.json`. Figures saved to `figures/`.

Do not rely on any numbers in this document — run the pipeline.

---

## How to talk about this project

**One sentence:**
> "I built a hypergraph neural network to predict which countries are most
> economically vulnerable to supply chain disruptions, using World Bank logistics
> and GDP data across 135 countries and three COVID disruption years."

**Architecture question:**
> "I used a hypergraph instead of a standard GNN because trade blocs connect
> multiple countries simultaneously — that's a hyperedge relationship that GNNs
> can only approximate with clique expansion. The ablation study shows the
> symbolic constraints reduce physics violations while maintaining accuracy."

**Interpretability question:**
> "I compute feature attribution via mean-substitution ablation — replace each
> feature with its mean and measure prediction change. It's sensitivity analysis,
> not causal inference, and I'm careful to frame it that way."

**What-if question:**
> "I can run counterfactual scenarios: hypothetically improve a country's
> infrastructure and observe the change in predicted risk. For example, improving
> Ireland's infrastructure from 0.69 to 0.92 reduces predicted risk by ~0.02 —
> small, because Ireland's risk is already low and driven by economic exposure,
> not logistics gaps."

---

## Known limitations (be honest about these)

- Small dataset: 135 countries × 3 years = 405 base samples
- Hyperedges are trade bloc memberships, not actual trade volumes
- Only one LPI survey edition (2023) — no temporal graph evolution
- Feature attribution ≠ causal inference
- Not deployed — this is a research/portfolio project, not a production system

