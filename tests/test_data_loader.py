"""
Tests for data_loader.py
Run: python -m pytest tests/ -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pytest
from data_loader import load_supply_chain_data, DatasetBuilder, HypergraphBuilder


@pytest.fixture(scope="module")
def loaded_data():
    countries, dataset = load_supply_chain_data(
        lpi_path=os.path.join(os.path.dirname(__file__), '..', 'data', 'lpi_data.xlsx'),
        gdp_path=os.path.join(os.path.dirname(__file__), '..', 'data', 'gdp_data.csv'),
    )
    return countries, dataset


def test_country_count(loaded_data):
    countries, _ = loaded_data
    assert len(countries) >= 100, "Expected at least 100 matched countries"


def test_feature_vector_shape(loaded_data):
    countries, _ = loaded_data
    for name, c in list(countries.items())[:10]:
        fv = c.feature_vector()
        assert fv.shape == (12,), f"{name}: expected shape (12,), got {fv.shape}"


def test_features_normalised(loaded_data):
    countries, _ = loaded_data
    for name, c in countries.items():
        fv = c.feature_vector()
        assert np.all(fv >= 0.0), f"{name}: features contain negative values"
        assert np.all(fv <= 1.0), f"{name}: features exceed 1.0"


def test_dataset_has_three_years(loaded_data):
    _, dataset = loaded_data
    # 3 base scenarios (2020, 2021, 2022) plus augmented copies
    years = {s['year'] for s in dataset}
    assert years == {2020, 2021, 2022}, f"Expected years 2020/2021/2022, got {years}"


def test_dataset_size_with_augmentation(loaded_data):
    _, dataset = loaded_data
    # 3 base + 3*3 augmented = 12 minimum
    assert len(dataset) >= 12, f"Expected >=12 scenarios, got {len(dataset)}"


def test_labels_in_range(loaded_data):
    _, dataset = loaded_data
    for sc in dataset:
        y = sc['risk_labels']
        assert np.all(y >= 0.0) and np.all(y <= 1.0), \
            f"Labels out of [0,1] in year {sc['year']}"


def test_hypergraph_shape(loaded_data):
    countries, dataset = loaded_data
    n = len(countries)
    H = dataset[0]['incidence_matrix']
    assert H.shape[0] == n, "H rows should equal number of countries"
    assert H.shape[1] >= 1, "H should have at least one hyperedge"
    assert set(np.unique(H)).issubset({0.0, 1.0}), "Incidence matrix should be binary"


def test_augmented_features_still_valid(loaded_data):
    _, dataset = loaded_data
    aug_scenarios = [s for s in dataset if s.get('augmented', False)]
    assert len(aug_scenarios) > 0, "Expected some augmented scenarios"
    for sc in aug_scenarios:
        X = sc['node_features']
        assert np.all(X >= 0.0) and np.all(X <= 1.0), \
            "Augmented features out of [0,1]"
