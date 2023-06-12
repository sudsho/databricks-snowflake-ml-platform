"""
Unit tests for the transform helpers that do not require Snowflake or Spark.

We test compute_ks, lift_at_k, and PSI on well-known inputs.
"""
import numpy as np
import pytest

from src.train.train_churn import compute_ks, lift_at_k
from src.monitor.inference_table_analyze import population_stability_index


def test_compute_ks_perfect_separation():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.15, 0.2, 0.8, 0.9, 0.95])
    ks = compute_ks(y, scores)
    assert ks == pytest.approx(1.0, abs=1e-6)


def test_compute_ks_random_scores_is_low():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=2000)
    scores = rng.random(2000)
    ks = compute_ks(y, scores)
    assert ks < 0.1


def test_lift_at_k_perfect_positives_on_top():
    y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.9, 0.95])
    # base rate = 0.2, top 20% = 2 rows, both positive => lift = 1.0 / 0.2 = 5
    lift = lift_at_k(y, scores, k=0.2)
    assert lift == pytest.approx(5.0, rel=1e-4)


def test_psi_identical_distributions_is_near_zero():
    rng = np.random.default_rng(1)
    a = rng.normal(size=5000)
    b = rng.normal(size=5000)
    assert population_stability_index(a, b) < 0.05


def test_psi_shifted_distribution_is_high():
    rng = np.random.default_rng(2)
    a = rng.normal(loc=0, size=5000)
    b = rng.normal(loc=1.5, size=5000)
    assert population_stability_index(a, b) > 0.25
