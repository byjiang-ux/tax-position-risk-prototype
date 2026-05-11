
"""
Synthetic dataset generation for uncertain tax position classification.
"""

import numpy as np
import pandas as pd


def generate_dataset(n_samples=2000, random_state=42):
    rng = np.random.default_rng(random_state)

    effective_tax_rate = rng.normal(0.22, 0.05, n_samples)
    deferred_tax_ratio = rng.normal(0.15, 0.07, n_samples)
    foreign_income_ratio = rng.uniform(0, 0.6, n_samples)
    restructuring_flag = rng.binomial(1, 0.25, n_samples)
    related_party_transactions = rng.normal(0.2, 0.1, n_samples)

    latent_risk = (
        2.5 * deferred_tax_ratio
        + 2.0 * foreign_income_ratio
        + 1.8 * restructuring_flag
        + 2.2 * related_party_transactions
        - 1.5 * effective_tax_rate
    )

    probability = 1 / (1 + np.exp(-latent_risk))
    labels = rng.binomial(1, probability)

    return pd.DataFrame({
        "effective_tax_rate": effective_tax_rate,
        "deferred_tax_ratio": deferred_tax_ratio,
        "foreign_income_ratio": foreign_income_ratio,
        "restructuring_flag": restructuring_flag,
        "related_party_transactions": related_party_transactions,
        "risk_label": labels
    })
