
"""
Knowledge-guided hybrid model.
"""

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier


def build_rule_score(df):
    score = (
        (df["deferred_tax_ratio"] > 0.2).astype(int)
        + (df["foreign_income_ratio"] > 0.35).astype(int)
        + (df["related_party_transactions"] > 0.25).astype(int)
        + df["restructuring_flag"]
    )
    return score


def augment_features(df):
    augmented = df.copy()
    augmented["rule_score"] = build_rule_score(df)
    augmented["tax_interaction"] = (
        df["foreign_income_ratio"] * df["related_party_transactions"]
    )
    return augmented


def train_hybrid_model(X_train, y_train):
    X_aug = augment_features(X_train)

    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        random_state=42
    )

    model.fit(X_aug, y_train)
    return model
