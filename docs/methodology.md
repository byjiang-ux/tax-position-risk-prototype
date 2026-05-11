
# Methodology

## Objective
The prototype evaluates whether domain-guided feature engineering can improve classification performance for uncertain tax position risk identification.

## Dataset
Synthetic structured financial data is generated to simulate:
- effective tax rates,
- deferred tax ratios,
- foreign income exposure,
- restructuring events,
- related-party transaction intensity.

## Baseline
A logistic regression model is used as a simple interpretable benchmark.

## Improved Method
The hybrid model introduces:
1. Rule-derived expert scoring.
2. Interaction features.
3. Gradient boosting classification.

## Evaluation
Performance is measured using:
- accuracy,
- precision,
- recall,
- F1-score,
- ROC-AUC.

## Reproducibility
The experiment uses fixed random seeds and deterministic preprocessing steps.
