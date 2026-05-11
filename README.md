
# Tax Position Risk Prototype

## Project Overview
This repository contains a lightweight research prototype for classifying uncertain tax positions using interpretable machine learning techniques.

The project compares:
1. A baseline logistic regression model.
2. A knowledge-guided ensemble model that combines rule-derived expert signals with gradient boosting.

The prototype demonstrates how domain-informed features can improve classification stability and interpretability for financial risk analysis tasks.

---

## Research Problem
How can lightweight, interpretable machine learning methods improve the classification of uncertain tax positions compared to standard linear baselines?

The repository focuses on a small but meaningful problem:
- Predict whether a tax position should be flagged for elevated review risk.
- Use structured synthetic financial features.
- Compare a standard baseline against a knowledge-guided hybrid approach.

---

## Why the Topic Matters
Organizations managing complex tax reporting processes often face ambiguity in identifying positions that require deeper review. Small improvements in early-stage risk identification can reduce downstream audit workload and improve consistency.

This prototype focuses on:
- interpretability,
- reproducibility,
- lightweight experimentation,
- and structured financial reasoning.

---

## Repository Structure

```

tax-position-risk-prototype/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── baseline.py
│   ├── model.py
│   ├── evaluation.py
│   └── visualization.py
├── experiments/
│   └── run_experiment.py
├── docs/
│   ├── methodology.md
│   ├── limitations.md
│   └── research_positioning.md
└── tests/
    └── test_basic.py

```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Quick Start

```bash
python experiments/run_experiment.py
```

The experiment will:
1. Generate synthetic tax-risk data.
2. Train baseline and hybrid models.
3. Evaluate model performance.
4. Save visualizations.

---

## Methodology Summary

### Baseline
- Logistic Regression
- Uses standardized financial features

### Improved Method
- Knowledge-guided hybrid model
- Combines:
  - domain-derived rule scores,
  - engineered interaction features,
  - Gradient Boosting classifier

### Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

---

## Example Output

```text
Baseline ROC-AUC: 0.78
Hybrid ROC-AUC:   0.86
```

A ROC curve visualization is saved to:

```text
outputs/roc_curve.png
```

---

## Limitations
- Uses synthetic data only.
- Not suitable for production tax decision-making.
- Simplifies complex accounting and regulatory processes.

See `docs/limitations.md` for details.

---

## Future Work
- Incorporate temporal financial sequences.
- Add explainability dashboards.
- Explore graph-based entity relationships.
- Compare with probabilistic uncertainty models.

---

## Disclaimer
This repository is a research prototype intended for experimentation and educational purposes only.
