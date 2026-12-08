# Keplar-Object-of-Intrest-Classifer

An end-to-end Python pipeline that classifies Kepler Objects of Interest (KOIs) as **confirmed planets**, **candidates**, or **false positives**.

## The question

Can summary transit and stellar parameters alone separate real planets from impostors, or does the raw light curve add real signal?

This project tests both sides: a set of tabular baselines on NASA Exoplanet Archive features, and a hybrid neural network that adds phase-folded Kepler light curves.

## Approach

### 1. Tabular models

- **Data:** KOI features from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/).
- **Models compared:** K-Nearest Neighbors, SVM, Random Forest, Gradient Boosting, XGBoost.
- **Evaluation:** stratified train/test splits, class weighting for label imbalance, and 5-fold cross-validated **macro-F1**.
- **Leakage control:** NASA Robovetter output columns (`koi_score`, `koi_fpflag_*`) are removed. Without this, a model could simply reproduce NASA's own vetting decision instead of learning from transit and stellar parameters.

### 2. Light-curve processing

Kepler light curves are downloaded from MAST with [`lightkurve`](https://docs.lightkurve.org/), then:

1. Flattened to remove long-term stellar and instrumental trends
2. Phase-folded on each KOI's orbital period
3. Binned into a **global view** (full orbit) and a **local view** (zoomed on the transit)

### 3. Hybrid neural network

A three-branch PyTorch network, modeled on [Shallue & Vanderburg (2018)](https://arxiv.org/abs/1712.05044):

| Branch | Input | Architecture |
|---|---|---|
| Global | Binned global view | 1D CNN |
| Local | Binned local view | 1D CNN |
| Tabular | Stellar and transit parameters | Dense layers |

The three branches are combined to produce the final classification.

## Results

| Model | Macro-F1 |
|---|---|
| **Gradient Boosting (best tabular)** | **0.7586** |

Evaluated on 1,900 held-out KOIs.

The light-curve / hybrid model is implemented but **still under evaluation**, so there are no results to report for it yet. Whether the raw light curve adds signal beyond tabular features is the open question this stage is meant to answer.

## Repository structure

The pipeline lives in a single script, `koi_pipeline.py`, with three stages:

- **Tabular:** feature preparation and classical model comparison
- **Light curve:** download, flatten, fold, and bin
- **Hybrid:** the three-branch PyTorch network

## Installation

```bash
git clone <repo-url>
cd <repo-name>
pip install numpy pandas matplotlib scikit-learn xgboost torch lightkurve
```

## Usage

```bash
python koi_pipeline.py
```

<!-- Document stage selection, arguments, and expected outputs here. -->

## Stack

Python, pandas, NumPy, scikit-learn, XGBoost, PyTorch, lightkurve, Matplotlib.

## Status

- [x] Tabular model comparison
- [x] Light-curve extraction and binning
- [x] Hybrid network implemented
- [ ] Hybrid network evaluation (in progress)

## References

- Shallue, C. J., & Vanderburg, A. (2018). *Identifying Exoplanets with Deep Learning: A Five-Planet Resonant Chain around Kepler-80 and an Eighth Planet around Kepler-90.* The Astronomical Journal, 155(2), 94.
- NASA Exoplanet Archive, KOI cumulative table.
- Kepler light curves via MAST, accessed with `lightkurve`.

## License

<!-- Add a license -->
