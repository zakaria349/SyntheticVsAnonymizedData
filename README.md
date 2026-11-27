# Synthetic Data vs. Anonymization: A Privacy–Utility Comparison

Organizations that hold data about people often want to share it for analysis without exposing individuals. This project compares two ways of preparing such a release from the UCI Adult census dataset:

- **k-anonymization**: generalizing quasi-identifiers (age, sex, race, marital status, native country) so every combination is shared by at least k people, and suppressing the rest.
- **Synthetic data**: training a tabular variational autoencoder (VAE) on the real data and releasing generated records instead.

Each release is evaluated on two axes:

- **Utility**: how well models trained on the release predict income (>50K) on a held-out set of real people.
- **Privacy**: how well a nearest-neighbor membership inference attack can tell whether a person was in the training data.

## Key results

| Release | Random forest test AUC | Membership attack AUC |
|---|---|---|
| Original data | 0.911 | 0.913 |
| k-anonymity (k = 5, 10, 25) | ≈ 0.912 | ≈ 0.77 |
| VAE synthetic | 0.886 | 0.504 |
| Naive synthetic (independent columns) | 0.528 | 0.504 |

- k-anonymization kept essentially all utility but still leaked membership: only the quasi-identifiers are generalized, so released rows remain real records.
- The VAE reduced the attack to chance level at a utility cost of about 0.025 AUC (95% bootstrap CI: −0.028 to −0.022).
- The random forest outperformed logistic regression by 0.011 AUC (95% CI: 0.009 to 0.013).

A membership attack AUC of 0.5 means the attacker does no better than chance. The attack used here is simple, so results are a lower bound on leakage.

## Project structure

```
├── src/
│   ├── config.py           # paths, seed, column definitions, experiment settings
│   ├── data.py             # loads the training data and all releases
│   ├── kanon.py            # generalization and k-anonymization
│   ├── transform.py        # encodes rows for the VAE and decodes generated rows
│   └── vae.py              # tabular VAE model
├── 01_prepare_data.py      # download, clean, and split the data (70/30, stratified)
├── 02_kanonymize.py        # build k-anonymized releases
├── 03_synthesize.py        # train the VAE; build VAE and naive synthetic releases
├── 04_train_models.py      # train logistic regression and random forest on each release
├── 05_privacy.py           # membership inference attack and exact-match rates
├── 06_significance.py      # paired bootstrap confidence intervals for AUC differences
├── figures.ipynb           # figures for the report
├── results/                # metric tables and figures
└── requirements.txt
```

`data/` and `models/` are created by the scripts and are not tracked.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

Run the scripts in order from the project root:

```bash
python 01_prepare_data.py
python 02_kanonymize.py
python 03_synthesize.py
python 04_train_models.py
python 05_privacy.py
python 06_significance.py
```

Then open `figures.ipynb` to regenerate the figures. `03_synthesize.py` uses a GPU if one is available but also runs on CPU in a few minutes. All randomness is seeded (`SEED` in `src/config.py`).

## Method summary

- **Data**: UCI Adult (48,842 rows; 45,222 after removing rows with missing values), split 70/30 into training and test sets, stratified on income. `fnlwgt` and `education-num` are dropped.
- **k-anonymization**: age in 10-year bins (replaced by the bin midpoint), marital status as married / not married, native country as United States / other, race as White / other; rows in groups smaller than k are removed. The test set is generalized the same way before evaluation.
- **VAE**: numeric columns standardized (capital gain and loss log-transformed first), categorical columns one-hot encoded; loss is reconstruction (MSE + per-column cross-entropy) plus KL divergence. Synthetic categories are sampled from the predicted probabilities.
- **Utility**: logistic regression (baseline) and random forest (primary) with identical settings for every release, evaluated on the same real test set.
- **Privacy**: 13,567 training records (members) and the 13,567 test records (non-members) are each matched to their nearest record in the release; attack AUC uses negative distance as the membership score.
- **Significance**: paired bootstrap (1,000 resamples of the test set) on AUC differences.

## Data

UCI Adult dataset (Becker & Kohavi, 1996), loaded from OpenML via scikit-learn.
