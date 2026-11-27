"""Paired bootstrap confidence intervals for differences in test AUC between releases."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import config

predictions = pd.read_csv(config.RESULTS / "predictions.csv")
y = predictions[config.TARGET].to_numpy()
n = len(y)

rng = np.random.default_rng(config.SEED)


def bootstrap(release, original):
    """AUC difference (release - original) on N_BOOTSTRAP resamples of the test set."""
    diffs = []
    for _ in range(config.N_BOOTSTRAP):
        idx = rng.choice(n, size=n, replace=True)
        diffs.append(roc_auc_score(y[idx], release[idx]) - roc_auc_score(y[idx], original[idx]))
    return np.array(diffs)


# Comparisons as (A, B), evaluated as A - B
models = ["logistic_regression", "random_forest"]
releases = ["kanon_k5", "kanon_k10", "kanon_k25", "vae_synth", "naive_synth"]

comparisons = []
for model in models:
    for release in releases:
        comparisons.append((f"{model}__{release}", f"{model}__original"))
    comparisons.append((f"{model}__vae_synth", f"{model}__kanon_k10"))
comparisons.append(("random_forest__original", "logistic_regression__original"))

results = []
for a, b in comparisons:
    scores_a = predictions[a].to_numpy()
    scores_b = predictions[b].to_numpy()

    diffs = bootstrap(scores_a, scores_b)
    observed = roc_auc_score(y, scores_a) - roc_auc_score(y, scores_b)
    low, high = np.percentile(diffs, [2.5, 97.5])

    results.append({
        "comparison": f"{a} vs {b}",
        "difference": observed,
        "ci_low": low,
        "ci_high": high,
        "significant": (low > 0) or (high < 0),
    })

significance = pd.DataFrame(results)
significance.to_csv(config.RESULTS / "significance.csv", index=False)
print(significance.to_string(index=False))