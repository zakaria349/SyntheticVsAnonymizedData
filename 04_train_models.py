from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.base import clone
import pandas as pd

from src.kanon import generalize
from src import config
from src.data import load_releases

models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=config.SEED)
}

def train_model(df, classifier):
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), config.NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), config.CATEGORICAL),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", clone(classifier)),
    ])

    pipeline.fit(X, y)

    return pipeline

# Load data
test = pd.read_csv(config.TEST_CSV)

releases = load_releases()

test_generalized = generalize(test, config.AGE_BIN)

results = []
predictions = {}

for name, train_df in releases.items():
    test_set = test_generalized if name.startswith("kanon") else test
    X_test = test_set.drop(columns=[config.TARGET])
    y_test = test_set[config.TARGET]

    for model_name, classifier in models.items():
        model = train_model(train_df, classifier)

        proba = model.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, proba)
        accuracy = accuracy_score(y_test, proba >= 0.5)

        results.append({"dataset": name, "model": model_name, "auc": auc, "accuracy": accuracy})

        predictions[f"{model_name}__{name}"] = proba

results_df = pd.DataFrame(results)
results_df.to_csv(config.RESULTS / "model_results.csv", index=False)
print(results_df.sort_values(["model", "auc"], ascending=[True, False]))

predictions_df = pd.DataFrame(predictions)
predictions_df[config.TARGET] = y_test.to_numpy()
predictions_df.to_csv(config.RESULTS / "predictions.csv", index=False)