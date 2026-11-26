"""Convert between data frames and the numeric matrix used by the VAE."""
import numpy as np
import pandas as pd

from src import config

SKEWED = ["capital-gain", "capital-loss"]
CATEGORICAL = config.CATEGORICAL + [config.TARGET]


class TabularTransformer:
    """Encode rows as [standardized numeric columns | one-hot categorical columns] and back.
    Skewed columns are log-transformed first. The target is treated as categorical."""

    def fit(self, df):
        numeric = self._log(df[config.NUMERIC])
        self.mean, self.std = numeric.mean(), numeric.std()
        self.min, self.max = df[config.NUMERIC].min(), df[config.NUMERIC].max()
        self.categories = {col: sorted(df[col].unique()) for col in CATEGORICAL}
        self.cat_sizes = [len(cats) for cats in self.categories.values()]
        return self

    def transform(self, df):
        numeric = ((self._log(df[config.NUMERIC]) - self.mean) / self.std).to_numpy()
        one_hot = [np.eye(len(cats))[pd.Categorical(df[col], categories=cats).codes]
                   for col, cats in self.categories.items()]
        return np.hstack([numeric] + one_hot).astype(np.float32)

    def inverse_transform(self, numeric, category_indices):
        """Rebuild a data frame from numeric values and one category index per categorical column."""
        df = pd.DataFrame(numeric, columns=config.NUMERIC) * self.std + self.mean
        df[SKEWED] = np.expm1(df[SKEWED])
        df = df.round().clip(self.min, self.max, axis=1).astype(int)
        for i, (col, cats) in enumerate(self.categories.items()):
            df[col] = np.asarray(cats)[category_indices[:, i]]
        return df

    @staticmethod
    def _log(df):
        df = df.astype(float)
        df[SKEWED] = np.log1p(df[SKEWED])
        return df