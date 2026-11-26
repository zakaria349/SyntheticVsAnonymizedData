"""Load the UCI Adult dataset, clean it, and save a stratified train/test split."""
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from src import config

config.make_dirs()

# Load data
df = fetch_openml(name="adult", version=2, as_frame=True).frame

# Target: 1 if income > 50K, else 0
df = df.rename(columns={"class": config.TARGET})
df[config.TARGET] = (df[config.TARGET] == ">50K").astype(int)

# Remove unused columns and rows with missing values
df = df.drop(columns=config.DROP)
df_clean = df.dropna().reset_index(drop=True)

# Consistent types and column order
df_clean[config.CATEGORICAL] = df_clean[config.CATEGORICAL].astype(str)
df_clean[config.NUMERIC] = df_clean[config.NUMERIC].astype(int)
df_clean = df_clean[config.NUMERIC + config.CATEGORICAL + [config.TARGET]]

# Stratified train/test split
train, test = train_test_split(
    df_clean,
    test_size=config.TEST_SIZE,
    random_state=config.SEED,
    stratify=df_clean[config.TARGET],
)

train.to_csv(config.TRAIN_CSV, index=False)
test.to_csv(config.TEST_CSV, index=False)

# Summary
print(f"Loaded: {len(df):,} rows")
print(f"After dropping missing values: {len(df_clean):,} rows ({len(df) - len(df_clean):,} removed)")
print(f"Train: {len(train):,} rows | Test: {len(test):,} rows")
print(f"Share earning >50K -- train: {train[config.TARGET].mean():.1%}, test: {test[config.TARGET].mean():.1%}")