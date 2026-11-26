"""Create k-anonymized releases of the training data for each k in config.K_VALUES."""
import pandas as pd

from src import config
from src.kanon import group_sizes, k_anonymize

config.make_dirs()

train = pd.read_csv(config.TRAIN_CSV)

sizes = group_sizes(train)
print(f"Original: {(sizes == 1).mean():.1%} of rows unique on quasi-identifiers")

for k in config.K_VALUES:
    release = k_anonymize(train, k, age_bin=config.AGE_BIN)
    release.to_csv(config.DATA_RELEASES / f"kanon_k{k}.csv", index=False)

    removed = 1 - len(release) / len(train)
    print(f"k={k:>2} | rows kept {len(release):,} | removed {removed:.1%} "
          f"| smallest group {group_sizes(release).min()}")