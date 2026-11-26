import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score

from src import config
from src.kanon import generalize
from src.data import load_releases

train = pd.read_csv(config.TRAIN_CSV)

non_members = pd.read_csv(config.TEST_CSV)
members = train.sample(len(non_members), random_state=config.SEED)

def snoop(release, members, non_members):

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), config.NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.CATEGORICAL + [config.TARGET]),
    ])

    members_enc = preprocessor.fit_transform(members)
    non_members_enc = preprocessor.transform(non_members)
    release_enc = preprocessor.transform(release)

    nn = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(release_enc)
    member_dist = nn.kneighbors(members_enc)[0][:, 0]
    non_members_dist = nn.kneighbors(non_members_enc)[0][:, 0]

    labels = np.concatenate([np.ones(len(member_dist)), np.zeros(len(non_members_dist))])
    scores = -np.concatenate([member_dist, non_members_dist])
    attack_auc = roc_auc_score(labels, scores)

    member_exact = (member_dist < 1e-6).mean()
    non_members_exact = (non_members_dist < 1e-6).mean()

    return {
        "attack_auc": attack_auc,
        "member_exact_match": member_exact,
        "non_members_exact_match": non_members_exact,
    }

releases = load_releases()
results = []

members_generalized = generalize(members, config.AGE_BIN)
non_members_generalized = generalize(non_members, config.AGE_BIN)

for name, release in releases.items():
    members_set = members_generalized if name.startswith("kanon") else members
    non_members_set = non_members_generalized if name.startswith("kanon") else non_members

    result = snoop(release, members_set, non_members_set)
    result["dataset"] = name
    results.append(result)

privacy_df = pd.DataFrame(results)
privacy_df.to_csv(config.RESULTS / "privacy_df.csv", index=False)
print(privacy_df)


