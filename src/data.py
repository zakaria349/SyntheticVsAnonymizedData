import pandas as pd

from src import config

def load_releases():
    """Return a dict mapping release name to its training DataFrame."""
    releases = {"original": pd.read_csv(config.TRAIN_CSV)}
    for k in config.K_VALUES:
        releases[f"kanon_k{k}"] = pd.read_csv(config.DATA_RELEASES / f"kanon_k{k}.csv")
    releases["vae_synth"] = pd.read_csv(config.DATA_RELEASES / "vae_synth.csv")
    releases["naive_synth"] = pd.read_csv(config.DATA_RELEASES / "naive_synth.csv")
    return releases
