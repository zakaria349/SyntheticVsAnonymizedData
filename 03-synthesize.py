"""Train a VAE on the training data, generate a synthetic release, and build a
naive baseline that samples each column independently."""
import joblib
import numpy as np
import pandas as pd
import torch

from src import config
from src.transform import TabularTransformer
from src.vae import TabularVAE

config.make_dirs()
torch.manual_seed(config.SEED)
np.random.seed(config.SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Encode training data
train = pd.read_csv(config.TRAIN_CSV)
transformer = TabularTransformer().fit(train)
X = torch.tensor(transformer.transform(train))

# Model
model = TabularVAE(len(config.NUMERIC), transformer.cat_sizes,
                   latent_dim=config.LATENT_DIM, hidden_dim=config.HIDDEN_DIM).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

# Training
history = []
for epoch in range(config.EPOCHS):
    total = 0.0
    batches = torch.split(X[torch.randperm(len(X))], config.BATCH_SIZE)
    for batch in batches:
        loss = model.loss(batch.to(device), beta=config.BETA)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    history.append(total / len(batches))
    print(f"epoch {epoch + 1:>3}/{config.EPOCHS} | loss {history[-1]:.3f}")

torch.save(model.state_dict(), config.MODELS / "vae.pt")
joblib.dump(transformer, config.MODELS / "transformer.joblib")
pd.DataFrame({"epoch": range(1, config.EPOCHS + 1), "loss": history}).to_csv(
    config.RESULTS / "vae_training_loss.csv", index=False)

# VAE synthetic release
numeric, categories = model.sample(len(train))
vae_synth = transformer.inverse_transform(numeric, categories)
vae_synth.to_csv(config.DATA_RELEASES / "vae_synth.csv", index=False)

# Naive baseline: each column sampled independently from its real distribution
naive_synth = pd.DataFrame({
    col: train[col].sample(len(train), replace=True, random_state=config.SEED + i).to_numpy()
    for i, col in enumerate(train.columns)
})
naive_synth.to_csv(config.DATA_RELEASES / "naive_synth.csv", index=False)

# Sanity checks
for name, df in [("train", train), ("vae", vae_synth), ("naive", naive_synth)]:
    print(f"{name:>5}: share earning >50K = {df[config.TARGET].mean():.1%}")
print(vae_synth.head())