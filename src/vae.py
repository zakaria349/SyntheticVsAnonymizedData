"""Variational autoencoder for tabular data.

Rows are encoded as [numeric columns | one-hot blocks]. The decoder outputs one
value per numeric column and one set of logits per categorical column.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TabularVAE(nn.Module):
    def __init__(self, n_numeric, cat_sizes, latent_dim=8, hidden_dim=128):
        super().__init__()
        self.n_numeric = n_numeric
        self.cat_sizes = list(cat_sizes)
        self.latent_dim = latent_dim
        input_dim = n_numeric + sum(self.cat_sizes)

        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.to_mu = nn.Linear(hidden_dim, latent_dim)
        self.to_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim)
        )

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.to_mu(h), self.to_logvar(h)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decoder(z), mu, logvar

    def loss(self, x, beta=1.0):
        """Reconstruction (MSE for numeric, cross-entropy per categorical column) + beta * KL."""
        out, mu, logvar = self(x)
        recon = F.mse_loss(out[:, :self.n_numeric], x[:, :self.n_numeric], reduction="sum")
        start = self.n_numeric
        for size in self.cat_sizes:
            target = x[:, start:start + size].argmax(dim=1)
            recon = recon + F.cross_entropy(out[:, start:start + size], target, reduction="sum")
            start += size
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return (recon + beta * kl) / len(x)

    @torch.no_grad()
    def sample(self, n):
        """Generate n rows: numeric values and one sampled category index per categorical column."""
        out = self.decoder(torch.randn(n, self.latent_dim, device=next(self.parameters()).device))
        categories, start = [], self.n_numeric
        for size in self.cat_sizes:
            probs = F.softmax(out[:, start:start + size], dim=1)
            categories.append(torch.multinomial(probs, 1).squeeze(1))
            start += size
        return out[:, :self.n_numeric].cpu().numpy(), torch.stack(categories, dim=1).cpu().numpy()