"""Fully connected ANN for pose -> joint-angle regression.

Normalisation statistics are stored as buffers so a saved model maps raw
features (SI units) to raw targets with no external scaler.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

ACTS = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU}


class IKNet(nn.Module):
    def __init__(self, n_in, n_out, hidden=(256, 256, 256, 256), activation="tanh",
                 x_mean=None, x_std=None, y_mean=None, y_std=None):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), ACTS[activation]()]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)
        self.register_buffer("x_mean", torch.as_tensor(x_mean if x_mean is not None else np.zeros(n_in), dtype=torch.float32))
        self.register_buffer("x_std", torch.as_tensor(x_std if x_std is not None else np.ones(n_in), dtype=torch.float32))
        self.register_buffer("y_mean", torch.as_tensor(y_mean if y_mean is not None else np.zeros(n_out), dtype=torch.float32))
        self.register_buffer("y_std", torch.as_tensor(y_std if y_std is not None else np.ones(n_out), dtype=torch.float32))
        self.arch = {"n_in": n_in, "n_out": n_out, "hidden": list(hidden), "activation": activation}

    def forward_normalized(self, xn):
        return self.net(xn)

    def forward(self, x):
        """Raw features -> raw targets."""
        return self.net((x - self.x_mean) / self.x_std) * self.y_std + self.y_mean

    @torch.no_grad()
    def predict(self, x_np):
        self.eval()
        return self(torch.as_tensor(x_np, dtype=torch.float32)).double().numpy()


def save_model(model, path, extra):
    torch.save({"arch": model.arch, "state_dict": model.state_dict(), **extra}, path)


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["arch"]
    m = IKNet(a["n_in"], a["n_out"], a["hidden"], a["activation"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


def n_params(model):
    return sum(p.numel() for p in model.parameters())
