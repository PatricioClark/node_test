import numpy as np
import torch
import torch.nn as nn

# ------------------------------------------------------------------
# Case equations: the true right-hand side (ground-truth dynamics)
# and the model right-hand side (the network the NODE learns).
# ------------------------------------------------------------------


def harmonic_oscillator(y, t):
    """True RHS of an undamped harmonic oscillator (spring constant k=1, mass m=1).

    Expects a batch of states with shape (batch, 2) whose columns are
    (position, velocity). Backend-agnostic: works for numpy arrays (used
    during data generation) and torch tensors (used during rollout in eval).
    """
    pos, vel = y[:, 0], y[:, 1]
    if isinstance(y, torch.Tensor):
        return torch.stack([vel, -pos], dim=1)
    return np.stack([vel, -pos], axis=1)


class MLP(nn.Module):
    """Neural-network RHS the NODE trains to reproduce the true dynamics."""
    def __init__(self, input_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, input_size),
        )
        self.input_size = input_size
        self.scale = 1

    def forward(self, *args, **kwargs):
        y, t = args
        return self.net(y) * self.scale
