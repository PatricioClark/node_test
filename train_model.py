import os
import torch
import torch.nn as nn
import numpy as np
import lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint

from node_mod import NODE, MyLogger
from node_data import load_loaders

# Define model
class MLP(nn.Module):
    def __init__(self, input_size):
        super(MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, input_size)
        )
        self.input_size = input_size

        self.scale = 1
        # self.scale = nn.Parameter(torch.tensor([1.0]))

    def forward(self, *args, **kwargs):
        y, t = args
        return self.net(y)*self.scale

def harmonic_oscillator(y, t):
    k = 1.0  # spring constant
    m = 1.0  # mass
    dydt = np.zeros_like(y)
    dydt[:, 0] = y[:, 1]  # velocity
    dydt[:, 1] = -k/m * y[:, 0]  # acceleration (Hooke's law)
    return dydt

# Instantiate NODE model
rhs = MLP(2)
tau = 0.1
dt  = 0.02
lr  = 1e-4
neural_ode = NODE(rhs, tau, dt, batch_size=10, lr=lr)

# Load loaders
train_loader, val_loader = load_loaders(neural_ode,
                                        harmonic_oscillator,
                                        num_train_samples=1000,
                                        num_valid_samples=50)

# Train model
ckpt = ModelCheckpoint(dirpath='ckpt', every_n_epochs=1, filename='checkpoint')
trainer = pl.Trainer(accelerator="auto",
                     max_epochs=242,
                     callbacks=[MyLogger(), ckpt],
                     logger=False,
                     enable_progress_bar=True)

try:
    latest_file = max([f'ckpt/{f}' for f in os.listdir('ckpt')], key=os.path.getmtime)
except ValueError:
    latest_file = None
trainer.fit(neural_ode,
            train_loader,
            val_loader,
            ckpt_path=latest_file)
