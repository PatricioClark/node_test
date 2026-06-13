import os
import torch
import torch.nn as nn
import numpy as np
import lightning as pl

import matplotlib.pyplot as plt

from node_mod import NODE, rk4_step
from node_data import ODEDataset
from torch.utils.data import DataLoader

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
    dydt = torch.zeros_like(y)
    dydt[:, 0] = y[:, 1]  # velocity
    dydt[:, 1] = -k/m * y[:, 0]  # acceleration (Hooke's law)
    return dydt

# Instantiate NODE model
rhs = MLP(2)
tau = 0.1
dt  = 0.02
latest_file = max([f'ckpt/{f}' for f in os.listdir('ckpt')], key=os.path.getmtime)
neural_ode = NODE.load_from_checkpoint(latest_file, rhs=rhs, tau=tau, dt=dt)

# Test model
yy = np.random.randn(2).astype(np.float32)
yt = torch.tensor([yy], dtype=torch.float32, device=neural_ode.device)
yp = torch.tensor([yy], dtype=torch.float32, device=neural_ode.device)
tf = 10.0
y_true = neural_ode.integrate(yt, tf, alt_rhs=harmonic_oscillator)
y_pred = neural_ode.integrate(yt, tf)

y_true = np.array(y_true)[:, 0, 0]    
y_pred = np.array(y_pred)[:, 0, 0]

plt.figure()
plt.title('test')
plt.plot(y_true, label='true')
plt.plot(y_pred, label='pred')
plt.legend()

plt.figure()
ep, loss = np.loadtxt('loss_train.csv', unpack=True, delimiter=',')
plt.semilogy(ep, loss, label='train')
ep, val = np.loadtxt('loss_valid.csv', unpack=True, delimiter=',')
plt.semilogy(ep, val, label='val')
plt.legend()

plt.show()

# TODO:
# - calculate derivatives wrt input with autograd
# - check mixed NODE model (node for one coordinate, parameters for the other)
