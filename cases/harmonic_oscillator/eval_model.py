import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt

# Make the shared engine at the repo root importable.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from node_mod import NODE

import config
from equations import MLP, harmonic_oscillator

# Load the latest checkpoint.
latest_file = max([os.path.join(config.CKPT_DIR, f)
                   for f in os.listdir(config.CKPT_DIR)],
                  key=os.path.getmtime)
rhs = MLP(config.STATE_DIM)
neural_ode = NODE.load_from_checkpoint(latest_file, rhs=rhs,
                                       tau=config.TAU, dt=config.DT)

# Roll out the true and learned dynamics from the same initial condition.
yy = np.random.randn(config.STATE_DIM).astype(np.float32)
y0 = torch.tensor([yy], dtype=torch.float32, device=neural_ode.device)
tf = 10.0
y_true = neural_ode.integrate(y0, tf, alt_rhs=harmonic_oscillator)
y_pred = neural_ode.integrate(y0, tf)

y_true = np.array(y_true)[:, 0, 0]
y_pred = np.array(y_pred)[:, 0, 0]

plt.figure()
plt.title('trajectory')
plt.plot(y_true, label='true')
plt.plot(y_pred, label='pred')
plt.legend()

plt.figure()
ep, loss = np.loadtxt(os.path.join(config.LOG_DIR, 'loss_train.csv'),
                      unpack=True, delimiter=',')
plt.semilogy(ep, loss, label='train')
ep, val = np.loadtxt(os.path.join(config.LOG_DIR, 'loss_valid.csv'),
                     unpack=True, delimiter=',')
plt.semilogy(ep, val, label='val')
plt.legend()

plt.show()
