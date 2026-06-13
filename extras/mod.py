import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np

class NODE(nn.Module):
    def __init__(self):
        super(NODE, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, y):
        return self.net(y)

def harmonic_oscillator(y):
    k = 1.0  # spring constant
    m = 1.0  # mass
    dydt = torch.zeros_like(y)
    dydt[:, 0] = y[:, 1]  # velocity
    dydt[:, 1] = -k/m * y[:, 0]  # acceleration (Hooke's law)
    return dydt

def lorenz63(y):
    sigma = 10.0
    rho = 28.0
    beta = 8.0 / 3.0
    dydt = torch.zeros_like(y)
    dydt[:, 0] = sigma * (y[:, 1] - y[:, 0])
    dydt[:, 1] = y[:, 0] * (rho - y[:, 2]) - y[:, 1]
    dydt[:, 2] = y[:, 0] * y[:, 1] - beta * y[:, 2]
    return dydt

def rk4_step(f, y, t, dt):
    k1 = f(y)
    k2 = f(y + 0.5 * dt * k1)
    k3 = f(y + 0.5 * dt * k2)
    k4 = f(y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

def rk4_solver(f, y0, t1, dt):
    t = 0.0
    y = y0
    while t < t1[0]:
        y = rk4_step(f, y, t, dt)
        t += dt
    return y

class ODEDataset(Dataset):
    def __init__(self,
                 initial_conditions,
                 final_times,
                 true_dynamics_batch):
        self.initial_conditions = initial_conditions
        self.final_times = final_times
        self.true_dynamics_batch = true_dynamics_batch

    def __len__(self):
        return len(self.initial_conditions)

    def __getitem__(self, idx):
        return (self.initial_conditions[idx],
                self.final_times[idx],
                self.true_dynamics_batch[idx])

def generate_true_dynamics(rhs, initial_conditions, final_times, dt):
    true_dynamics = []
    for y0, t1 in zip(initial_conditions, final_times):
        y = y0.clone().detach()
        y = y.reshape(1, -1)
        t = 0.0
        while t < t1:
            y = rk4_step(rhs, y, t, dt)
            t += dt
        true_dynamics.append(y[0,:])
    return np.array(true_dynamics)

def sample_attractor(rhs, batch_size, num_int_times, dt):
    # generate batch_size random initial conditions
    y0 = np.random.randn(batch_size, 3)

    # drop transient
    transient = 10
    y0 = rk4_solver(rhs, y0, transient, dt)

    # generate data
    initial_conditions = [y0]
    final_times = []
    evolutions = []
    for _ in range(num_int_times):
        tt = np.random.uniform(0, 4)
        tt = np.repeat(tt, batch_size)
        y1 = rk4_solver(rhs, y0, dt, dt)
        evolutions.append(y1)
        final_times.append(tt)

        y0 = y1.copy()
        initial_conditions.append(y0)
    return np.array(initial_conditions), np.array(final_times), np.array(evolutions)


def loss_fn(neural_ode, y0, t1, dt, y_true):
    y_pred = rk4_solver(neural_ode, y0, t1, dt)
    return nn.MSELoss()(y_pred, y_true)
