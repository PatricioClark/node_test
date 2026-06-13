import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

from node_mod import rk4_solver

# ------------------------------------------
# Dataset defintion and generating functions
# ------------------------------------------

class ODEDataset(Dataset):
    def __init__(self,
                 initial_conditions,
                 final_states):
        self.initial_conditions = initial_conditions
        self.final_states = final_states

    def __len__(self):
        return len(self.initial_conditions)

    def __getitem__(self, idx):
        return (self.initial_conditions[idx],
                self.final_states[idx])

def sample_true_dynamics(state_dim,
                         rhs,
                         tau,
                         num_int_times,
                         dt,
                         transient=0.0,
                         y0=None):
    # If no initial conditions are provided, sample from standard normal
    # Esto no anda
    if y0 is None:
        y0 = np.random.randn(state_dim)

    # Drop transient if needed
    if transient:
        y0 = rk4_solver(rhs, y0, transient, dt)

    # Generate data
    initial_conditions = []
    final_states = []
    for _ in range(num_int_times):
        y1 = rk4_solver(rhs, y0.reshape(1, -1), tau, dt)
        y1 = y1.squeeze()
        initial_conditions.append(y0)
        final_states.append(y1)

        y0 = y1.copy()

    initial_conditions = np.array(initial_conditions).astype(np.float32)
    final_states = np.array(final_states).astype(np.float32)
    dataset = ODEDataset(initial_conditions, final_states)
    return dataset

def generate_true_dynamics(state_dim,
                         rhs,
                         tau,
                         num_int_times,
                         dt,
                         transient=0.0,
                         y0=None):
    # Generate data
    initial_conditions = []
    final_states = []
    for _ in range(num_int_times):
        y0 = np.random.randn(state_dim)
        initial_conditions.append(y0)

        y1 = rk4_solver(rhs, y0.reshape(1, -1), tau, dt)
        y1 = y1.squeeze()
        final_states.append(y1)

    initial_conditions = np.array(initial_conditions).astype(np.float32)
    final_states = np.array(final_states).astype(np.float32)
    dataset = ODEDataset(initial_conditions, final_states)
    return dataset

def load_loaders(NODE,
                 true_rhs,
                 num_train_samples=100,
                 num_valid_samples=10,
                 transient=0.0,
                 y0=None):
    try:
        train_loader = torch.load('data/train_loader.pt')
        val_loader = torch.load('data/val_loader.pt')
    except FileNotFoundError:
        train_dataset = generate_true_dynamics(NODE.state_dim,
                                             true_rhs,
                                             NODE.tau,
                                             num_train_samples,
                                             NODE.dt,
                                             transient=transient,
                                             y0=y0)
        train_loader = DataLoader(train_dataset, batch_size=NODE.batch_size)
        torch.save(train_loader, 'data/train_loader.pt')

        val_dataset = generate_true_dynamics(NODE.state_dim,
                                           true_rhs,
                                           NODE.tau,
                                           num_valid_samples,
                                           NODE.dt,
                                           transient=transient,
                                           y0=y0)
        val_loader = DataLoader(val_dataset, batch_size=NODE.batch_size)
        torch.save(val_loader, 'data/val_loader.pt')

    return train_loader, val_loader
