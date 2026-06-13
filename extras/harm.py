import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt

from mod import (NODE,
                 loss_fn,
                 rk4_step,
                 ODEDataset,
                 generate_true_dynamics,
                 harmonic_oscillator)

def train_neural_ode(neural_ode, dataloader, num_epochs=1000, learning_rate=0.001):
    optimizer = optim.Adam(neural_ode.parameters(), lr=learning_rate)
    dt = 0.1

    for epoch in range(num_epochs):
        total_loss = 0
        for batch in dataloader:
            optimizer.zero_grad()
            y0, t1, y_true = [item.to(device) for item in batch]
            loss = loss_fn(neural_ode, y0, t1, dt, y_true)
            total_loss += loss.item()
            loss.backward()
            optimizer.step()

        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {total_loss / len(dataloader)}")

# Example usage
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

neural_ode = NODE().to(device)

# Generate 100 random initial conditions
batch_size = 10
num_int_times = 100
initial_positions = np.random.randn(num_int_times*batch_size, 2)  # 2D positions (x, v)

# Convert to PyTorch tensors
initial_conditions = torch.tensor(initial_positions, dtype=torch.float32)

# Define constant t0 and dt, and random final times
t0 = 0.0
dt = 0.1
final_times = np.random.uniform(0, 3, num_int_times)
final_times = np.repeat(final_times, batch_size)

# Generate true data for the batch
true_dynamics = generate_true_dynamics(harmonic_oscillator, initial_conditions, final_times, dt)

dataset = ODEDataset(
        initial_conditions,
        final_times, 
        true_dynamics)
dataloader = DataLoader(dataset, batch_size=batch_size)

# Train or load
# train_neural_ode(neural_ode, dataloader)
neural_ode.load_state_dict(torch.load("node.pth", weights_only=True))


# test one trayectory
yt = torch.tensor([[0.7, 0.3]], dtype=torch.float32).to(device)
yp = torch.tensor([[0.7, 0.3]], dtype=torch.float32).to(device)
t1 = torch.tensor([3.0], dtype=torch.float32).to(device)
dt = 0.1
y_true = []
y_pred = []
t = 0.0
while t<10.0:
    yt = rk4_step(neural_ode, yt, t, dt)
    yp = rk4_step(neural_ode, yp, t, dt)
    y_true.append(yt.detach().numpy()[0,:])
    y_pred.append(yp.detach().numpy()[0,:])
    t += dt

y_true = np.array(y_true)    
y_pred = np.array(y_pred)
plt.plot(y_true[:,0], label='true')
plt.plot(y_pred[:,0], label='pred')
plt.legend()
plt.show()
