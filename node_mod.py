import os
import torch
import torch.nn as nn
import lightning as pl

# ------------------
# Define NODE module
# ------------------

def rk4_step(f, y, t, dt):
    k1 = f(y, t)
    k2 = f(y + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = f(y + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = f(y + dt * k3, t + dt)
    return y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

def rk4_solver(f, y0, tf, dt):
    t = 0.0
    y = y0
    while t < tf:
        y = rk4_step(f, y, t, dt)
        t += dt
    return y

def loss_fn(neural_ode, y0, tf, dt, y_true):
    ''' Assumes final time is the same for all samples '''
    y_pred = rk4_solver(neural_ode, y0, tf, dt)
    return nn.MSELoss()(y_pred, y_true)

class NODE(pl.LightningModule):
    def __init__(self, rhs, tau, dt, batch_size=10, lr=1e-4):
        super().__init__()
        self.state_dim = rhs.input_size
        self.rhs = rhs
        self.tau = tau
        self.dt  = dt
        self.lr = lr
        self.batch_size = batch_size

        self.save_hyperparameters(ignore=['rhs'])

    def forward(self, *args, **kwargs):
        x, t = args
        return self.rhs(x, t)

    def training_step(self, *args, **kwargs):
        batch, batch_idx = args
        y0, y_true = batch
        loss = loss_fn(self, y0, self.tau, self.dt, y_true)
        self.log('train_loss', loss)
        return loss

    def validation_step(self, *args, **kwargs):
        batch, batch_idx = args
        y0, y_true = batch
        loss = loss_fn(self, y0, self.tau, self.dt, y_true)
        self.log('valid_loss', loss)
        return loss

    def integrate(self, yy, tf, t0=0.0, alt_rhs=None):
        ''' Integrates NODE ''' 
        rhs = self
        if alt_rhs is not None:
            rhs = alt_rhs
        tt = t0
        with torch.no_grad():
            yt = [yy.cpu().detach().numpy()]
            while tt<tf:
                yy = rk4_step(rhs, yy, tt, self.dt)
                tt = tt + self.dt
                yt.append(yy.cpu().detach().numpy())
        return yt

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

# --------------------------------
# Logging and validation functions
# --------------------------------

class MyLogger(pl.Callback):
    def __init__(self, log_dir='.'):
        super().__init__()
        self.log_dir = log_dir

    def on_train_epoch_end(self, trainer, pl_module):
        # Custom logging logic
        train_loss = trainer.callback_metrics["train_loss"]
        with open(os.path.join(self.log_dir, 'loss_train.csv'), 'a') as f:
            f.write(f'{trainer.current_epoch}, {train_loss.item()}\n')

        val_loss = trainer.callback_metrics["valid_loss"]
        with open(os.path.join(self.log_dir, 'loss_valid.csv'), 'a') as f:
            f.write(f'{trainer.current_epoch}, {val_loss.item()}\n')

