import os
import sys
import numpy as np
import lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

# Make the shared engine at the repo root importable.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from node_mod import NODE, MyLogger
from node_data import ODEDataset

import config
from equations import MLP
from generate_data import generate_and_save


def load_dataset(name):
    data = np.load(os.path.join(config.DATA_DIR, f'{name}.npz'))
    return ODEDataset(data['initial_conditions'], data['final_states'])


# Generate the data on the first run.
if not os.path.exists(os.path.join(config.DATA_DIR, 'train.npz')):
    print('No data found, generating...')
    generate_and_save()

train_loader = DataLoader(load_dataset('train'), batch_size=config.BATCH_SIZE)
val_loader   = DataLoader(load_dataset('valid'), batch_size=config.BATCH_SIZE)

# Instantiate the NODE model.
rhs = MLP(config.STATE_DIM)
neural_ode = NODE(rhs, config.TAU, config.DT,
                  batch_size=config.BATCH_SIZE, lr=config.LR)

# Train, checkpointing every epoch and resuming from the latest checkpoint.
ckpt = ModelCheckpoint(dirpath=config.CKPT_DIR, every_n_epochs=1, filename='checkpoint')
trainer = pl.Trainer(accelerator="auto",
                     max_epochs=config.EPOCHS,
                     callbacks=[MyLogger(config.LOG_DIR), ckpt],
                     logger=False,
                     enable_progress_bar=True)

try:
    latest_file = max([os.path.join(config.CKPT_DIR, f)
                       for f in os.listdir(config.CKPT_DIR)],
                      key=os.path.getmtime)
except (FileNotFoundError, ValueError):
    latest_file = None

trainer.fit(neural_ode, train_loader, val_loader, ckpt_path=latest_file)
