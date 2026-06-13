import os
import sys
import numpy as np

# Make the shared engine at the repo root importable.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from node_data import generate_true_dynamics

import config
from equations import harmonic_oscillator

# ------------------------------------------------------------------
# Generate (y0, y_final) training pairs from the true dynamics and
# save them as plain numpy arrays under the case's data directory.
# ------------------------------------------------------------------


def generate_and_save():
    os.makedirs(config.DATA_DIR, exist_ok=True)

    for name, num_samples in (('train', config.NUM_TRAIN),
                              ('valid', config.NUM_VALID)):
        dataset = generate_true_dynamics(config.STATE_DIM,
                                         harmonic_oscillator,
                                         config.TAU,
                                         num_samples,
                                         config.DT)
        path = os.path.join(config.DATA_DIR, f'{name}.npz')
        np.savez(path,
                 initial_conditions=dataset.initial_conditions,
                 final_states=dataset.final_states)
        print(f'Saved {num_samples} {name} samples to {path}')


if __name__ == '__main__':
    generate_and_save()
