import os

# ------------------------------------------------------------------
# Case configuration: shared parameters and output paths.
# Imported by generate_data.py, train_model.py and eval_model.py so
# there is a single source of truth per case.
# ------------------------------------------------------------------

# Output locations, kept inside the case directory so cases never
# collide and scripts can be run from any working directory.
CASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(CASE_DIR, 'data')
CKPT_DIR = os.path.join(CASE_DIR, 'ckpt')
LOG_DIR  = CASE_DIR  # loss_train.csv / loss_valid.csv land here

# System dimension (position, velocity)
STATE_DIM = 2

# Integration / NODE parameters
TAU = 0.1    # horizon integrated for each (y0, y_final) training pair
DT  = 0.02   # RK4 step size

# Training hyperparameters
LR         = 1e-4
EPOCHS     = 242
BATCH_SIZE = 10
NUM_TRAIN  = 1000
NUM_VALID  = 50
