# node_test

A small playground for learning **Neural ODEs / UDEs**: train a neural network to be the
right-hand side of an ODE (`dy/dt = f(y)`) and fit it against data from a known system.

Each experiment is a self-contained **case** under `cases/`. A shared engine
(`node_mod.py`, `node_data.py`) at the repo root provides the NODE model, RK4 integrator,
dataset, and data generators. Currently available cases:

- `cases/harmonic_oscillator` — undamped harmonic oscillator (`k = m = 1`).

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Running a case

Run the three steps from the repo root (replacing `harmonic_oscillator` with any case name).
Outputs land inside the case folder, so cases never interfere with each other.

```bash
# 1. Generate training data  -> cases/<name>/data/{train,valid}.npz
.venv/bin/python cases/harmonic_oscillator/generate_data.py

# 2. Train                    -> cases/<name>/ckpt/  and  loss_{train,valid}.csv
.venv/bin/python cases/harmonic_oscillator/train_model.py

# 3. Evaluate (plots true vs learned trajectory + loss curves)
.venv/bin/python cases/harmonic_oscillator/eval_model.py
```

Notes:
- Step 1 is optional — `train_model.py` auto-generates the data on first run if it is missing.
- Training resumes from the latest checkpoint in `cases/<name>/ckpt/` automatically.
- Tune a case by editing `cases/<name>/config.py` (epochs, learning rate, `tau`, `dt`, sample counts).

## Adding a new case

Copy `cases/harmonic_oscillator/` to `cases/<new_name>/`, then edit `equations.py`
(true and model RHS) and `config.py` (parameters). See `CLAUDE.md` for the conventions.
