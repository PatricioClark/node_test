# CLAUDE.md

Small project for learning Neural ODEs / Universal Differential Equations (NODEs/UDEs):
a neural network is trained to be the right-hand side `f` of `dy/dt = f(y)`, fit against
data generated from a known ODE.

## Architecture

A case-agnostic **engine** at the repo root, and self-contained **cases** under `cases/`.

```
node_mod.py          # engine: NODE (LightningModule), RK4, loss_fn, MyLogger(log_dir)
node_data.py         # engine: ODEDataset, generate_true_dynamics, sample_true_dynamics
cases/<name>/
  config.py          # params + __file__-based output paths (DATA_DIR, CKPT_DIR, LOG_DIR)
  equations.py       # true RHS (ground truth) + model RHS (the NN the NODE learns)
  generate_data.py   # generate (y0, y_final) pairs, save as data/{train,valid}.npz
  train_model.py     # load npz -> ODEDataset -> DataLoader -> train, checkpoint
  eval_model.py      # load latest checkpoint, roll out true vs learned, plot
```

Keep case-specific logic (dynamics, network, params) in `cases/`. The root modules stay generic.

## Conventions when adding a case

- Copy an existing case folder; swap `equations.py` and `config.py`.
- The **true RHS must be backend-agnostic** — it runs on numpy arrays during data
  generation and on torch tensors during eval rollout. Branch on `isinstance(y, torch.Tensor)`.
- Case scripts are run as plain scripts, so the ones importing the engine prepend the repo
  root to `sys.path` (2-line bootstrap at the top).
- Outputs (`data/`, `ckpt/`, `loss_*.csv`) are written inside the case dir via `__file__`-based
  paths, so cases never collide and scripts can run from any working directory.
- Add the new case dir to `extraPaths` in `pyrightconfig.json` so Pyright resolves the sibling
  imports (`config`, `equations`, `generate_data`).

## Environment

Dependencies are in `requirements.txt`; develop against the local `.venv`:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Type-check a case with `.venv/bin/python -m pyright cases/<name>/*.py` (expect 0/0/0).

## Workflow notes

- The user handles their own git commits — make the changes, don't commit or offer to.
