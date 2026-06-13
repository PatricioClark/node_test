#!/bin/bash

#SBATCH -J pt_test
#SBATCH -N 1
#SBATCH -o error.out
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-task 5
#SBATCH --gpus 1
#SBATCH -t 24:00:00

ml python
source /share/data1/clark/environments/torch/bin/activate
python3 -u train_model.py
