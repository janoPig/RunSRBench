#!/usr/bin/env bash
set -euo pipefail

# Create or update the local conda environment for SRBench and postprocessing notebooks.
if conda env list | awk '{print $1}' | grep -qx "srbench"; then
    conda env update -n srbench -f environment.yml --prune
else
    conda env create -f environment.yml
fi

eval "$(conda shell.bash hook)"
conda activate srbench
python --version
conda info --envs
