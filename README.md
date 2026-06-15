# Test Assignment

My solutions to the three test tasks. I kept them in one repository with a
single shared conda environment so it's easy to set up once and run everything.

- `1-counting-islands` - counting islands on a grid (algorithms)
- `2-regression-tabular` - regression on tabular data (ML)
- `3-mnist-classifier` - MNIST classifier (OOP)

Each folder has its own README with the problem, what I did, and how to run it.

## Environment

Everything runs in one conda environment (`commit-assignments`, Python 3.11),
described in `environment.yml`:

    conda env create -f environment.yml
    conda activate commit-assignments

## Quick start

    conda activate commit-assignments

    # 1 - counting islands
    cd 1-counting-islands
    python islands.py data/case1.txt
    pytest

    # 2 - tabular regression (put train.csv / hidden_test.csv in data/ first)
    cd 2-regression-tabular
    python train.py
    python predict.py

    # 3 - MNIST classifier
    cd 3-mnist-classifier
    pytest
