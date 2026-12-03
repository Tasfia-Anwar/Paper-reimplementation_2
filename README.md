# Quantum and Classical Graph Neural Networks for Molecular Property Prediction

This repository reimplements a comparison of topology-aligned quantum and classical graph neural networks on the QM9 molecular dataset. The models, Iso-QGNN and Iso-CGNN, classify molecules by whether their HOMO–LUMO gap or dipole moment exceeds the median for that property in the training split.

## Experiments

- `run_experiments.py` trains both models on identical molecular splits across ten trials of 200 epochs each. It saves summary metrics, learning curves, confusion matrices, and learned bond parameters as CSV files.
- `run_trivial_baseline.py` evaluates a logistic regression baseline based on counts of carbon, nitrogen, oxygen, and fluorine atoms.
- `run_data_efficiency.py` compares model performance across different training set sizes.
- `plot_results.py` turns the main experiment CSV files into PNG figures.

The experiment scripts download QM9 when they run. The repository also includes CSV results and PNG figures from a previous run.

## Project files

- `qgnn.py` and `cgnn.py` implement the quantum and classical models.
- `preprocessing.py` and `dataset.py` prepare molecules for training.
- `config.py` defines shared model and dataset settings.
- `requirements.txt` and `requirements-dev.txt` list project and test dependencies.
