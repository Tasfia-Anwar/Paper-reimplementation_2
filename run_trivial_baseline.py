"""Run the non-graph composition baseline from the paper."""

import io

import numpy as np
import pandas as pd
import requests
import torch

from rdkit import Chem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import random_split

from config import ATOM_TYPES, N_MAX


QM9_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/qm9.csv"
N_TRIALS = 10


def atom_counts(smiles):
    """Return C/N/O/F composition counts for one molecule."""
    molecule = Chem.MolFromSmiles(smiles)
    counts = np.zeros(len(ATOM_TYPES))

    for atom in molecule.GetAtoms():
        counts[ATOM_TYPES.index(atom.GetSymbol())] += 1

    return counts


def get_arrays(raw_df, target_column, sample_size=1500, seed=42):
    """Sample and filter molecules, returning composition and targets."""
    sampled = raw_df.sample(n=sample_size, random_state=seed).reset_index(drop=True)
    features = []
    values = []

    for smiles, value in zip(sampled["smiles"], sampled[target_column]):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            continue

        symbols = [atom.GetSymbol() for atom in molecule.GetAtoms()]
        if len(symbols) > N_MAX:
            continue
        if not all(symbol in ATOM_TYPES for symbol in symbols):
            continue

        features.append(atom_counts(smiles))
        values.append(float(value))

    return np.array(features), np.array(values)


def main():
    """Run the composition-only control for gap and dipole moment."""
    response = requests.get(QM9_URL)
    response.raise_for_status()
    raw_df = pd.read_csv(io.StringIO(response.content.decode("utf-8")))
    output_rows = []

    for property_name in ["gap", "mu"]:
        features, values = get_arrays(raw_df, property_name)
        n_molecules = len(values)
        auc_values = []
        accuracy_values = []

        for trial in range(N_TRIALS):
            generator = torch.Generator().manual_seed(42 + trial)
            train_size = int(0.8 * n_molecules)
            validation_size = int(0.1 * n_molecules)
            test_size = n_molecules - train_size - validation_size

            train_split, _, test_split = random_split(
                np.arange(n_molecules),
                [train_size, validation_size, test_size],
                generator=generator,
            )

            train_indices = np.array(train_split)
            test_indices = np.array(test_split)

            train_median = float(np.median(values[train_indices]))
            labels = (values > train_median).astype(float)

            model = LogisticRegression(max_iter=1000)
            model.fit(features[train_indices], labels[train_indices])

            scores = model.decision_function(features[test_indices])
            predictions = model.predict(features[test_indices])

            auc_values.append(roc_auc_score(labels[test_indices], scores))
            accuracy_values.append(
                accuracy_score(labels[test_indices], predictions)
            )

        output_rows.append({
            "Model": "logreg_composition",
            "Property": property_name,
            "Parameters": len(ATOM_TYPES) + 1,
            "Final_AUC_Mean": np.mean(auc_values),
            "Final_AUC_Std": np.std(auc_values),
            "Final_Acc_Mean": np.mean(accuracy_values),
            "Final_Acc_Std": np.std(accuracy_values),
        })

        print(
            f"{property_name}: AUC={np.mean(auc_values):.3f} +/- "
            f"{np.std(auc_values):.3f}"
        )

    pd.DataFrame(output_rows).to_csv(
        "trivial_baseline_metrics.csv",
        index=False,
    )


if __name__ == "__main__":
    main()

