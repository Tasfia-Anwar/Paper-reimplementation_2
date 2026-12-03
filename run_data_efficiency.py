"""Run the training-set-size sweep from the paper."""

import io
import random

import numpy as np
import pandas as pd
import requests
import torch

from rdkit import Chem
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

from cgnn import IsoCGNN
from config import ATOM_TYPES, LEARNING_RATE, N_MAX
from dataset import MoleculeDataset
from preprocessing import preprocess_smiles
from q_trainer import QTrainer
from qgnn import IsoQGNN


QM9_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/qm9.csv"
PROPERTIES = ["gap", "mu"]
SIZES = [50, 100, 150, 200, 250, 300, 350, 400, 500, 600, 700,
         800, 900, 1000, 1100, 1200, 1300, 1400, 1500]
N_TRIALS = 5
N_EPOCHS = 40
BATCH_SIZE = 1
VAL_SIZE = 300

MODELS = {"quantum": IsoQGNN, "classical": IsoCGNN}


def set_all_seeds(seed):
    """Reset all random generators used by one model trial."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def get_full_dataset(raw_df, target_column, sample_pool=3000, seed=42):
    """Return the filtered 3,000-row efficiency pool."""
    sampled = raw_df.sample(n=sample_pool, random_state=seed).reset_index(drop=True)
    smiles_list = []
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

        smiles_list.append(smiles)
        values.append(float(value))

    return smiles_list, np.array(values)


def make_loader(dataset, indices, shuffle):
    """Create a batch-size-one loader that returns one graph dictionary."""
    return DataLoader(
        Subset(dataset, list(indices)),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=lambda batch: batch[0],
    )


def main():
    response = requests.get(QM9_URL)
    response.raise_for_status()
    raw_df = pd.read_csv(io.StringIO(response.content.decode("utf-8")))
    output_rows = []

    for property_name in PROPERTIES:
        smiles_list, values = get_full_dataset(raw_df, property_name)
        all_indices = list(range(len(smiles_list)))
        train_pool, test_indices = train_test_split(
            all_indices,
            test_size=500,
            random_state=42,
        )

        # The fixed test set is excluded from threshold computation.
        pool_median = float(np.median(values[train_pool]))
        labels = [1.0 if value > pool_median else 0.0 for value in values]
        dataset = MoleculeDataset(smiles_list, labels, preprocess_smiles)
        test_loader = make_loader(dataset, test_indices, shuffle=False)

        for train_size in SIZES:
            trial_values = {
                name: {"auc": [], "accuracy": []}
                for name in MODELS
            }

            for trial in range(N_TRIALS):
                subset_rng = np.random.RandomState(1000 * trial + train_size)
                train_indices = subset_rng.choice(
                    train_pool,
                    size=train_size,
                    replace=False,
                )

                remaining = np.setdiff1d(
                    np.array(train_pool), train_indices
                )
                validation_rng = np.random.RandomState(
                    7000 * trial + train_size
                )
                validation_indices = validation_rng.choice(
                    remaining,
                    size=min(VAL_SIZE, len(remaining)),
                    replace=False,
                )

                train_loader = make_loader(dataset, train_indices, shuffle=True)
                validation_loader = make_loader(
                    dataset,
                    validation_indices,
                    shuffle=False,
                )

                for model_name, ModelClass in MODELS.items():
                    set_all_seeds(42 + trial)
                    model = ModelClass(n_nodes=N_MAX)
                    optimizer = torch.optim.Adam(
                        model.parameters(),
                        lr=LEARNING_RATE,
                    )
                    trainer = QTrainer(
                        model,
                        train_loader,
                        torch.nn.CrossEntropyLoss(),
                        optimizer,
                    )

                    validation_auc_history = []
                    test_auc_history = []
                    test_accuracy_history = []

                    for _ in range(N_EPOCHS):
                        trainer.train_epoch()
                        _, _, _, validation_auc = trainer.evaluate(
                            validation_loader,
                            "Validation",
                        )
                        _, test_accuracy, _, test_auc = trainer.evaluate(
                            test_loader,
                            "Test",
                        )
                        validation_auc_history.append(validation_auc)
                        test_auc_history.append(test_auc)
                        test_accuracy_history.append(test_accuracy)

                    # Epoch selection uses validation AUC, never test AUC.
                    best_epoch = int(np.argmax(validation_auc_history))
                    trial_values[model_name]["auc"].append(
                        test_auc_history[best_epoch]
                    )
                    trial_values[model_name]["accuracy"].append(
                        test_accuracy_history[best_epoch]
                    )

            for model_name in MODELS:
                auc_values = trial_values[model_name]["auc"]
                accuracy_values = trial_values[model_name]["accuracy"]
                output_rows.append({
                    "Model": model_name,
                    "Property": property_name,
                    "Size": train_size,
                    "Mean_AUC": np.mean(auc_values),
                    "Std_AUC": np.std(auc_values),
                    "Mean_Acc": np.mean(accuracy_values),
                    "Std_Acc": np.std(accuracy_values),
                })

    pd.DataFrame(output_rows).to_csv(
        "data_efficiency_combined.csv",
        index=False,
    )


if __name__ == "__main__":
    main()

