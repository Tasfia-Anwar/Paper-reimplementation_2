
"""
This version:

Downloads QM9.
Samples and filters 1,500 molecules.
Creates train-only median labels.
Uses identical splits for both models.
Trains Iso-QGNN and Iso-CGNN for ten trials.
Trains for 200 epochs.
Saves final metrics and epoch curves.


Step 9 is complete when:

Both architectures train from the same script.
Both use identical molecule splits.
Both use the same train-only median threshold.
Both use the same initialization seed per trial.
Training runs for 200 epochs in the final protocol.
Metrics are recorded per epoch.
Final-epoch metrics are aggregated across ten trials.
Learned bond parameters and confusion matrices are saved.

"""

import io
import random

import numpy as np
import pandas as pd
import requests
import torch

from rdkit import Chem
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, Subset

from cgnn import IsoCGNN
from config import ATOM_TYPES, LEARNING_RATE, N_MAX
from dataset import MoleculeDataset
from preprocessing import preprocess_smiles
from q_trainer import QTrainer
from qgnn import IsoQGNN


# ---------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------

# QM9 source used by the reference implementation.
QM9_URL = (
    "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/qm9.csv"
)

# The two classification tasks from the paper.
PROPERTIES = ["gap", "mu"]

# The paper uses ten random trials.
N_TRIALS = 10

# The quantum model needs the full 200-epoch budget.
N_EPOCHS = 200

# The reference implementation trains one molecule at a time.
BATCH_SIZE = 1

# The main comparison contains both architectures.
MODELS = {
    "quantum": IsoQGNN,
    "classical": IsoCGNN,
}


# ---------------------------------------------------------
# Reproducibility helpers
# ---------------------------------------------------------

def set_all_seeds(seed):
    """
    Reset every random-number generator used by the experiment.

    This is called before creating each model so that the quantum
    and classical models use the same initialization seed.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


# ---------------------------------------------------------
# Load the raw QM9 table
# ---------------------------------------------------------

print("Downloading QM9 dataset...")

response = requests.get(QM9_URL)
response.raise_for_status()

RAW_DF = pd.read_csv(
    io.StringIO(response.content.decode("utf-8"))
)

print(f"Raw QM9 rows: {len(RAW_DF)}")


# ---------------------------------------------------------
# Prepare the molecular sample
# ---------------------------------------------------------

def get_dataset(target_column, sample_size=1500, seed=42):
    """
    Sample and filter QM9 molecules.

    This function returns continuous target values.
    Binary labels are created later using the training median.
    """

    # Sample the same fixed-size table used by the paper.
    sampled_df = RAW_DF.sample(
        n=sample_size,
        random_state=seed,
    ).reset_index(drop=True)

    valid_smiles = []
    target_values = []

    for smiles, target in zip(
        sampled_df["smiles"],
        sampled_df[target_column],
    ):
        # Parse the SMILES with RDKit.
        molecule = Chem.MolFromSmiles(smiles)

        # Skip invalid SMILES.
        if molecule is None:
            continue

        # Extract heavy-atom symbols.
        atom_symbols = [
            atom.GetSymbol()
            for atom in molecule.GetAtoms()
        ]

        # Skip molecules larger than the nine-node register.
        if len(atom_symbols) > N_MAX:
            continue

        # Skip molecules containing unsupported atom types.
        if not all(
            atom in ATOM_TYPES
            for atom in atom_symbols
        ):
            continue

        valid_smiles.append(smiles)
        target_values.append(float(target))

    return valid_smiles, np.array(target_values)


# ---------------------------------------------------------
# Create one DataLoader for a subset
# ---------------------------------------------------------

def make_loader(dataset, indices, shuffle):
    """
    Create a batch-size-one DataLoader.

    The custom collate function returns the single dictionary
    directly instead of converting graph lists into tensors.
    """

    subset = Subset(dataset, indices)

    loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=lambda batch: batch[0],
    )

    return loader


# ---------------------------------------------------------
# Store experiment results
# ---------------------------------------------------------

all_summary_rows = []
all_curve_rows = []
all_confusion_rows = []
all_bond_rows = []


# ---------------------------------------------------------
# Main experiment
# ---------------------------------------------------------

for property_name in PROPERTIES:
    print()
    print("=" * 60)
    print(f"PROPERTY: {property_name}")
    print("=" * 60)

    # Get the same filtered molecules for all trials.
    smiles_list, target_values = get_dataset(
        target_column=property_name,
        sample_size=1500,
        seed=42,
    )

    n_molecules = len(smiles_list)

    print(f"Filtered molecules: {n_molecules}")

    # Determine split sizes.
    train_size = int(0.8 * n_molecules)
    validation_size = int(0.1 * n_molecules)
    test_size = (
        n_molecules
        - train_size
        - validation_size
    )

    # Store results separately for each model.
    model_results = {
        model_name: {
            "final_auc": [],
            "final_accuracy": [],
            "final_f1": [],
            "confusion_matrices": [],
            "loss_curves": [],
            "auc_curves": [],
            "accuracy_curves": [],
            "gradient_atom_curves": [],
            "gradient_bond_curves": [],
            "gradient_gnn_curves": [],
            "bond_parameters": [],
            "parameter_count": None,
        }
        for model_name in MODELS
    }

    # -----------------------------------------------------
    # Repeat the experiment over ten trials
    # -----------------------------------------------------

    for trial in range(N_TRIALS):
        print()
        print(
            f"Trial {trial + 1}/{N_TRIALS}"
        )

        # Create one deterministic split.
        split_generator = torch.Generator()
        split_generator.manual_seed(42 + trial)

        random_order = torch.randperm(
            n_molecules,
            generator=split_generator,
        ).tolist()

        train_indices = random_order[:train_size]

        validation_indices = random_order[
            train_size:train_size + validation_size
        ]

        test_indices = random_order[
            train_size + validation_size:
        ]

        # -------------------------------------------------
        # Create labels using only training targets
        # -------------------------------------------------

        train_median = float(
            np.median(
                target_values[train_indices]
            )
        )

        labels = [
            1.0 if value > train_median else 0.0
            for value in target_values
        ]

        # Create one dataset shared by both models.
        dataset = MoleculeDataset(
            smiles_list=smiles_list,
            labels=labels,
            preprocess_fn=preprocess_smiles,
        )

        # Create identical data loaders for both architectures.
        train_loader = make_loader(
            dataset,
            train_indices,
            shuffle=True,
        )

        validation_loader = make_loader(
            dataset,
            validation_indices,
            shuffle=False,
        )

        test_loader = make_loader(
            dataset,
            test_indices,
            shuffle=False,
        )

        # -------------------------------------------------
        # Train each model on the same split
        # -------------------------------------------------

        for model_name, ModelClass in MODELS.items():
            print()
            print(f"Training {model_name} model")

            # Both models use the same initialization seed.
            set_all_seeds(42 + trial)

            # Create the model.
            model = ModelClass(
                n_nodes=N_MAX
            )

            # Count trainable parameters.
            parameter_count = sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            )

            if model_results[model_name]["parameter_count"] is None:
                model_results[model_name][
                    "parameter_count"
                ] = parameter_count

            print(
                f"Trainable parameters: {parameter_count}"
            )

            # The paper uses Adam with learning rate 0.01.
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=LEARNING_RATE,
            )

            # Binary classification uses cross-entropy.
            criterion = torch.nn.CrossEntropyLoss()

            # Use the same trainer for both models.
            trainer = QTrainer(
                model=model,
                dataloader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
            )

            # Store the current trial's epoch history.
            trial_loss_curve = []
            trial_test_loss_curve = []
            trial_auc_curve = []
            trial_accuracy_curve = []
            trial_gradient_atom_curve = []
            trial_gradient_bond_curve = []
            trial_gradient_gnn_curve = []

            # -------------------------------------------------
            # Train for 200 epochs
            # -------------------------------------------------

            for epoch in range(N_EPOCHS):
                train_loss = trainer.train_epoch()

                # The main experiment reports test values at every
                # epoch, but uses the final epoch for the headline result.
                test_loss, test_accuracy, test_f1, test_auc = (
                    trainer.evaluate(
                        dataloader=test_loader,
                        dataset_name="Test",
                    )
                )

                # Store normal metrics.
                trial_loss_curve.append(train_loss)
                trial_test_loss_curve.append(test_loss)
                trial_auc_curve.append(test_auc)
                trial_accuracy_curve.append(test_accuracy)

                # Store average gradient norms.
                if trainer.num_batches > 0:
                    gradient_atom = (
                        trainer.grad_atom_acc
                        / trainer.num_batches
                    )

                    gradient_bond = (
                        trainer.grad_bond_acc
                        / trainer.num_batches
                    )

                    gradient_gnn = (
                        trainer.grad_gnn_acc
                        / trainer.num_batches
                    )
                else:
                    gradient_atom = 0.0
                    gradient_bond = 0.0
                    gradient_gnn = 0.0

                trial_gradient_atom_curve.append(
                    gradient_atom
                )

                trial_gradient_bond_curve.append(
                    gradient_bond
                )

                trial_gradient_gnn_curve.append(
                    gradient_gnn
                )

            # -------------------------------------------------
            # Store final-epoch metrics
            # -------------------------------------------------

            final_auc = trial_auc_curve[-1]
            final_accuracy = trial_accuracy_curve[-1]

            # Re-evaluate once to obtain final F1 and predictions.
            model.eval()

            true_labels = []
            predicted_labels = []

            with torch.no_grad():
                for batch in test_loader:
                    logits = model(
                        batch["atoms"],
                        batch["bonds"],
                    )

                    prediction = torch.argmax(
                        logits,
                        dim=1,
                    ).item()

                    true_labels.append(
                        batch["label"]
                    )

                    predicted_labels.append(
                        prediction
                    )

            final_confusion_matrix = confusion_matrix(
                true_labels,
                predicted_labels,
            )

            # Calculate final F1 manually through sklearn.
            final_f1 = f1_score(
                true_labels,
                predicted_labels,
                zero_division=0,
            )

            # Save final metrics.
            model_results[model_name][
                "final_auc"
            ].append(final_auc)

            model_results[model_name][
                "final_accuracy"
            ].append(final_accuracy)

            model_results[model_name][
                "final_f1"
            ].append(final_f1)

            model_results[model_name][
                "confusion_matrices"
            ].append(final_confusion_matrix)

            # Save curves.
            model_results[model_name][
                "loss_curves"
            ].append(trial_loss_curve)

            model_results[model_name].setdefault(
                "test_loss_curves", []
            ).append(trial_test_loss_curve)

            model_results[model_name][
                "auc_curves"
            ].append(trial_auc_curve)

            model_results[model_name][
                "accuracy_curves"
            ].append(trial_accuracy_curve)

            model_results[model_name][
                "gradient_atom_curves"
            ].append(trial_gradient_atom_curve)

            model_results[model_name][
                "gradient_bond_curves"
            ].append(trial_gradient_bond_curve)

            model_results[model_name][
                "gradient_gnn_curves"
            ].append(trial_gradient_gnn_curve)

            # Store final learned bond parameters.
            with torch.no_grad():
                bond_values = (
                    model.theta_bond
                    .mean(dim=0)
                    .cpu()
                    .numpy()
                )

            model_results[model_name][
                "bond_parameters"
            ].append(bond_values)

            print(
                f"Final AUC: {final_auc:.3f} | "
                f"Final accuracy: {final_accuracy:.3f}"
            )

    # ---------------------------------------------------------
    # Aggregate all trials for this property
    # ---------------------------------------------------------

    for model_name in MODELS:
        results = model_results[model_name]

        summed_cm = np.sum(
            results["confusion_matrices"],
            axis=0,
        )

        for true_label in range(2):
            for predicted_label in range(2):
                all_confusion_rows.append(
                    {
                        "Model": model_name,
                        "Property": property_name,
                        "True_Label": true_label,
                        "Predicted_Label": predicted_label,
                        "Count": int(
                            summed_cm[true_label, predicted_label]
                        ),
                    }
                )

        bond_array = np.array(results["bond_parameters"])
        bond_mean = np.mean(bond_array, axis=0)
        bond_std = np.std(bond_array, axis=0)

        for bond_name, mean_value, std_value in zip(
            ["single", "double", "triple", "aromatic"],
            bond_mean,
            bond_std,
        ):
            all_bond_rows.append(
                {
                    "Model": model_name,
                    "Property": property_name,
                    "Bond_Type": bond_name,
                    "Mean": mean_value,
                    "Std": std_value,
                }
            )

        final_auc_values = np.array(
            results["final_auc"]
        )

        final_accuracy_values = np.array(
            results["final_accuracy"]
        )

        final_f1_values = np.array(
            results["final_f1"]
        )

        # Add one summary row for this model and property.
        all_summary_rows.append(
            {
                "Model": model_name,
                "Property": property_name,
                "Parameters": results["parameter_count"],
                "Final_AUC_Mean": np.mean(
                    final_auc_values
                ),
                "Final_AUC_Std": np.std(
                    final_auc_values
                ),
                "Final_Accuracy_Mean": np.mean(
                    final_accuracy_values
                ),
                "Final_Accuracy_Std": np.std(
                    final_accuracy_values
                ),
                "Final_F1_Mean": np.mean(
                    final_f1_values
                ),
                "Final_F1_Std": np.std(
                    final_f1_values
                ),
            }
        )

        # Average every epoch across trials.
        mean_auc_curve = np.mean(
            results["auc_curves"],
            axis=0,
        )

        mean_accuracy_curve = np.mean(
            results["accuracy_curves"],
            axis=0,
        )

        mean_loss_curve = np.mean(
            results["loss_curves"],
            axis=0,
        )

        mean_gradient_atom_curve = np.mean(
            results["gradient_atom_curves"],
            axis=0,
        )

        mean_gradient_bond_curve = np.mean(
            results["gradient_bond_curves"],
            axis=0,
        )

        mean_gradient_gnn_curve = np.mean(
            results["gradient_gnn_curves"],
            axis=0,
        )

        # Save one row for every epoch.
        for epoch in range(N_EPOCHS):
            all_curve_rows.append(
                {
                    "Model": model_name,
                    "Property": property_name,
                    "Epoch": epoch + 1,
                    "Mean_AUC": mean_auc_curve[epoch],
                    "Mean_Accuracy": mean_accuracy_curve[epoch],
                    "Mean_Train_Loss": mean_loss_curve[epoch],
                    "Mean_Gradient_Atom": mean_gradient_atom_curve[
                        epoch
                    ],
                    "Mean_Gradient_Bond": mean_gradient_bond_curve[
                        epoch
                    ],
                    "Mean_Gradient_GNN": mean_gradient_gnn_curve[
                        epoch
                    ],
                }
            )

        # Print the final aggregate result.
        print()
        print(
            f"{model_name} | {property_name}"
        )
        print(
            f"AUC: "
            f"{np.mean(final_auc_values):.3f} "
            f"+/- "
            f"{np.std(final_auc_values):.3f}"
        )
        print(
            f"Accuracy: "
            f"{np.mean(final_accuracy_values):.3f} "
            f"+/- "
            f"{np.std(final_accuracy_values):.3f}"
        )


# ---------------------------------------------------------
# Save numerical experiment results
# ---------------------------------------------------------

summary_df = pd.DataFrame(
    all_summary_rows
)

summary_df.to_csv(
    "experiment_summary_metrics.csv",
    index=False,
)

curves_df = pd.DataFrame(
    all_curve_rows
)

curves_df.to_csv(
    "experiment_full_curves.csv",
    index=False,
)

pd.DataFrame(all_confusion_rows).to_csv(
    "experiment_confusion_matrices.csv",
    index=False,
)

pd.DataFrame(all_bond_rows).to_csv(
    "final_bond_parameters.csv",
    index=False,
)

print()
print("Saved experiment_summary_metrics.csv")
print("Saved experiment_full_curves.csv")
print("Saved experiment_confusion_matrices.csv")
print("Saved final_bond_parameters.csv")
