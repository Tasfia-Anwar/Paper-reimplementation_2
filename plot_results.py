"""Create basic paper figures from completed experiment CSV files."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


MODEL_LABELS = {
    "quantum": "Iso-QGNN",
    "classical": "Iso-CGNN",
}


def plot_learning_curves(curves):
    """Plot trial-averaged AUC and training loss."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))

    for (model, property_name), group in curves.groupby(
        ["Model", "Property"]
    ):
        label = f"{MODEL_LABELS[model]} - {property_name}"
        axes[0].plot(group["Epoch"], group["Mean_AUC"], label=label)
        axes[1].plot(
            group["Epoch"],
            group["Mean_Train_Loss"],
            label=label,
        )

    axes[0].set_title("Mean test AUC")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("AUC")
    axes[0].axhline(0.5, color="gray", linestyle=":")
    axes[0].legend()

    axes[1].set_title("Mean training loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    figure.tight_layout()
    figure.savefig("experiment_learning_curves.png", dpi=300)
    plt.close(figure)


def plot_confusion_matrices(confusions):
    """Plot the summed test confusion matrices."""
    grouped = confusions.groupby(["Model", "Property"])
    figure, axes = plt.subplots(2, 2, figsize=(8, 8))

    for axis, ((model, property_name), group) in zip(
        axes.ravel(),
        grouped,
    ):
        matrix = (
            group.pivot(
                index="True_Label",
                columns="Predicted_Label",
                values="Count",
            )
            .reindex(index=[0, 1], columns=[0, 1])
            .fillna(0)
        )

        sns.heatmap(
            matrix,
            annot=True,
            fmt=".0f",
            cmap="Blues",
            cbar=False,
            ax=axis,
        )
        axis.set_title(f"{MODEL_LABELS[model]} - {property_name}")
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("True label")

    figure.tight_layout()
    figure.savefig("experiment_confusion_matrices.png", dpi=300)
    plt.close(figure)


def plot_bond_parameters(bonds):
    """Plot mean learned bond parameters with trial standard deviations."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))

    for axis, (property_name, group) in zip(
        axes,
        bonds.groupby("Property"),
    ):
        for model, model_group in group.groupby("Model"):
            axis.errorbar(
                model_group["Bond_Type"],
                model_group["Mean"],
                yerr=model_group["Std"],
                marker="o",
                capsize=3,
                label=MODEL_LABELS[model],
            )

        axis.set_title(property_name)
        axis.set_xlabel("Bond type")
        axis.set_ylabel("Learned parameter")
        axis.legend()

    figure.tight_layout()
    figure.savefig("final_bond_parameters.png", dpi=300)
    plt.close(figure)


def main():
    """Read numerical outputs and generate figures."""
    curves = pd.read_csv("experiment_full_curves.csv")
    confusions = pd.read_csv("experiment_confusion_matrices.csv")
    bonds = pd.read_csv("final_bond_parameters.csv")

    plot_learning_curves(curves)
    plot_confusion_matrices(confusions)
    plot_bond_parameters(bonds)

    print("Saved experiment_learning_curves.png")
    print("Saved experiment_confusion_matrices.png")
    print("Saved final_bond_parameters.png")


if __name__ == "__main__":
    main()
