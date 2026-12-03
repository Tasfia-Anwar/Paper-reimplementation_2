"""
This trainer will work with both IsoQGNN and IsoCGNN
Both models have the same interface: model(atoms, bonds)
and the same parameter names: theta_atom, theta_bond, gnn_params
1. Constructor : QTrainer(model, dataloader, criterion, optimizer)
The trainer receives:
the model;
the training data;
the loss function;
the optimizer.
For the paper, the loss will be: torch.nn.CrossEntropyLoss()
and the optimizer will be: torch.optim.Adam(
    model.parameters(),
    lr=0.01,
)

2. Training Model: self.model.train()
This tells PyTorch that the model is being trained.

3. Forward pass: logits = self.model(atoms, bonds)
The model receives the molecular graph and returns: [1, 2]
The two values are the logits for the two classes.

4. Create the target label
target = torch.tensor(
    [label],
    dtype=torch.long,
)
CrossEntropyLoss requires integer class labels:
class 0 → 0
class 1 → 1

5. Compute the loss: loss = self.criterion(logits, target)
The loss measures how different the model’s prediction is from the true class.

6. Backpropagation: loss.backward()
This calculates gradients for:
model.theta_atom
model.theta_bond
model.gnn_params
and also for the LayerNorm and classifier parameters.

7. Record gradient norms
The trainer records the sizes of the gradients for the three main parameter groups:
theta_atom
theta_bond
gnn_params
These values are later used for the paper’s gradient-stability analysis.

8. Update parameters
self.optimizer.step()
self.optimizer.zero_grad()
The Adam optimizer updates all trainable parameters.

The gradients are then cleared before processing the next molecule.

9. Evaluation
During evaluation:

self.model.eval() and @torch.no_grad()
prevents gradient calculation.

The trainer calculates:

loss;
accuracy;
F1 score;
ROC-AUC.

10. ROC-AUC probability
For ROC-AUC, use the probability of class 1:
probability = F.softmax(logits, dim=1)[:, 1].item()
Do not use the predicted class for ROC-AUC. AUC requires continuous scores or probabilities.


"""

import torch
import torch.nn.functional as F

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
)


class QTrainer:
    def __init__(
        self,
        model,
        dataloader,
        criterion,
        optimizer,
    ):
        self.model = model
        self.dataloader = dataloader
        self.criterion = criterion
        self.optimizer = optimizer

        self.grad_atom_acc = 0.0
        self.grad_bond_acc = 0.0
        self.grad_gnn_acc = 0.0
        self.num_batches = 0

    def train_epoch(self):
        self.model.train()

        self.grad_atom_acc = 0.0
        self.grad_bond_acc = 0.0
        self.grad_gnn_acc = 0.0
        self.num_batches = 0

        total_loss = 0.0

        self.optimizer.zero_grad()

        for batch in self.dataloader:
            atoms = batch["atoms"]
            bonds = batch["bonds"]
            label = batch["label"]

            # Forward pass.
            logits = self.model(atoms, bonds)

            # CrossEntropyLoss expects integer class labels.
            target = torch.tensor(
                [label],
                dtype=torch.long,
                device=logits.device,
            )

            loss = self.criterion(logits, target)

            # Compute gradients.
            loss.backward()

            total_loss += loss.item()

            # Record gradient sizes before optimizer updates.
            self.grad_atom_acc += self.gradient_norm(
                self.model.theta_atom
            )

            self.grad_bond_acc += self.gradient_norm(
                self.model.theta_bond
            )

            self.grad_gnn_acc += self.gradient_norm(
                self.model.gnn_params
            )

            # Update model parameters.
            self.optimizer.step()
            self.optimizer.zero_grad()

            self.num_batches += 1

        average_loss = total_loss / len(self.dataloader)

        return average_loss

    @torch.no_grad()
    def evaluate(self, dataloader=None, dataset_name="Validation"):
        self.model.eval()

        if dataloader is None:
            dataloader = self.dataloader

        true_labels = []
        predicted_labels = []
        predicted_probabilities = []

        total_loss = 0.0

        for batch in dataloader:
            atoms = batch["atoms"]
            bonds = batch["bonds"]
            label = batch["label"]

            logits = self.model(atoms, bonds)

            target = torch.tensor(
                [label],
                dtype=torch.long,
                device=logits.device,
            )

            loss = self.criterion(logits, target)
            total_loss += loss.item()

            # Select the class with the largest logit.
            prediction = torch.argmax(
                logits,
                dim=1,
            ).item()

            # Probability of class 1 for ROC-AUC.
            probability = F.softmax(
                logits,
                dim=1,
            )[:, 1].item()

            true_labels.append(label)
            predicted_labels.append(prediction)
            predicted_probabilities.append(probability)

        average_loss = total_loss / len(dataloader)

        accuracy = accuracy_score(
            true_labels,
            predicted_labels,
        )

        f1 = f1_score(
            true_labels,
            predicted_labels,
            zero_division=0,
        )

        try:
            auc = roc_auc_score(
                true_labels,
                predicted_probabilities,
            )
        except ValueError:
            auc = 0.5

        print(
            f"{dataset_name} | "
            f"Loss: {average_loss:.4f} | "
            f"Accuracy: {accuracy:.3f} | "
            f"F1: {f1:.3f} | "
            f"AUC: {auc:.3f}"
        )

        return average_loss, accuracy, f1, auc

    def gradient_norm(self, parameter):
        if parameter.grad is None:
            return 0.0

        return torch.norm(
            parameter.grad.detach()
        ).item()