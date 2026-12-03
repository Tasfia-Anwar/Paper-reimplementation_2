"""
cgnn.py implements the classical counterpart of Iso-QGNN. 
Its purpose is to use the same molecular graph and the same number of parameters, 
while replacing quantum operations with classical operations.

atoms and bonds
      ↓
atom states
      ↓
bond messages
      ↓
node updates
      ↓
LayerNorm
      ↓
linear classifier
      ↓
two output logits

** For node update parameter- each node and layer has tow trainable values: scale and shift
** For LayerNorm: 9 scale values + 9 bias values = 18 parameters
** For Classifier : 9 * 2 weights + 2 biases = 20 parameters


"""

import math

import torch
import torch.nn as nn

from config import ATOM_TYPES, N_CLASSES, N_LAYERS
from preprocessing import PADDING_ATOM
from qgnn import BOND_TYPES_DEFAULT


class IsoCGNN(nn.Module):
    def __init__(
        self,
        n_nodes,
        n_layers=N_LAYERS,
        n_classes=N_CLASSES,
    ):
        super().__init__()

        self.n_nodes = n_nodes
        self.n_layers = n_layers

        # One scalar for each atom type.
        self.theta_atom = nn.Parameter(
            torch.rand(len(ATOM_TYPES)) * 2 * math.pi
        )

        # One shared scalar for each bond type and layer.
        self.theta_bond = nn.Parameter(
            0.01
            * torch.randn(
                n_layers,
                len(BOND_TYPES_DEFAULT),
            )
        )

        # Scale and shift for every node and layer.
        self.gnn_params = nn.Parameter(
            0.01
            * torch.randn(
                n_layers,
                n_nodes,
                2,
            )
        )

        # Same output head as Iso-QGNN.
        self.layer_norm = nn.LayerNorm(n_nodes)
        self.classifier = nn.Linear(n_nodes, n_classes)

    def forward(self, atoms, bonds):
        device = self.theta_atom.device

        # Convert every atom into one scalar state.
        node_states = []

        # Real atoms receive a trainable atom-type value.
        # Padding atoms receive zero.

        for atom in atoms:
            if atom == PADDING_ATOM:
                value = torch.zeros(
                    (),
                    device=device,
                )
            else:
                atom_index = ATOM_TYPES.index(atom)
                value = torch.cos(
                    self.theta_atom[atom_index]
                )

            node_states.append(value)

        # The resulting list is converted into a tensor:
        # Its shape is [9]
        node_states = torch.stack(node_states)

        # Apply the graph layers.
        for layer_index in range(self.n_layers):
            # Create empty message values
            # There is one message accumulator for each node.
            # For 9 nodes: messages = [0, 0, 0, 0, 0, 0, 0, 0, 0]
            messages = [
                torch.zeros(
                    (),
                    device=device,
                )
                for _ in range(self.n_nodes)
            ]

            # Send symmetric messages along bonds. Process every molecular bond
            for atom_i, atom_j, bond_type in bonds:
                if atoms[atom_i] == PADDING_ATOM:
                    continue

                if atoms[atom_j] == PADDING_ATOM:
                    continue

                # The bond code is converted into the trainable parameter index:
                # 1 → 0
                # 2 → 1
                # 3 → 2
                # 4 → 3
                bond_index = BOND_TYPES_DEFAULT.get(
                    bond_type,
                    0,
                )

                # Then retrieve the weight: All bonds with the same type share this weight.
                bond_weight = self.theta_bond[
                    layer_index,
                    bond_index,
                ]

                # Send symmetric messages: The molecular graph is therefore treated as undirected.
                messages[atom_i] = (
                    messages[atom_i]
                    + bond_weight * node_states[atom_j]
                )

                messages[atom_j] = (
                    messages[atom_j]
                    + bond_weight * node_states[atom_i]
                )

            messages = torch.stack(messages)

            # Add messages to the current node states.
            node_states = node_states + messages
            # its original atom state + information received from neighboring atoms
            # This is the classical equivalent of the topology-dependent quantum interaction stage.

            # Apply a learnable scale and shift.
            scale = self.gnn_params[
                layer_index,
                :,
                0,
            ]

            shift = self.gnn_params[
                layer_index,
                :,
                1,
            ]

            # update every nodes

            node_states = torch.tanh(
                scale * node_states + shift
            )

        # Add the batch dimension.
        graph_embedding = node_states.unsqueeze(0)

        # Produce two class logits.
        normalized_embedding = self.layer_norm(
            graph_embedding
        )

        logits = self.classifier(
            normalized_embedding
        )

        return logits