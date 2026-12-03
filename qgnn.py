"""
molecule graph
    ↓
atom-type rotations
    ↓
bond-dependent entanglement
    ↓
node-update rotations
    ↓
per-qubit Z measurements
    ↓
LayerNorm
    ↓
linear classifier
    ↓
two output logits

1. Define the bond-type mapping
BOND_TYPES_DEFAULT = {
    1: 0,
    2: 1,
    3: 2,
    4: 3,
}
The values select the corresponding trainable bond parameter:

single bond   → theta_bond[..., 0]
double bond   → theta_bond[..., 1]
triple bond   → theta_bond[..., 2]
aromatic bond → theta_bond[..., 3]

2. Create the IsoQGNN class

The class should inherit from: torch.nn.Module
Its constructor should accept:
n_nodes = 9
qubits_per_node=QUBITS_PER_NODE = 1
n_layers=N_LAYERS = 1
n_classes=N_CLASSES = 2

Calculate: n_qubits = n_nodes * qubits_per_node = 9

3. Create the PennyLane device
Use the noiseless state-vector simulator: qml.device("default.qubit", wires=self.n_qubits)

4. Define the trainable parameters

Atom Parameters: Create one angle for each atom type and each qubti per atom:
theta_atom shape = [4, 1]
Initialize values uniformly between 0 and 2pi
This gives 4*1 = 4 Parameters

Bond Parameters: Create one parameter for each layer and bond type:
theta_bond shape = [n_layers, 4]
Initialize with small random vlaues: 
0,01 * torch.randn(...)
for the default one-layer model:
1 * 4 = 4 parameters 

Node-update Parameters: create two parameters per qubit per layer:
gnn_params shape = [n_layers, n_qubits, 2]
The two parameters represent:
RX angle
RY angle
Initialize them near zero: 
0.01 * torch.randn(...)
For default model:
1 * 9 * 2 = 18 parameters

5. Create the quantum circuit node
qml.QNode(
    self._circuit_impl,
    self.dev,
    interface="torch",
)
This circuit must receive the graph data and trainable tensors:
atoms
bonds
theta_atom
theta_bond
gnn_params

6. Implement atom encoding: Create a helper method such as:
_encode_atoms(atoms, theta_atom)

For each atom position: 
i) Check whether the atom is "PAD".
ii) if it is padding, apply on gate.
iii) otherwise find its indes in:
ATOM_TYPES = ["C", "N", "O", "F"]
iv) Apply an RY gate using the corresponding atom parameter.
For one qubit per atom, the operation is conceptually:
RY(theta_atom[atom_type_index, 0])
Padding qubits must remain unchanged during atom encoding.

7. Implement one quantum layer
Create a helper method such as:
_quantum_layer(atoms, bonds, theta_bond, gnn_params, layer_idx)
Each layer has two stages.

Stage A: bond interactions
For each bond tuple: (i, j, bond_type)
perform these operations:

Skip the bond if either endpoint is a padding atom.
Convert bond_type into a parameter index using BOND_TYPES_DEFAULT.
Read the corresponding theta_bond value.
Apply a controlled-Z gate between the two atom qubits.
Apply the same RZ angle to both endpoint qubits.
The order should be:
CZ(i, j)
RZ(theta, i)
RZ(theta, j)

Stage B: node-update rotations
For every non-padding atom:

Identify its qubit.
Read its two node-update parameters.
Apply RX.
Apply RY.
The order should be:
RX(gnn_params[layer_idx, qubit, 0])
RY(gnn_params[layer_idx, qubit, 1])

8. Implement the complete circuit
Create a method such as:

_circuit_impl(atoms, bonds, theta_atom, theta_bond, gnn_params)
The order must be:
1. Encode atoms with RY gates.
2. Repeat the quantum layer for each layer index.
3. Measure Pauli-Z on every qubit.
The measurements should be:
qml.expval(qml.PauliZ(qubit_index))
Return one expectation value per qubit.

For the default configuration, the circuit returns nine values:

[z_0, z_1, ..., z_8]


9. Add the classical output head
After the quantum measurements, create:
LayerNorm(9) -> 18 Parameters
Linear(9, 2). -> 20 Parameters

10. Implement
The forward method should accept:
forward(self, atoms, bonds)
It should:

Call the QNode.
Stack the returned expectation values into a tensor.
Convert them to floating-point values.
Add a batch dimension.
Apply LayerNorm.
Apply the linear classifier.
Return logits.
"""

import math 

import pennylane as qml
import torch 
import torch.nn as nn

from config import ATOM_TYPES, N_CLASSES, N_LAYERS, QUBITS_PER_NODE
from preprocessing import PADDING_ATOM


BOND_TYPES_DEFAULT = {
    1: 0,  # single
    2: 1,  # double
    3: 2,  # triple
    4: 3,  # aromatic
}


class IsoQGNN(nn.Module):
    def __init__(
            self, 
            n_nodes,
            qubits_per_node = QUBITS_PER_NODE,
            n_layers = N_LAYERS,
            n_classes = N_CLASSES,
    ):
        super().__init__()

        self.n_nodes = n_nodes
        self.qubits_per_node = qubits_per_node
        self.n_qubits = n_nodes * qubits_per_node
        self.n_layers = n_layers

        # Nine qubit noiseless simulator
        self.dev = qml.device(
            "default.qubit",
            wires = self.n_qubits,
        )

        # One angle for each atom type.
        self.theta_atom = nn.Parameter(
            torch.rand(
                len(ATOM_TYPES),
                qubits_per_node, 
            ) * 2 * math.pi
        )

        # One shared angle for every bond type and layer. 
        self.theta_bond = nn.Parameter(
            0.01 * torch.randn(
                n_layers, len(BOND_TYPES_DEFAULT),
                )
        )

        # Two trainable rotations per qubit and layer:
        # One RX agnle and one RY angle. 
        self.gnn_params = nn.Parameter(
            0.01 * torch.randn(
                n_layers, 
                self.n_qubits,
                2,
            )
        )

        # Classical output head
        self.layer_norm = nn.LayerNorm(self.n_qubits)
        self.classifier = nn.Linear(self.n_qubits, n_classes)

        # Create the quantum circuit
        self.qnode = qml.QNode(
            self._circuit,
            self.dev,
            interface = "torch",
        )

    def _encode_atoms(self, atoms, theta_atom):
        "Encode atom types with RY roataions."

        for node_idx, atom in enumerate(atoms):
            if atom == PADDING_ATOM:
                continue

            atom_index = ATOM_TYPES.index(atom)
            for qubit_idx in range(self.qubits_per_node):
                wire = (
                    node_idx * self.qubits_per_node + qubit_idx
                )

                qml.RY(
                    theta_atom[atom_index, qubit_idx],
                    wires = wire,
                )
    def _apply_quantum_layer(
            self, 
            atoms, 
            bonds,
            theta_bond,
            gnn_params,
            layer_idx,
    ):
        """Apply bond interactions and node-update rotations"""
        # Bond interactions 
        for atom_i, atom_j, bond_type in bonds:
            if atoms[atom_i] == PADDING_ATOM or atoms[atom_j]== PADDING_ATOM:
                continue

            bond_idx = BOND_TYPES_DEFAULT.get(
                bond_type,
                0,
            )

            theta = theta_bond[
                layer_idx,
                bond_idx,
            ]

            for qubit_idx in range(self.qubits_per_node):
                wire_i = (
                    atom_i * self.qubits_per_node + qubit_idx
                )

                wire_j = (
                    atom_j * self.qubits_per_node + qubit_idx
                )

                qml.CZ(
                    wires = [
                        wire_i,
                        wire_j,
                    ]
                )

                qml.RZ(theta, wires = wire_i)
                qml.RZ(theta, wires = wire_j)

        # Node-update rotations
        for node_idx, atom in enumerate(atoms):
            if atom == PADDING_ATOM:
                continue

            for qubit_idx in range(self.qubits_per_node):
                wire = (
                    node_idx * self.qubits_per_node + qubit_idx
                )

                rx_angle = gnn_params[
                    layer_idx, 
                    wire,
                    0,
                ]

                ry_angle = gnn_params[
                    layer_idx,
                    wire,
                    1,
                ]
                qml.RX(rx_angle, wires = wire)
                qml.RY(ry_angle, wires = wire)


    def _circuit(
            self, 
            atoms,
            bonds, 
            theta_atom,
            theta_bond,
            gnn_params,
    ):
        """Build the full topology- aligned quantum circuit"""

        # 1. Encode atom types
        self._encode_atoms(
            atoms, 
            theta_atom,
        )

        # 2. apply quantum layer
        for layer_idx in range(self.n_layers):
               self._apply_quantum_layer(
                   atoms,
                   bonds,
                   theta_bond,
                   gnn_params,
                   layer_idx,
               )

        # 3. Measure every qubit
        measurements = []

        for wire in range(self.n_qubits):
            measurements.append(
                qml.expval(qml.PauliZ(wire))
            )

        return measurements


    def forward(self, atoms, bonds):
        """Return wo class logits for one molecule."""

        quantum_output = self.qnode(
            atoms, 
            bonds,
            self.theta_atom,
            self.theta_bond,
            self.gnn_params,
        )

        graph_embedding = torch.stack(
            quantum_output
        ).float()

        graph_embedding = graph_embedding.unsqueeze(0)

        normalized_embedding = self.layer_norm(
            graph_embedding
        )

        logits = self.classifier(
            normalized_embedding
        )

        return logits
