import pennylane as qml

from cgnn import IsoCGNN
from preprocessing import preprocess_smiles
from qgnn import IsoQGNN


def parameter_count(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def test_models_have_matched_capacity():
    assert parameter_count(IsoQGNN(n_nodes=9)) == 64
    assert parameter_count(IsoCGNN(n_nodes=9)) == 64


def test_models_return_two_logits():
    atoms, bonds = preprocess_smiles("CCO")

    assert tuple(IsoQGNN(n_nodes=9)(atoms, bonds).shape) == (1, 2)
    assert tuple(IsoCGNN(n_nodes=9)(atoms, bonds).shape) == (1, 2)


def test_qgnn_gate_count():
    atoms, bonds = preprocess_smiles("CCO")
    model = IsoQGNN(n_nodes=9)

    specs = qml.specs(model.qnode)(
        atoms,
        bonds,
        model.theta_atom,
        model.theta_bond,
        model.gnn_params,
    )

    assert specs["resources"].num_gates == 3 * 3 + 3 * 2

