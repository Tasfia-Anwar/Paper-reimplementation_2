import pytest

from config import N_MAX
from preprocessing import PADDING_ATOM, preprocess_smiles

# Test hydrogens are implicit
def test_hydrogens_are_implicit():
    atoms, bonds = preprocess_smiles("CCO")

    real_atoms = [
        atom for atom in atoms if atom!= PADDING_ATOM
    ]

    assert real_atoms == ["C", "C", "O"]


# Test padding 
def test_atoms_are_padded():
    atoms, bonds = preprocess_smiles("CCO")

    assert len(atoms) == N_MAX
    assert atoms.count(PADDING_ATOM) == N_MAX - 3

# Test single bonds
def test_single_bonds():
    atoms, bonds = preprocess_smiles("CCO")
    assert bonds == [
        (0, 1, 1), 
        (1, 2, 1,)
    ]

# Test double bonds
def test_double_bonds():
    atoms, bonds = preprocess_smiles("C=O")

    assert bonds == [
        (0, 1, 2),
    ]

# Test triple bonds
def test_triple_bonds():
    atoms, bonds = preprocess_smiles("C#N")

    assert bonds == [
        (0, 1, 3),
    ]

# Test aromatic bonds
def test_aromatic_bonds():
    atoms, bonds = preprocess_smiles("c1ccccc1")

    bond_types = {
        bond_type
        for _, _, bond_type in bonds
    }

    assert bond_types == {4}

# Test oversized molecules
def test_molecule_larger_than_nmax_is_rejected():
    with pytest.raises(Exception):
        preprocess_smiles("C" * (N_MAX + 1))

# Test invalid SMILES
def test_invalid_smiles_raises():
    with pytest.raises(ValueError):
        preprocess_smiles("not-a-molecule")