"""
Goal of this file is to convert every valid SMILES string into 
atoms: fixed-length list of atom symbols
bonds: list of typed molecular connections
"""
from rdkit import Chem
from config import N_MAX

# 1. Define Preprocessing constant
PADDING_ATOM = "PAD"

# 2. Define the function interface
# preprocess_smiles(smiles, n_max = N_MAX)
# It returns atoms, bonds
# atoms: list[str]
# bonds: list[tuple[int, int, int]]- [begin_atom_index, end_atom_index, bond_type_code]
def preprocess_smiles(smiles, n_max = N_MAX):
    " Convert a SMILES string into padded atoms and typed bonds."

    # 3. Parse the SMILES with RDKit
    # Chem.MolFromSmiles(smiles)
    # preprocess_smilex("not-a-molecule") -> must raise a ValueError
    mol = Chem.MolFromSmiles(smiles)
    if mol is None: 
        raise ValueError(f"Invalid SMILES: {smiles}")

    
    # 4. Extract heavy atoms
    # Obtain atoms from mol.GetAtoms()
    # For each RDKit atom, record atom.GetSymbol()
    # From "CCO" we get ["C", "C", "O"]
    atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]

    # 5. Reject the molecules larger than the register
    if len(atoms)> n_max:
        raise Exception(
            f"Molecule has more than {n_max} heavy atoms: {smiles}"
        )

    # 6. Right-pad the atom list
    atoms += [PADDING_ATOM] * (n_max - len(atoms))

    
    # 7. Convert RDKit bond types 
    # Iterate through: mol.GetBonds()
    # For each bond, obtain: bond.GetBeginAtomIdx()
    # bond.GetEndAtomIdx()
    # bond.GetBondType()
    # 4 types of bond
    bonds = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bond_type = bond.GetBondType()

        if bond_type == Chem.rdchem.BondType.SINGLE:
            bond_code = 1
        elif bond_type == Chem.rdchem.BondType.DOUBLE:
            bond_code = 2
        elif bond_type == Chem.rdchem.BondType.TRIPLE:
            bond_code = 3
        elif bond_type == Chem.rdchem.BondType.AROMATIC:
            bond_code = 4
        else:
            bond_code = 1

        # 8. Preserve bond indices
        # Store each bond as (begin_atom_idx, end_atom_idx, bond_type_code)
        # 9. Handle padding and bonds correctly
        bonds.append((i, j, bond_code))
        # 10. Do not perform dataset filtering here

    return atoms, bonds



"""
Testing with 
python -c "from preprocessing import preprocess_smiles; print(preprocess_smiles('CCO'))"
For "CCO", the atom list should contain:
["C", "C", "O", "PAD", "PAD", "PAD", "PAD", "PAD", "PAD"]
and the bonds should be:
[(0, 1, 1), (1, 2, 1)]
"""









