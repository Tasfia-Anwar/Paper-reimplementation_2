"""
Implement the dataset wrapper.
This class connects
SMILES string -> preprocessing.py -> atoms and bonds -> label

1. Dataset inheritance
class MoleculeDataset(Dataset):
this makes the class compatible with PyTorch's DataLoader, Subset, and
random_split.

2. Constructor
def __init__(self, smiles_list, labels, preprocess_fn):
The preprocessing function is passed into the dataset instead of being rewritten
inside it.

3. Lazy Preprocessing: The SMILES is converted only when an item is requested
atoms, bonds = self.preprocess_fn(smiles)
This is called lazy preprocessing. The datset stores the original SMILES strings 
rather than storing all graph objects in memory.

4. Returned item
Each item must be a dictionary with exactly these keys:
{
    "atoms": atoms,
    "bonds": bonds,
    "label": label,
}

The training code will later use:
batch["atoms"]
batch["bonds"]
batch["label"]

In short
1. MoleculeDataset inherits from torch.utils.data.Dataset.
2. SMILES and labels must have equal lengths.
3. len(dataset) returns the number of molecules.
4. dataset[index] returns a dictionary.
5. Preprocessing happens through your preprocess_smiles function.
6. The returned dictionary contains atoms, bonds, and label.
7. Manual dataset tests work successfully.

"""

from torch.utils.data import Dataset

class MoleculeDataset(Dataset):
    """
    Dataset containing molecule SMILES string and labels.
    """

    def __init__(self, smiles_list, labels, preprocess_fn):
        if len(smiles_list) != len(labels):
            raise ValueError("SMILES and lables must have the same length")

        self.smiles = smiles_list
        self.labels = labels
        self.preprocess_fn = preprocess_fn


    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, index):
        smiles = self.smiles[index]
        label = self.labels[index]

        atoms, bonds = self.preprocess_fn(smiles)

        return {
            "atoms": atoms,
            "bonds": bonds,
            "label": label,
        }

    """
    Then run this from the project folder with .venv activated:
    python -c "from dataset import MoleculeDataset; from preprocessing import preprocess_smiles; d = MoleculeDataset(['CCO'], [1], preprocess_smiles); print(len(d)); print(d[0])"
    Expected output:
    1 and
    {
    "atoms": ["C", "C", "O", "PAD", "PAD", "PAD", "PAD", "PAD", "PAD"],
    "bonds": [(0, 1, 1), (1, 2, 1)],
    "label": }
    """