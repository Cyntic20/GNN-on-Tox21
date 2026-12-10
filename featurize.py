import pandas as pd
import torch
from rdkit import Chem, RDLogger
from torch_geometric.data import Data

RDLogger.DisableLog("rdApp.*")
ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "other"]
BOND_TYPES = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]

def one_hot(value,choices):
    index = choices.index(value) if value in choices else len(choices) - 1
    return [1.0 if i == index else 0.0 for i in range(len(choices))]

def atom_features(atom):
    return (one_hot(atom.GetSymbol(), ELEMENTS)
              + [atom.GetDegree() / 4.0,
                 atom.GetFormalCharge(),
                 atom.GetTotalNumHs() / 4.0,
                 float(atom.GetIsAromatic()),
                 float(atom.IsInRing())])

def bond_features(bond):
    return one_hot(bond.GetBondType(), BOND_TYPES)

def smiles_to_graph(smiles, label):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype = torch.float)
    pairs, feats = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        f = bond_features(bond)

        pairs += [[i,j] , [j,i]]
        feats += [f,f]
    if not pairs:    
        edge_index = torch.empty((2,0), dtype=torch.long)
        edge_attr = torch.empty((0,  len(BOND_TYPES)), dtype=torch.float)
    else:
        edge_index = torch.tensor(pairs, dtype=torch.long).t()
        edge_attr = torch.tensor(feats, dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=torch.tensor([[label]], dtype=torch.float), smiles=smiles)
def load_dataset(csv_path, task="SR-MMP"):
    table = pd.read_csv(csv_path)
    table = table[["smiles", task]].dropna()
    graphs = []
    for smiles, label in zip(table["smiles"], table[task]):
        g = smiles_to_graph(smiles, float(label))
        if g is not None:
            graphs.append(g)
    return graphs

if __name__ == "__main__":
   g = smiles_to_graph("CCO", 0.0)
   print("ethanol:", g)
   print(g.x)

