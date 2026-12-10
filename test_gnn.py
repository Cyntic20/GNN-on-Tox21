import torch
from torch_geometric.loader import DataLoader

from featurize import smiles_to_graph
from model import MoleculeGNN


def test_ethanol_graph():
    g = smiles_to_graph("CCO", 0.0)
    assert g.x.shape == (3, 15)                  
    assert g.edge_index.shape == (2, 4)          
    assert g.x[2][2] == 1.0                      


def test_broken_smiles_is_skipped():
    assert smiles_to_graph("not-a-molecule", 0.0) is None


def test_one_prediction_per_molecule():
    batch = next(iter(DataLoader([smiles_to_graph("CCO", 0.0),
                                  smiles_to_graph("c1ccccc1O", 1.0)], batch_size=2)))
    out = MoleculeGNN()(batch)
    assert out.shape == (2, 1)                   
