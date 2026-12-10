# GNN on Tox21

A graph neural network that predicts whether a molecule is toxic, tested
against a much simpler method to see whether it was worth building.

## The idea

Tox21 is a public set of chemicals that real labs have already tested. This
project uses one of its assays, SR-MMP, which covers 5,804 molecules. About
16% of them are toxic.

To feed a molecule into a neural network it first has to become numbers. Here
it is treated as a graph: atoms are dots, bonds are lines between them. Each
atom starts with 15 numbers describing it, mostly which element it is. The
atoms then pass messages to whichever atoms they are bonded to, three times
over. After that an atom's numbers describe its surroundings rather than just
its element, which is what actually matters chemically. Finally all the atoms
are squashed into one set of numbers for the whole molecule, and the
prediction comes from that.

## Results

All on the test set, 581 molecules the model never saw during training:

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| GNN | 0.840 | 0.512 |
| GNN, improved | 0.888 | 0.650 |
| Fingerprints + random forest | **0.899** | **0.712** |

The older, simpler method wins. Toxicity often comes down to whether a
particular fragment is present, and a fingerprint is essentially a checklist
of fragments, so it gets that for free. The network has to work it out from
4,643 examples. With far more data a GNN would likely pull ahead, but at this
size it does not, and the baseline is what makes that visible.

Accuracy is not reported. A model that answers "not toxic" every time scores
0.843 on accuracy while catching none of the 91 toxic molecules, so the
number is worthless here.

## The files

| File | What it does |
|---|---|
| `featurize.py` | Turns a SMILES string into a graph |
| `model.py` | The message-passing layer and the basic model |
| `improvedmodel.py` | Same, plus batch norm and max pooling |
| `train.py` | Trains the basic model for 20 epochs |
| `improvedtrain.py` | Trains the improved one for 60 |
| `baseline.py` | The fingerprint comparison |
| `test_gnn.py` | Three tests |

## How to run it

```
conda activate biotech
pip install -r requirements.txt
python -c "from torch_geometric.datasets import MoleculeNet; MoleculeNet(root='data', name='Tox21')"
python -m pytest
python train.py
python improvedtrain.py
python baseline.py
```

The data is not in this repo because it is too large. The third line
downloads it.

## A few things worth knowing

Only 16% of the molecules are toxic, so left alone the model learns to answer
"safe" to everything. `pos_weight` in the loss handles that, making each
toxic molecule count 5.37 times as much.

The train/test split is seeded, so every model here is judged on exactly the
same molecules. Without that the comparison would mean nothing.

Training keeps whichever epoch scored best on the validation set rather than
the last one, which turned out to matter: the improved model peaked at epoch
44, and after that the training loss kept falling while the validation score
got worse. That is overfitting, and it is visible in the output.
