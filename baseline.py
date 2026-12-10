"""Step 5: the simple baseline the GNN must beat."""
import glob
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from featurize import load_dataset

graphs = load_dataset(glob.glob("data/*/raw/tox21.csv")[0], task="SR-MMP")

generator = torch.Generator().manual_seed(0)          # the same split as train.py
order = torch.randperm(len(graphs), generator=generator).tolist()
n_train, n_val = int(0.8 * len(order)), int(0.9 * len(order))

maker = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def to_fingerprint(smiles):
    return np.array(maker.GetFingerprint(Chem.MolFromSmiles(smiles)))

def block(indices):
    X = np.array([to_fingerprint(graphs[i].smiles) for i in indices])
    y = np.array([graphs[i].y.item() for i in indices])
    return X, y

X_train, y_train = block(order[:n_train])
X_test, y_test = block(order[n_val:])

forest = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                random_state=0, n_jobs=-1)
forest.fit(X_train, y_train)
scores = forest.predict_proba(X_test)[:, 1]

print(f"baseline test ROC-AUC {roc_auc_score(y_test, scores):.3f} | "
      f"test PR-AUC {average_precision_score(y_test, scores):.3f}")
