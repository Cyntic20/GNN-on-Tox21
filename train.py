"""Steps 4 and 5: train with class weights, then measure properly."""
import glob
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.loader import DataLoader

from featurize import load_dataset
from model import MoleculeGNN

TASK = "SR-MMP"
EPOCHS = 20

torch.manual_seed(0)

csv_path = glob.glob("data/*/raw/tox21.csv")[0]
graphs = load_dataset(csv_path, task=TASK)
print(f"{len(graphs)} molecules with a {TASK} label")

# split 80 / 10 / 10
generator = torch.Generator().manual_seed(0)
order = torch.randperm(len(graphs), generator=generator).tolist()
n_train = int(0.8 * len(order))
n_val = int(0.9 * len(order))
train_set = [graphs[i] for i in order[:n_train]]
val_set = [graphs[i] for i in order[n_train:n_val]]
test_set = [graphs[i] for i in order[n_val:]]

train_loader = DataLoader(train_set, batch_size=64, shuffle=True)
val_loader = DataLoader(val_set, batch_size=256)
test_loader = DataLoader(test_set, batch_size=256)

positives = sum(g.y.item() for g in train_set)
negatives = len(train_set) - positives
pos_weight = torch.tensor([negatives / positives])
print(f"training set: {int(positives)} toxic, {int(negatives)} not; "
      f"pos_weight = {pos_weight.item():.2f}")


def evaluate(loader):
    model.eval()
    scores, labels = [], []
    with torch.no_grad():
        for batch in loader:
            scores.append(model(batch).squeeze(-1))
            labels.append(batch.y.squeeze(-1))
    scores = torch.cat(scores).numpy()
    labels = torch.cat(labels).numpy()
    return roc_auc_score(labels, scores), average_precision_score(labels, scores)


model = MoleculeGNN(node_dim=graphs[0].x.shape[1], edge_dim=graphs[0].edge_attr.shape[1])
optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_function = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

best_val, best_state = 0.0, None
for epoch in range(1, EPOCHS + 1):
    model.train()
    total = 0.0
    for batch in train_loader:
        optimiser.zero_grad()
        prediction = model(batch).squeeze(-1)
        loss = loss_function(prediction, batch.y.squeeze(-1))
        loss.backward()
        optimiser.step()
        total += loss.item() * batch.num_graphs
    val_roc, val_pr = evaluate(val_loader)
    print(f"epoch {epoch:2d} | train loss {total/len(train_set):.4f} | "
          f"val ROC-AUC {val_roc:.3f} | val PR-AUC {val_pr:.3f}", flush=True)
    if val_roc > best_val:
        best_val = val_roc
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
test_roc, test_pr = evaluate(test_loader)
print(f"\nGNN  test ROC-AUC {test_roc:.3f} | test PR-AUC {test_pr:.3f}")
