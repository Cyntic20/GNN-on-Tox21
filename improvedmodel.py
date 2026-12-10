"""Step 6: the improved model — batch norm and mean+max pooling."""
import torch
from torch.nn import BatchNorm1d, Linear, ReLU, Sequential
from torch_geometric.nn import MessagePassing, global_max_pool, global_mean_pool


class MPNNLayer(MessagePassing):
    """One round of atoms sending messages to their bonded neighbours."""

    def __init__(self, node_dim_in, edge_dim, node_dim_out):
        super().__init__(aggr="add")                     # add up incoming messages
        self.message_mlp = Sequential(
            Linear(node_dim_in + edge_dim, node_dim_out), ReLU(),
            Linear(node_dim_out, node_dim_out),
        )
        self.update_mlp = Sequential(
            Linear(node_dim_in + node_dim_out, node_dim_out), ReLU(),
        )

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_j, edge_attr):
        """x_j = the neighbour's features, edge_attr = the bond's features."""
        return self.message_mlp(torch.cat([x_j, edge_attr], dim=-1))

    def update(self, aggregated, x):
        """aggregated = the summed messages, x = the atom's own features."""
        return self.update_mlp(torch.cat([x, aggregated], dim=-1))


class MoleculeGNN(torch.nn.Module):
    """Three message-passing layers, then one prediction per molecule."""

    def __init__(self, node_dim=15, edge_dim=4, hidden=64):
        super().__init__()
        self.layer1 = MPNNLayer(node_dim, edge_dim, hidden)
        self.layer2 = MPNNLayer(hidden, edge_dim, hidden)
        self.layer3 = MPNNLayer(hidden, edge_dim, hidden)
        self.norm1, self.norm2, self.norm3 = BatchNorm1d(hidden), BatchNorm1d(hidden), BatchNorm1d(hidden)
        self.head = Sequential(Linear(2 * hidden, hidden), ReLU(), Linear(hidden, 1))

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        x = self.norm1(self.layer1(x, edge_index, edge_attr))
        x = self.norm2(self.layer2(x, edge_index, edge_attr))
        x = self.norm3(self.layer3(x, edge_index, edge_attr))
        molecule_vector = torch.cat([global_mean_pool(x, data.batch),
                                     global_max_pool(x, data.batch)], dim=-1)
        return self.head(molecule_vector)                   # one number per molecule


if __name__ == "__main__":
    from torch_geometric.loader import DataLoader
    from featurize import smiles_to_graph
    batch = next(iter(DataLoader([smiles_to_graph("CCO", 0.0),
                                  smiles_to_graph("c1ccccc1O", 1.0)], batch_size=2)))
    print(batch)
    print(MoleculeGNN()(batch))
