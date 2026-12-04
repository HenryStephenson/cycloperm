import torch
from torch import nn
from torch_geometric.nn import global_add_pool, global_mean_pool


class PermeabilityDMPNN(nn.Module):
    def __init__(self, node_dim=26, edge_dim=11, hidden=64, depth=3):
        super().__init__()
        self.depth = depth
        self.bond_input = nn.Linear(node_dim + edge_dim, hidden)
        self.bond_update = nn.Linear(hidden, hidden, bias=False)
        self.atom_output = nn.Linear(node_dim + hidden, hidden)
        self.regressor = nn.Sequential(
            nn.Linear(2 * hidden, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, data):
        source, destination = data.edge_index
        # The graph builder places each directed bond next to its reverse.
        reverse = torch.arange(source.numel(), device=source.device) ^ 1

        bond_features = torch.cat((data.x[source], data.edge_attr), dim=1)
        initial = self.bond_input(bond_features)
        messages = initial.relu()

        for _ in range(self.depth - 1):
            incoming = messages.new_zeros((data.num_nodes, messages.size(1)))
            incoming.index_add_(0, destination, messages)
            without_reverse = incoming[source] - messages[reverse]
            messages = (initial + self.bond_update(without_reverse)).relu()

        incoming = messages.new_zeros((data.num_nodes, messages.size(1)))
        incoming.index_add_(0, destination, messages)
        atoms = self.atom_output(torch.cat((data.x, incoming), dim=1)).relu()

        pooled = torch.cat(
            (global_mean_pool(atoms, data.batch), global_add_pool(atoms, data.batch)),
            dim=1,
        )
        return self.regressor(pooled).flatten()


if __name__ == "__main__":
    from torch_geometric.data import Batch
    from cycpep_ml.gnn.graph_data import smiles_to_graph

    graph = smiles_to_graph("C1CCCCC1")
    batch = Batch.from_data_list([graph])
    model = PermeabilityDMPNN().eval()

    with torch.no_grad():
        print("Prediction shape:", model(batch).shape)