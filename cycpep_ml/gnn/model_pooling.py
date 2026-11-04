
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import (
    GINEConv,
    global_mean_pool,
    global_add_pool
)


class PermeabilityGNNPooling(nn.Module):

    def __init__(
        self,
        node_dim=26,
        edge_dim=11,
        hidden=64,
        pooling="mean_sum"
    ):
        super().__init__()

        if pooling not in ("mean", "sum", "mean_sum"):
            raise ValueError("Unknown pooling method")

        self.pooling = pooling

        # Atom embedding
        self.atom_embedding = nn.Linear(
            node_dim, hidden
        )

        # Three GINE layers
        self.convs = nn.ModuleList()

        for _ in range(3):
            mlp = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden)
            )

            self.convs.append(
                GINEConv(mlp, edge_dim=edge_dim)
            )

        # Combined pooling doubles the dimensions
        pooled_dim = (
            hidden * 2
            if pooling == "mean_sum"
            else hidden
        )

        self.regressor = nn.Sequential(
            nn.Linear(pooled_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, data):

        x = self.atom_embedding(data.x)

        for conv in self.convs:
            x = conv(
                x,
                data.edge_index,
                data.edge_attr
            )
            x = F.relu(x)

        # Pool the atom representations
        if self.pooling == "mean":
            x = global_mean_pool(x, data.batch)

        elif self.pooling == "sum":
            x = global_add_pool(x, data.batch)

        else:
            mean_x = global_mean_pool(x, data.batch)
            sum_x = global_add_pool(x, data.batch)

            x = torch.cat(
                [mean_x, sum_x], dim=1
            )

        return self.regressor(x).view(-1)


# Test the new architecture
if __name__ == "__main__":

    from torch_geometric.loader import DataLoader
    from cycpep_ml.gnn.graph_data import smiles_to_graph

    smiles = (
        "CC1NC(=O)C(C)NC(=O)C(C)NC(=O)"
        "C(C)NC(=O)C(C)NC(=O)C(C)NC1=O"
    )

    graph = smiles_to_graph(smiles)
    batch = next(iter(DataLoader([graph], batch_size=1)))

    for method in ("mean", "sum", "mean_sum"):

        model = PermeabilityGNNPooling(
            node_dim=graph.x.shape[1],
            edge_dim=graph.edge_attr.shape[1],
            pooling=method
        )

        model.eval()

        with torch.no_grad():
            prediction = model(batch)

        print(
            method,
            "prediction shape:",
            prediction.shape
        )

        assert prediction.shape == (1,)

    print("All pooling tests passed!")
