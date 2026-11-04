
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GINEConv, global_mean_pool
from torch_geometric.loader import DataLoader


# PART 1: Define the GNN architecture

class PermeabilityGNN(nn.Module):

    def __init__(self, node_dim=8, edge_dim=4, hidden=64):
        super().__init__()

        # Convert atom features into hidden representations
        self.atom_embedding = nn.Linear(node_dim, hidden)

        # Three message-passing layers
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

        # Predict permeability from molecular representation
        self.regressor = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, data):

        x = self.atom_embedding(data.x)

        # Message passing
        for conv in self.convs:
            x = conv(
                x,
                data.edge_index,
                data.edge_attr
            )
            x = F.relu(x)

        # Combine atom features into a molecular representation
        x = global_mean_pool(x, data.batch)

        # Predict PAMPA permeability
        return self.regressor(x).view(-1)


# PART 2: Test the model

if __name__ == "__main__":

    print("Starting GNN test...")

    from cycpep_ml.gnn.graph_data import smiles_to_graph

    smiles = (
        "CC1NC(=O)C(C)NC(=O)C(C)NC(=O)"
        "C(C)NC(=O)C(C)NC(=O)C(C)NC1=O"
    )

    graph = smiles_to_graph(smiles)

    print("Molecular graph loaded!")

    loader = DataLoader([graph], batch_size=1)
    batch = next(iter(loader))

    model = PermeabilityGNN(
        node_dim=graph.x.shape[1],
        edge_dim=graph.edge_attr.shape[1]
    )

    print("Model initialized!")

    model.eval()

    with torch.no_grad():
        prediction = model(batch)

    print("\nGNN model created successfully!")
    print("Atom features:", graph.x.shape)
    print("Bond features:", graph.edge_attr.shape)
    print("Prediction shape:", prediction.shape)
    print("Example output:", prediction.item())
