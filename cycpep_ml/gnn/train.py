
import copy
import random

import numpy as np
import torch
import torch.nn as nn

from torch_geometric.loader import DataLoader

from cycpep_ml.dataset import load_dataset, split_indices
from cycpep_ml.gnn.graph_data import smiles_to_graph
from cycpep_ml.gnn.model import PermeabilityGNN


# ---------------------------------------
# 1. Training settings
# ---------------------------------------

SEED = 42
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001
PATIENCE = 10

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")
print("Using device:", device, flush=True)


# ---------------------------------------
# 2. Load the dataset
# ---------------------------------------

print("Loading dataset...", flush=True)

df = load_dataset()

train_idx, val_idx, test_idx = split_indices(
    df,
    method="scaffold",
    seed=SEED
)

print("Training molecules:", len(train_idx))
print("Validation molecules:", len(val_idx))
print("Testing molecules:", len(test_idx))


# ---------------------------------------
# 3. Standardize PAMPA using training data
# ---------------------------------------

train_targets = df.iloc[train_idx]["y"].to_numpy()

target_mean = float(train_targets.mean())
target_std = float(train_targets.std())

if target_std == 0:
    raise ValueError("Training targets have zero variance.")

print("Training PAMPA mean:", round(target_mean, 4))
print("Training PAMPA std:", round(target_std, 4))


# ---------------------------------------
# 4. Convert molecules into graphs
# ---------------------------------------

print("Creating molecular graphs...", flush=True)

graphs = []

for i, row in enumerate(df.itertuples(index=False)):

    standardized_y = (
        float(row.y) - target_mean
    ) / target_std

    graph = smiles_to_graph(
        row.smiles,
        standardized_y
    )

    graphs.append(graph)

    if (i + 1) % 1000 == 0:
        print("Processed", i + 1, "molecules", flush=True)

train_graphs = [graphs[i] for i in train_idx]
val_graphs = [graphs[i] for i in val_idx]

print("All graphs prepared!", flush=True)


# ---------------------------------------
# 5. Create DataLoaders
# ---------------------------------------

train_loader = DataLoader(
    train_graphs,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_graphs,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ---------------------------------------
# 6. Initialize GNN
# ---------------------------------------

model = PermeabilityGNN(
    node_dim=graphs[0].x.shape[1],
    edge_dim=graphs[0].edge_attr.shape[1],
    hidden=64
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

criterion = nn.MSELoss()


# ---------------------------------------
# 7. Training function
# ---------------------------------------

def train_one_epoch():

    model.train()

    total_loss = 0
    total_samples = 0

    for batch in train_loader:

        batch = batch.to(device)

        optimizer.zero_grad()

        predictions = model(batch)
        targets = batch.y.view(-1)

        loss = criterion(predictions, targets)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )

        optimizer.step()

        n = targets.numel()

        total_loss += loss.item() * n
        total_samples += n

    return total_loss / total_samples


# ---------------------------------------
# 8. Validation function
# ---------------------------------------

def validate():

    model.eval()

    predictions_all = []
    targets_all = []

    with torch.no_grad():

        for batch in val_loader:

            batch = batch.to(device)

            predictions = model(batch)

            predictions_all.append(
                predictions.cpu().numpy()
            )

            targets_all.append(
                batch.y.view(-1).cpu().numpy()
            )

    predictions = np.concatenate(predictions_all)
    targets = np.concatenate(targets_all)

    # Convert results back to original PAMPA scale
    predictions = predictions * target_std + target_mean
    targets = targets * target_std + target_mean

    mae = np.mean(np.abs(predictions - targets))
    rmse = np.sqrt(np.mean((predictions - targets) ** 2))

    return float(mae), float(rmse)


# ---------------------------------------
# 9. Train with early stopping
# ---------------------------------------

best_val_mae = float("inf")
best_epoch = 0
best_weights = None
epochs_without_improvement = 0

print("\nStarting GNN training!", flush=True)

for epoch in range(1, EPOCHS + 1):

    train_loss = train_one_epoch()
    val_mae, val_rmse = validate()

    print(
        f"Epoch {epoch:03d} | "
        f"Train MSE: {train_loss:.4f} | "
        f"Val MAE: {val_mae:.4f} | "
        f"Val RMSE: {val_rmse:.4f}",
        flush=True
    )

    if not np.isfinite(val_mae):
        raise RuntimeError(
            "Validation MAE is not finite. "
            "Check features and training stability."
        )

    if val_mae < best_val_mae:

        best_val_mae = val_mae
        best_epoch = epoch
        best_weights = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered!")
        break


# ---------------------------------------
# 10. Restore best model
# ---------------------------------------

model.load_state_dict(best_weights)

final_mae, final_rmse = validate()

print("\nTraining completed!")
print("Best epoch:", best_epoch)
print("Best validation MAE:", round(final_mae, 4))
print("Best validation RMSE:", round(final_rmse, 4))
print("Test dataset remains untouched.")
