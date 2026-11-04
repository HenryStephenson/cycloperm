
import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from cycpep_ml.dataset import load_dataset, split_indices
from cycpep_ml.gnn.graph_data import smiles_to_graph
from cycpep_ml.gnn.model import PermeabilityGNN


# -----------------------------------
# 1. Settings
# -----------------------------------

SEED = 42
EPOCHS = 50
BATCH_SIZE = 32
PATIENCE = 10
LEARNING_RATE = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")

print("Starting GNN v2 training")
print("Device:", device, flush=True)


# -----------------------------------
# 2. Load and split dataset
# -----------------------------------

df = load_dataset()

train_idx, val_idx, test_idx = split_indices(
    df,
    method="scaffold",
    seed=SEED
)

print("Training:", len(train_idx))
print("Validation:", len(val_idx))
print("Testing:", len(test_idx))


# -----------------------------------
# 3. Standardize targets
# -----------------------------------

train_y = df.iloc[train_idx]["y"].to_numpy()

target_mean = float(train_y.mean())
target_std = float(train_y.std())

if target_std == 0:
    raise ValueError("Target standard deviation is zero.")


# -----------------------------------
# 4. Generate updated graphs
# -----------------------------------

print("Generating GNN v2 graphs...", flush=True)

graphs = []

for i, row in enumerate(df.itertuples(index=False)):

    y_scaled = (
        float(row.y) - target_mean
    ) / target_std

    graph = smiles_to_graph(row.smiles, y_scaled)
    graphs.append(graph)

    if (i + 1) % 1000 == 0:
        print("Graphs created:", i + 1, flush=True)

assert graphs[0].x.shape[1] == 26
assert graphs[0].edge_attr.shape[1] == 11

train_graphs = [graphs[i] for i in train_idx]
val_graphs = [graphs[i] for i in val_idx]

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

print("Graph preparation complete!")


# -----------------------------------
# 5. Initialize GNN
# -----------------------------------

model = PermeabilityGNN(
    node_dim=26,
    edge_dim=11,
    hidden=64
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

criterion = nn.MSELoss()


# -----------------------------------
# 6. Train one epoch
# -----------------------------------

def train_epoch():
    model.train()

    total_loss = 0.0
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


# -----------------------------------
# 7. Validation
# -----------------------------------

def validate():
    model.eval()

    predictions = []
    targets = []

    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)

            pred = model(batch)

            predictions.extend(
                pred.cpu().numpy().tolist()
            )

            targets.extend(
                batch.y.view(-1).cpu().numpy().tolist()
            )

    predictions = (
        np.array(predictions) * target_std + target_mean
    )

    targets = (
        np.array(targets) * target_std + target_mean
    )

    mae = np.mean(np.abs(predictions - targets))
    rmse = np.sqrt(np.mean((predictions - targets) ** 2))

    return float(mae), float(rmse)


# -----------------------------------
# 8. Training loop
# -----------------------------------

best_mae = float("inf")
best_epoch = 0
best_weights = None
epochs_without_improvement = 0

print("\nTraining started!\n", flush=True)

for epoch in range(1, EPOCHS + 1):

    train_mse = train_epoch()
    val_mae, val_rmse = validate()

    print(
        f"Epoch {epoch:03d} | "
        f"Train MSE: {train_mse:.4f} | "
        f"Val MAE: {val_mae:.4f} | "
        f"Val RMSE: {val_rmse:.4f}",
        flush=True
    )

    if not np.isfinite(val_mae):
        raise RuntimeError(
            "Validation MAE is not finite."
        )

    if val_mae < best_mae:
        best_mae = val_mae
        best_epoch = epoch

        best_weights = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("Early stopping triggered!")
        break


# -----------------------------------
# 9. Restore best model
# -----------------------------------

model.load_state_dict(best_weights)

final_mae, final_rmse = validate()

print("\nGNN v2 training completed!")
print("Best epoch:", best_epoch)
print("Validation MAE:", round(final_mae, 4))
print("Validation RMSE:", round(final_rmse, 4))


# -----------------------------------
# 10. Save model separately
# -----------------------------------

project_root = Path(__file__).resolve().parents[2]
model_dir = project_root / "models"
model_dir.mkdir(parents=True, exist_ok=True)

save_path = model_dir / "gnn_v2_run2_checkpoint.pt"

if save_path.exists():
    raise FileExistsError(
        f"Checkpoint already exists: {save_path}"
    )

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "node_dim": 26,
        "edge_dim": 11,
        "hidden": 64,
        "target_mean": target_mean,
        "target_std": target_std,
        "seed": SEED,
        "split_method": "scaffold",
        "best_epoch": best_epoch,
        "validation_mae": final_mae,
        "validation_rmse": final_rmse,
        "feature_version": "gnn_v2_onehot",
    },
    save_path
)

print("\nModel saved to:", save_path)
print("Test set remains untouched.")
