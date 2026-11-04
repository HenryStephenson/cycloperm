
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from cycpep_ml.dataset import load_dataset, split_indices
from cycpep_ml.gnn.graph_data import smiles_to_graph
from cycpep_ml.gnn.model_pooling import PermeabilityGNNPooling


# -----------------------------------
# 1. Experiment settings
# -----------------------------------

SEEDS = [42, 43, 44]
EPOCHS = 50
BATCH_SIZE = 32
PATIENCE = 10
LEARNING_RATE = 0.001

device = torch.device("cpu")

project_root = Path(__file__).resolve().parents[2]
model_dir = project_root / "models"
report_dir = project_root / "reports"

model_dir.mkdir(parents=True, exist_ok=True)
report_dir.mkdir(parents=True, exist_ok=True)

print("Starting multi-seed GNN experiment!")
print("Device:", device)


# -----------------------------------
# 2. Load data and prepare graphs
# -----------------------------------

df = load_dataset()

print("Total molecules:", len(df))
print("Generating molecular graphs...", flush=True)

# Build raw graphs once.
# Target standardization happens separately for each seed.
raw_graphs = []

for i, row in enumerate(df.itertuples(index=False)):
    graph = smiles_to_graph(row.smiles, float(row.y))
    raw_graphs.append(graph)

    if (i + 1) % 1000 == 0:
        print("Created", i + 1, "graphs", flush=True)

assert raw_graphs[0].x.shape[1] == 26
assert raw_graphs[0].edge_attr.shape[1] == 11

print("All graphs prepared!")


# -----------------------------------
# 3. Train one epoch
# -----------------------------------

def train_epoch(model, loader, optimizer, criterion):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch in loader:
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
# 4. Validation
# -----------------------------------

def validate(model, loader, target_mean, target_std):
    model.eval()

    predictions = []
    targets = []

    with torch.no_grad():
        for batch in loader:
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
# 5. Repeat training for each seed
# -----------------------------------

results = []

for seed in SEEDS:

    print("\n" + "=" * 45)
    print("TRAINING WITH SEED:", seed)
    print("=" * 45, flush=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_idx, val_idx, test_idx = split_indices(
        df, method="scaffold", seed=seed
    )

    print("Training:", len(train_idx))
    print("Validation:", len(val_idx))
    print("Testing:", len(test_idx))

    # Standardize using this seed's training data only
    train_y = df.iloc[train_idx]["y"].to_numpy()

    target_mean = float(train_y.mean())
    target_std = float(train_y.std())

    if target_std <= 0:
        raise ValueError("Invalid target standard deviation")

    # Clone graphs so the original targets remain unchanged
    def make_graphs(indices):
        output = []

        for idx in indices:
            graph = raw_graphs[int(idx)].clone()

            y_scaled = (
                float(df.iloc[int(idx)]["y"]) - target_mean
            ) / target_std

            graph.y = torch.tensor(
                [y_scaled], dtype=torch.float32
            )

            output.append(graph)

        return output

    train_graphs = make_graphs(train_idx)
    val_graphs = make_graphs(val_idx)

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


    # Fresh model for every seed
    model = PermeabilityGNNPooling(
        node_dim=26,
        edge_dim=11,
        hidden=64,
        pooling="mean_sum"
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    criterion = nn.MSELoss()

    best_mae = float("inf")
    best_rmse = None
    best_epoch = 0
    best_weights = None
    no_improvement = 0

    # Train model
    for epoch in range(1, EPOCHS + 1):

        train_loss = train_epoch(
            model, train_loader, optimizer, criterion
        )

        val_mae, val_rmse = validate(
            model, val_loader, target_mean, target_std
        )

        print(
            f"Seed {seed} | Epoch {epoch:03d} | "
            f"Train MSE: {train_loss:.4f} | "
            f"Val MAE: {val_mae:.4f} | "
            f"Val RMSE: {val_rmse:.4f}",
            flush=True
        )

        if not np.isfinite(val_mae):
            raise RuntimeError(
                f"Non-finite validation MAE for seed {seed}"
            )

        if val_mae < best_mae:
            best_mae = val_mae
            best_rmse = val_rmse
            best_epoch = epoch

            best_weights = copy.deepcopy(
                model.state_dict()
            )

            no_improvement = 0
        else:
            no_improvement += 1

        if no_improvement >= PATIENCE:
            print("Early stopping for seed", seed)
            break

    # Restore best weights
    model.load_state_dict(best_weights)

    # Save this seed's checkpoint separately
    save_path = (
        model_dir / f"gnn_v3_mean_sum_{seed}.pt"
    )

    if save_path.exists():
        raise FileExistsError(
            f"Checkpoint already exists: {save_path}"
        )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "seed": seed,
            "node_dim": 26,
            "edge_dim": 11,
            "hidden": 64,
            "target_mean": target_mean,
            "target_std": target_std,
            "best_epoch": best_epoch,
            "validation_mae": best_mae,
            "validation_rmse": best_rmse,
            "split_method": "scaffold",
            "feature_version": "gnn_v2_onehot",
"pooling": "mean_sum",},
        save_path
    )

    results.append(
        {
            "seed": seed,
            "best_epoch": best_epoch,
            "val_mae": best_mae,
            "val_rmse": best_rmse,
        }
    )

    print(
        f"Seed {seed} complete! "
        f"Best MAE: {best_mae:.4f}"
    )


# -----------------------------------
# 6. Summarize results
# -----------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 45)
print("FINAL MULTI-SEED RESULTS")
print("=" * 45)

print(results_df.to_string(index=False))

print("\nMean validation MAE:",
      round(results_df["val_mae"].mean(), 4))

print("MAE standard deviation:",
      round(results_df["val_mae"].std(ddof=1), 4))

print("Mean validation RMSE:",
      round(results_df["val_rmse"].mean(), 4))

print("RMSE standard deviation:",
      round(results_df["val_rmse"].std(ddof=1), 4))

# Save to a new results file
results_path = report_dir / "gnn_v3_mean_sum_results.csv"

if results_path.exists():
    raise FileExistsError(
        f"Results file already exists: {results_path}"
    )

results_df.to_csv(results_path, index=False)

print("\nResults saved to:", results_path)
print("All multi-seed experiments completed!")
print("Test sets remain untouched.")
