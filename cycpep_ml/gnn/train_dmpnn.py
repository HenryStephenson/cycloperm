import argparse
import copy
from functools import cache
from hashlib import sha256
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.loader import DataLoader

from cycpep_ml.dataset import load_dataset, split_indices
from cycpep_ml.gnn.graph_data import smiles_to_graph
from cycpep_ml.gnn.model_dmpnn import PermeabilityDMPNN


SEEDS = (42, 43, 44)
BATCH_SIZE = 32
MODEL_SETTINGS = {"node_dim": 26, "edge_dim": 11, "hidden": 64, "depth": 3}


def split_signatures(df, partitions):
    """Identify the ordered molecules, targets, and scaffolds in each split."""
    columns = ["smiles", "y", "scaffold"]
    return [
        sha256(df.iloc[indices][columns].to_csv().encode()).hexdigest()
        for indices in partitions
    ]


@torch.no_grad()
def predict(model, loader, mean, std):
    model.eval()
    scaled = torch.cat([model(batch) for batch in loader])
    return scaled.numpy().astype(np.float64) * std + mean


def train_seed(df, seed, graph_at, epochs):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    partitions = split_indices(df, method="scaffold", seed=seed)
    train_idx, val_idx, _ = partitions

    train_y = df.iloc[train_idx]["y"].to_numpy()
    val_y = df.iloc[val_idx]["y"].to_numpy()
    mean, std = float(train_y.mean()), float(train_y.std())

    if not np.isfinite(std) or std <= 0:
        raise ValueError(f"Invalid training target standard deviation for seed {seed}")

    train_graphs = []
    for idx, y in zip(train_idx, train_y):
        graph = graph_at(int(idx)).clone()
        graph.y = torch.tensor([(y - mean) / std], dtype=torch.float32)
        train_graphs.append(graph)

    train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(
        [graph_at(int(idx)) for idx in val_idx],
        batch_size=BATCH_SIZE,
    )

    model = PermeabilityDMPNN(**MODEL_SETTINGS)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.MSELoss()

    best_mae = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()

        for batch in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch), batch.y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        errors = predict(model, val_loader, mean, std) - val_y
        mae = float(np.abs(errors).mean())
        rmse = float(np.sqrt(np.square(errors).mean()))

        print(
            f"Seed {seed} | epoch {epoch:02d} | val MAE {mae:.4f} | RMSE {rmse:.4f}",
            flush=True,
        )

        if not np.isfinite([mae, rmse]).all():
            raise RuntimeError(f"Non-finite validation metrics for seed {seed}")

        if mae < best_mae:
            best_mae, best_rmse, best_epoch = mae, rmse, epoch
            best_weights = copy.deepcopy(model.state_dict())

        if epoch - best_epoch >= 10:
            break

    return {
        "model_state_dict": best_weights,
        "model_settings": MODEL_SETTINGS,
        "seed": seed,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "val_mae": best_mae,
        "val_rmse": best_rmse,
        "target_mean": mean,
        "target_std": std,
        "split_signatures": split_signatures(df, partitions),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50, choices=range(1, 51))
    args = parser.parse_args()

    args.run_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    df = load_dataset()

    @cache
    def graph_at(idx):
        return smiles_to_graph(df.iloc[idx]["smiles"])

    rows = []
    for seed in SEEDS:
        checkpoint = train_seed(df, seed, graph_at, args.epochs)
        torch.save(checkpoint, args.run_dir / f"dmpnn_{seed}.pt")
        rows.append({
            key: checkpoint[key]
            for key in ("seed", "best_epoch", "val_mae", "val_rmse")
        })

    pd.DataFrame(rows).to_csv(args.run_dir / "validation_metrics.csv", index=False)
    print(f"Saved all three checkpoints to {args.run_dir.resolve()}")


if __name__ == "__main__":
    main()