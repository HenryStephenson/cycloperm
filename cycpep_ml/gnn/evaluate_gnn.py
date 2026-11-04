
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from torch_geometric.loader import DataLoader

from cycpep_ml.dataset import load_dataset, split_indices
from cycpep_ml.gnn.graph_data import smiles_to_graph
from cycpep_ml.gnn.model_pooling import PermeabilityGNNPooling


# ------------------------------------
# 1. Configuration
# ------------------------------------

SEEDS = [42, 43, 44]
BATCH_SIZE = 32

device = torch.device("cpu")

project_root = Path(__file__).resolve().parents[2]
model_dir = project_root / "models"
report_dir = project_root / "reports"

metrics_path = report_dir / "gnn_v3_test_results.csv"
predictions_path = report_dir / "gnn_v3_test_predictions.csv"

# Protect existing results
for path in [metrics_path, predictions_path]:
    if path.exists():
        raise FileExistsError(
            f"Output already exists: {path}"
        )

print("Starting final GNN evaluation!")
print("Device:", device)


# ------------------------------------
# 2. Load the dataset
# ------------------------------------

df = load_dataset()

print("Total molecules:", len(df))

all_results = []
all_predictions = []


# ------------------------------------
# 3. Evaluate each saved checkpoint
# ------------------------------------

for seed in SEEDS:

    print("\n" + "=" * 45)
    print("EVALUATING SEED:", seed)
    print("=" * 45)

    checkpoint_path = (
        model_dir / f"gnn_v3_mean_sum_{seed}.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    # Check checkpoint information
    assert checkpoint["seed"] == seed
    assert checkpoint["node_dim"] == 26
    assert checkpoint["edge_dim"] == 11

    if checkpoint.get("pooling") != "mean_sum":
        raise ValueError(
            f"Unexpected pooling for seed {seed}"
        )

    target_mean = checkpoint["target_mean"]
    target_std = checkpoint["target_std"]

    # Recreate the same scaffold split
    train_idx, val_idx, test_idx = split_indices(
        df,
        method="scaffold",
        seed=seed
    )

    assert len(
        set(train_idx) & set(test_idx)
    ) == 0

    assert len(
        set(val_idx) & set(test_idx)
    ) == 0

    print("Test molecules:", len(test_idx))

    # --------------------------------
    # 4. Prepare test graphs
    # --------------------------------

    test_graphs = []
    true_values = []
    test_smiles = []

    for idx in test_idx:

        row = df.iloc[int(idx)]

        graph = smiles_to_graph(row["smiles"])

        if graph is None:
            raise ValueError(
                f"Graph conversion failed: {idx}"
            )

        test_graphs.append(graph)
        true_values.append(float(row["y"]))
        test_smiles.append(row["smiles"])

    test_loader = DataLoader(
        test_graphs,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # --------------------------------
    # 5. Load trained model
    # --------------------------------

    model = PermeabilityGNNPooling(
        node_dim=checkpoint["node_dim"],
        edge_dim=checkpoint["edge_dim"],
        hidden=checkpoint["hidden"],
        pooling="mean_sum"
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # --------------------------------
    # 6. Generate predictions
    # --------------------------------

    scaled_predictions = []

    with torch.no_grad():

        for batch in test_loader:

            batch = batch.to(device)

            predictions = model(batch)

            scaled_predictions.extend(
                predictions.cpu().numpy().reshape(-1).tolist()
            )

    # Convert predictions to PAMPA units
    y_pred = (
        np.array(scaled_predictions) * target_std
        + target_mean
    )

    y_true = np.array(true_values)

    assert len(y_pred) == len(y_true)

    # --------------------------------
    # 7. Calculate metrics
    # --------------------------------

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    r2 = r2_score(y_true, y_pred)

    pearson = pearsonr(
        y_true, y_pred
    ).statistic

    spearman = spearmanr(
        y_true, y_pred
    ).statistic

    all_results.append({
        "seed": seed,
        "model": "gnn_v3_mean_sum",
        "split": "test",
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "pearson": pearson,
        "spearman": spearman
    })

    for idx, smiles, actual, predicted in zip(
        test_idx, test_smiles, y_true, y_pred
    ):
        all_predictions.append({
            "seed": seed,
            "dataset_index": int(idx),
            "smiles": smiles,
            "actual_pampa": float(actual),
            "predicted_pampa": float(predicted),
            "absolute_error": float(
                abs(actual - predicted)
            )
        })

    print(f"MAE:      {mae:.4f}")
    print(f"RMSE:     {rmse:.4f}")
    print(f"R2:       {r2:.4f}")
    print(f"Pearson:  {pearson:.4f}")
    print(f"Spearman: {spearman:.4f}")


# ------------------------------------
# 8. Summarize all seeds
# ------------------------------------

results_df = pd.DataFrame(all_results)

print("\n" + "=" * 50)
print("FINAL GNN TEST RESULTS")
print("=" * 50)

print(results_df.to_string(index=False))

metric_columns = [
    "mae", "rmse", "r2", "pearson", "spearman"
]

print("\nMEAN TEST METRICS:")

for metric in metric_columns:
    mean = results_df[metric].mean()
    std = results_df[metric].std(ddof=1)

    print(
        f"{metric}: {mean:.4f} +/- {std:.4f}"
    )


# ------------------------------------
# 9. Compare with baseline models
# ------------------------------------

baseline_path = report_dir / "cv_results.csv"

if baseline_path.exists():

    baselines = pd.read_csv(baseline_path)

    baseline_test = baselines[
        (baselines["split"] == "test")
        & (baselines["seed"].isin(SEEDS))
    ]

    baseline_summary = (
        baseline_test
        .groupby("model")[metric_columns]
        .mean()
    )

    gnn_summary = pd.DataFrame(
        [results_df[metric_columns].mean()],
        index=["gnn_v3_mean_sum"]
    )

    comparison = pd.concat(
        [baseline_summary, gnn_summary]
    )

    comparison = comparison.sort_values("mae")

    print("\n" + "=" * 50)
    print("FINAL MODEL COMPARISON")
    print("=" * 50)

    print(comparison.round(4).to_string())


# ------------------------------------
# 10. Save results
# ------------------------------------

report_dir.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    metrics_path, index=False
)

pd.DataFrame(all_predictions).to_csv(
    predictions_path, index=False
)

print("\nSaved test metrics:", metrics_path)
print("Saved predictions:", predictions_path)

print("\nFinal evaluation completed!")
print("No models were retrained.")
