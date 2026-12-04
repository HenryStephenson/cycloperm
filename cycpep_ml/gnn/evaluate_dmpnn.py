import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch_geometric.loader import DataLoader

from cycpep_ml.config import REPORTS_DIR
from cycpep_ml.dataset import load_dataset, split_indices
from cycpep_ml.gnn.graph_data import smiles_to_graph
from cycpep_ml.gnn.model_dmpnn import PermeabilityDMPNN
from cycpep_ml.gnn.train_dmpnn import BATCH_SIZE, SEEDS, predict, split_signatures


METRICS = ["mae", "rmse", "r2", "pearson", "spearman"]
ROW_KEYS = ["seed", "dataset_index", "smiles"]


def evaluate_seed(df, seed, run_dir):
    checkpoint = torch.load(
        run_dir / f"dmpnn_{seed}.pt",
        map_location="cpu",
        weights_only=True,
    )
    partitions = split_indices(df, method="scaffold", seed=seed)

    if checkpoint["seed"] != seed or checkpoint["split_signatures"] != split_signatures(
        df, partitions
    ):
        raise ValueError(f"Dataset or scaffold split differs from training for seed {seed}")

    test_idx = partitions[2]
    test = df.iloc[test_idx]
    loader = DataLoader(
        [smiles_to_graph(smiles) for smiles in test["smiles"]],
        batch_size=BATCH_SIZE,
    )

    model = PermeabilityDMPNN(**checkpoint["model_settings"])
    model.load_state_dict(checkpoint["model_state_dict"])

    actual = test["y"].to_numpy()
    predicted = predict(model, loader, checkpoint["target_mean"], checkpoint["target_std"])

    scores = {
        "seed": seed,
        "model": "dmpnn",
        "split": "test",
        "mae": mean_absolute_error(actual, predicted),
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
        "r2": r2_score(actual, predicted),
        "pearson": pearsonr(actual, predicted).statistic,
        "spearman": spearmanr(actual, predicted).statistic,
    }

    predictions = pd.DataFrame({
        "seed": seed,
        "dataset_index": test_idx,
        "smiles": test["smiles"].to_numpy(),
        "actual_pampa": actual,
        "predicted_pampa": predicted,
        "absolute_error": np.abs(actual - predicted),
    })

    return scores, predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    output = args.run_dir / "test"
    if output.exists():
        raise FileExistsError(f"Evaluation already exists at {output}")

    torch.set_num_threads(1)
    df = load_dataset()
    metrics, rows = zip(*(evaluate_seed(df, seed, args.run_dir) for seed in SEEDS))
    scores = pd.DataFrame(metrics)
    predictions = pd.concat(rows, ignore_index=True)

    baseline_predictions = REPORTS_DIR / "gnn_v3_test_predictions.csv"
    if baseline_predictions.exists():
        old = pd.read_csv(baseline_predictions).set_index(ROW_KEYS).sort_index()
        new = predictions.set_index(ROW_KEYS).sort_index()

        if not new.index.equals(old.index) or not np.allclose(
            new["actual_pampa"], old["actual_pampa"], rtol=0, atol=1e-10
        ):
            raise ValueError("Held-out molecules or targets differ from GNN v3")

        print("Verified held-out molecules and targets against GNN v3.")
    else:
        print("Comparison uses the shared scaffold splitter and seeds.")

    baseline = pd.read_csv(REPORTS_DIR / "gnn_v3_test_results.csv")
    baseline = baseline.loc[
        (baseline["model"] == "gnn_v3_mean_sum") & (baseline["split"] == "test")
    ]
    if sorted(baseline["seed"]) != list(SEEDS):
        raise ValueError("Expected one GNN v3 test result for each matching seed")

    comparison = pd.concat([baseline, scores], ignore_index=True)
    summary = comparison.groupby("model")[METRICS].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    paired = scores.set_index("seed")[METRICS] - baseline.set_index("seed")[METRICS]

    output.mkdir()
    scores.to_csv(output / "metrics.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    comparison.to_csv(output / "comparison_by_seed.csv", index=False)
    summary.to_csv(output / "comparison_summary.csv")
    paired.add_suffix("_dmpnn_minus_gnn").to_csv(output / "paired_differences.csv")

    print(summary.round(4).to_string())
    print(f"Saved test results to {output.resolve()}")


if __name__ == "__main__":
    main()