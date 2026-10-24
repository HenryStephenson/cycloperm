"""Dataset loading, cleaning, de-duplication and train/val/test splitting."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from cycpep_ml import config

logger = logging.getLogger(__name__)


def murcko_scaffold(mol: Chem.Mol, include_chirality: bool = False) -> str | None:
    """Murcko scaffold SMILES ('' for acyclic molecules); None if RDKit fails."""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
    except Exception:
        return None


def load_dataset(
    filepath: str | Path = config.RAW_DATA_PATH,
    smiles_col: str = config.SMILES_COL,
    target_col: str = config.TARGET_COL,
) -> pd.DataFrame:
    """Load the raw CSV and return one row per unique canonical molecule.

    Output columns: smiles (canonical), y (mean over replicates), y_std, n_obs, scaffold.
    Splitting happens separately (see `split_indices`), so featurisation can be done once.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found at {filepath}.")

    raw = pd.read_csv(filepath, low_memory=False)
    missing = [c for c in (smiles_col, target_col) if c not in raw.columns]
    if missing:
        raise ValueError(f"Dataset is missing required column(s): {missing}")

    df = pd.DataFrame(
        {
            "raw_smiles": raw[smiles_col].astype("string"),
            "y": pd.to_numeric(raw[target_col], errors="coerce"),  # non-numeric -> NaN
        }
    )
    n_raw = len(df)
    df = df.dropna(subset=["raw_smiles", "y"])
    df = df[np.isfinite(df["y"])]
    n_labeled = len(df)

    canonical, scaffolds = [], []
    for smi in df["raw_smiles"]:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            canonical.append(None)
            scaffolds.append(None)
        else:
            canonical.append(Chem.MolToSmiles(mol))
            scaffolds.append(murcko_scaffold(mol))
    df = df.assign(smiles=canonical, scaffold=scaffolds)

    n_invalid = int(df["smiles"].isna().sum())
    df = df.dropna(subset=["smiles"])
    # Molecules whose scaffold computation failed become their own singleton group
    # (rather than all being lumped into one giant "" group).
    df["scaffold"] = df["scaffold"].fillna("__failed__" + df["smiles"])

    # Replicate measurements of the same molecule must not appear as independent samples.
    df = (
        df.groupby("smiles", sort=False)
        .agg(y=("y", "mean"), y_std=("y", "std"), n_obs=("y", "size"), scaffold=("scaffold", "first"))
        .reset_index()
    )

    logger.info(
        "Rows: %d raw -> %d labeled -> %d valid SMILES -> %d unique molecules "
        "(%d invalid SMILES dropped)",
        n_raw, n_labeled, n_labeled - n_invalid, len(df), n_invalid,
    )
    n_rep = int((df["n_obs"] > 1).sum())
    if n_rep:
        logger.info(
            "%d molecules had replicate measurements (mean within-molecule std = %.3f)",
            n_rep, df.loc[df["n_obs"] > 1, "y_std"].mean(),
        )
    n_floor = int((df["y"] == df["y"].min()).sum())
    logger.info(
        "Target range [%.2f, %.2f]; %d molecules sit exactly at the minimum "
        "(check for censored / sentinel values).",
        df["y"].min(), df["y"].max(), n_floor,
    )
    logger.info("Unique scaffolds: %d", df["scaffold"].nunique())
    return df


def split_indices(
    df: pd.DataFrame,
    method: str = "scaffold",
    fracs: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = config.RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train_idx, val_idx, test_idx) as positional indices into `df`."""
    if not np.isclose(sum(fracs), 1.0):
        raise ValueError("Split fractions must sum to 1.0")
    if method == "scaffold":
        return _scaffold_split_indices(df, fracs, seed)
    if method == "random":
        n = len(df)
        perm = np.random.default_rng(seed).permutation(n)
        n_train, n_val = int(round(fracs[0] * n)), int(round(fracs[1] * n))
        return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]
    raise ValueError(f"Unknown split method: {method!r} (use 'scaffold' or 'random')")


def _scaffold_split_indices(df, fracs, seed):
    """Randomised ("balanced") scaffold split, following the Chemprop convention.

    Scaffold groups are never divided between splits. Groups larger than half a
    val/test set are placed first (into train) so that the small val/test sets
    are filled with many small groups, and the seed actually changes the result.
    """
    n = len(df)
    n_train = int(round(fracs[0] * n))
    n_val = int(round(fracs[1] * n))
    n_test = n - n_train - n_val

    groups = list(df.reset_index(drop=True).groupby("scaffold", sort=True).indices.values())
    big = [g for g in groups if len(g) > n_val / 2 or len(g) > n_test / 2]
    small = [g for g in groups if not (len(g) > n_val / 2 or len(g) > n_test / 2)]

    rng = np.random.default_rng(seed)
    ordered = [big[i] for i in rng.permutation(len(big))] + [small[i] for i in rng.permutation(len(small))]

    train, val, test = [], [], []
    for g in ordered:
        if len(train) + len(g) <= n_train:
            train.extend(g)
        elif len(val) + len(g) <= n_val:
            val.extend(g)
        else:
            test.extend(g)

    train, val, test = (np.asarray(s, dtype=int) for s in (train, val, test))
    if min(len(train), len(val), len(test)) == 0:
        raise RuntimeError("Scaffold split produced an empty partition; dataset too small or too clustered.")

    scaf = df["scaffold"].to_numpy()
    s_tr, s_va, s_te = (set(scaf[i]) for i in (train, val, test))
    assert not (s_tr & s_va or s_tr & s_te or s_va & s_te), "Scaffold leakage between splits"

    logger.info(
        "Scaffold split (seed=%d): train=%d val=%d test=%d (target %d/%d/%d)",
        seed, len(train), len(val), len(test), n_train, n_val, n_test,
    )
    return train, val, test
