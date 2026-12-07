"""Featurisation (stateless, per-molecule) and the leakage-safe preprocessing pipeline.

Design rule: anything that learns from data (imputation medians, scaling, rare-bit
filtering) lives in `build_preprocessor()` and is fit on training folds only.
`featurize()` is a pure function of the molecule and is safe to compute once.

Graph featurisation for the GNN models (`featurize_graphs`) is likewise stateless: it only
describes atoms and bonds, so no scaling is fitted on data and nothing can leak.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from cycloperm import config

FEATURE_VERSION = "2"
MORGAN_RADIUS = 2
MORGAN_BITS = 2048

_DESCRIPTORS = Descriptors._descList  # [(name, fn), ...] - stable order within an RDKit version
DESCRIPTOR_NAMES = [name for name, _ in _DESCRIPTORS]
FEATURE_NAMES = [f"morgan_count_{i}" for i in range(MORGAN_BITS)] + DESCRIPTOR_NAMES


# --------------------------------------------------------------------------- #
# Stateless featurisation
# --------------------------------------------------------------------------- #
def parse_smiles(smiles: Iterable[str]) -> list[Chem.Mol]:
    """Parse SMILES, raising (not silently zero-filling) on any invalid entry."""
    mols, bad = [], []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            bad.append(i)
        mols.append(mol)
    if bad:
        raise ValueError(f"{len(bad)} invalid SMILES (first positions: {bad[:10]})")
    return mols


def morgan_count_fp(mols: list[Chem.Mol], radius: int = MORGAN_RADIUS, n_bits: int = MORGAN_BITS) -> np.ndarray:
    """Morgan *count* fingerprints (binary bits saturate for large cyclic peptides)."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return np.vstack([gen.GetCountFingerprintAsNumPy(m) for m in mols]).astype(np.float64)


def rdkit_descriptors(mols: list[Chem.Mol]) -> np.ndarray:
    """All RDKit 2D descriptors in float64. Failures / non-finite values become NaN
    (imputed later with *training* medians, not with a fake 0.0)."""
    out = np.full((len(mols), len(_DESCRIPTORS)), np.nan, dtype=np.float64)
    for i, mol in enumerate(mols):
        for j, (_, fn) in enumerate(_DESCRIPTORS):
            try:
                v = float(fn(mol))
            except Exception:
                continue
            if np.isfinite(v):
                out[i, j] = v
    return out


def featurize(smiles: Iterable[str]) -> np.ndarray:
    """Raw feature matrix: [Morgan counts | RDKit descriptors]. No data-dependent steps."""
    mols = parse_smiles(smiles)
    return np.hstack([morgan_count_fp(mols), rdkit_descriptors(mols)])


def featurize_cached(smiles: Iterable[str], cache_dir: str | Path = config.PROCESSED_DIR) -> np.ndarray:
    """`featurize` with an on-disk cache keyed by the SMILES list + feature settings."""
    smiles = list(smiles)
    key_src = "|".join(smiles) + f"|v{FEATURE_VERSION}|r{MORGAN_RADIUS}|b{MORGAN_BITS}"
    key = hashlib.md5(key_src.encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"features_{key}.npy"
    if path.exists():
        return np.load(path)
    X = featurize(smiles)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, X)
    return X


# --------------------------------------------------------------------------- #
# Graph featurisation (inputs for the GCN / D-MPNN models in modeling/gnn.py)
# --------------------------------------------------------------------------- #
MACROCYCLE_MIN_RING = 12  # atoms in a ring of at least this size get a "macrocycle" flag

_ATOM_SYMBOLS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "Se"]
_HYBRIDIZATIONS = [
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
    Chem.HybridizationType.SP3D,
    Chem.HybridizationType.SP3D2,
]
_CHIRAL_TAGS = [
    Chem.ChiralType.CHI_UNSPECIFIED,
    Chem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
]
_BOND_TYPES = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
_BOND_STEREO = [Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOE]


def _onehot(value, choices) -> list[float]:
    """One-hot over `choices` plus a final 'anything else' slot."""
    hot = [float(value == c) for c in choices]
    return hot + [float(not any(hot))]


def _atom_features(atom: Chem.Atom, in_macrocycle: bool) -> list[float]:
    # CIP label (R/S) is invariant to atom ordering, so it tells D- from L-amino acids
    # consistently across molecules (the raw chiral tag alone does not).
    cip = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else ""
    return (
        _onehot(atom.GetSymbol(), _ATOM_SYMBOLS)
        + _onehot(atom.GetTotalDegree(), [0, 1, 2, 3, 4, 5])
        + _onehot(atom.GetFormalCharge(), [-1, 0, 1])
        + _onehot(atom.GetTotalNumHs(), [0, 1, 2, 3])
        + _onehot(atom.GetHybridization(), _HYBRIDIZATIONS)
        + _onehot(atom.GetChiralTag(), _CHIRAL_TAGS)
        + [float(cip == "R"), float(cip == "S")]
        + [float(atom.GetIsAromatic()), float(atom.IsInRing()), float(in_macrocycle)]
    )


def _bond_features(bond: Chem.Bond) -> list[float]:
    return (
        _onehot(bond.GetBondType(), _BOND_TYPES)
        + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
        + _onehot(bond.GetStereo(), _BOND_STEREO)
    )


ATOM_FDIM = len(_atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0), False))
BOND_FDIM = len(_bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


@dataclass(frozen=True)
class MolGraph:
    """One molecule as arrays.

    Every bond k becomes two directed edges: 2k (begin -> end) and 2k+1 (end -> begin).
    So the reverse of edge e is always e ^ 1, which the D-MPNN relies on (it must not send
    a message straight back along the bond it came from).
    """

    x: np.ndarray  # (n_atoms, ATOM_FDIM) float32
    edge_index: np.ndarray  # (2, n_edges) int64; row 0 = source atom, row 1 = target atom
    edge_attr: np.ndarray  # (n_edges, BOND_FDIM) float32


def mol_to_graph(mol: Chem.Mol) -> MolGraph:
    macro_atoms: set[int] = set()
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) >= MACROCYCLE_MIN_RING:
            macro_atoms.update(ring)

    x = np.array(
        [_atom_features(a, a.GetIdx() in macro_atoms) for a in mol.GetAtoms()], dtype=np.float32
    )
    src, dst, attr = [], [], []
    for bond in mol.GetBonds():
        i, j, f = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), _bond_features(bond)
        src += [i, j]
        dst += [j, i]
        attr += [f, f]
    return MolGraph(
        x=x,
        edge_index=np.array([src, dst], dtype=np.int64),
        edge_attr=np.array(attr, dtype=np.float32).reshape(-1, BOND_FDIM),
    )


def featurize_graphs(smiles: Iterable[str]) -> list[MolGraph]:
    """Graph for every SMILES (raises on invalid input, like `featurize`)."""
    return [mol_to_graph(m) for m in parse_smiles(smiles)]


def pack_smiles_and_descriptors(smiles: Iterable[str], X: np.ndarray) -> np.ndarray:
    """(n, 1 + n_descriptors) object array: column 0 = SMILES, rest = RAW RDKit descriptors.

    `X` is the matrix from `featurize` / `featurize_cached` (Morgan counts | descriptors); the
    Morgan columns are dropped. Packing both into one array lets the hybrid GNN be indexed by
    row like every other model's input. Scaling is NOT done here (it is fit inside the model).
    """
    return np.column_stack([np.asarray(list(smiles), dtype=object), X[:, MORGAN_BITS:]])


# --------------------------------------------------------------------------- #
# Preprocessing (fit on training data only; used inside sklearn Pipelines)
# --------------------------------------------------------------------------- #
def signed_log1p(X):
    """Compress heavy-tailed descriptors (e.g. Ipc, BertzCT) while preserving sign."""
    return np.sign(X) * np.log1p(np.abs(X))


def clip_array(X, limit: float = 5.0):
    """Bound extrapolation: a test molecule can never be more than `limit` SDs out."""
    return np.clip(X, -limit, limit)


class MinFrequencySelector(BaseEstimator, TransformerMixin):
    """Keep columns that are non-zero in at least `min_frac` of training rows.

    Rare fingerprint bits carry almost no learnable signal and are exactly the
    features that explode when standardised.
    """

    def __init__(self, min_frac: float = 0.01):
        self.min_frac = min_frac

    def fit(self, X, y=None):
        X = np.asarray(X)
        self.mask_ = (X != 0).mean(axis=0) >= self.min_frac
        if not self.mask_.any():
            raise ValueError("MinFrequencySelector removed every feature; lower min_frac.")
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.mask_]


def build_descriptor_preprocessor(clip: float = 5.0) -> Pipeline:
    """RDKit descriptors: median impute -> signed log -> drop constants -> standardise -> clip.

    Used inside `build_preprocessor` and by the hybrid GNN (graph + descriptors) model.
    Must be fit on training rows only.
    """
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("slog", FunctionTransformer(signed_log1p)),
            ("var", VarianceThreshold(1e-8)),
            ("scale", StandardScaler()),
            ("clip", FunctionTransformer(clip_array, kw_args={"limit": clip})),
        ]
    )


def build_preprocessor(
    n_fp: int = MORGAN_BITS, min_bit_frac: float = 0.01, clip: float = 5.0
) -> ColumnTransformer:
    """Fingerprints: log1p counts -> drop rare bits (NOT standardised).
    Descriptors: see `build_descriptor_preprocessor`."""
    fp_branch = Pipeline(
        [
            ("log", FunctionTransformer(np.log1p)),
            ("freq", MinFrequencySelector(min_frac=min_bit_frac)),
        ]
    )
    desc_branch = build_descriptor_preprocessor(clip)
    return ColumnTransformer(
        [("fp", fp_branch, slice(0, n_fp)), ("desc", desc_branch, slice(n_fp, None))],
        sparse_threshold=0.0,
    )
