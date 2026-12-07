"""Graph neural network regressors: a plain GCN and a directed message-passing network (D-MPNN).

Both take SMILES, build graphs with `cycloperm.features`, and expose a small scikit-learn style
`fit(smiles, y)` / `predict(smiles)` interface so `train.py` and `predict.py` can treat them like
the other models. This module must stay importable (not `__main__`) so fitted models can be
pickled with joblib and loaded again by `predict.py` and the Streamlit app.

Design notes
  * Hybrid option (`use_descriptors=True`): the RDKit descriptors, normalised with a pipeline fit
          on the model's own training rows, are concatenated to the pooled graph vector before
          the final MLP (the graph encoder itself is unchanged).
  * GCN   (Kipf & Welling): atom features only; each layer averages neighbour (+ self) features
          with symmetric degree normalisation. Bond types are NOT used.
  * D-MPNN (Yang et al. 2019, as in Chemprop): messages live on directed bonds, and a message
          never flows straight back along the bond it arrived on. Uses atom + bond features.
  * Readout: mean AND scaled-sum pooling over atoms -> small MLP. Mean captures composition, the
          sum carries molecule size (permeability depends strongly on size; plain mean loses it).
  * Leakage-safe training: a scaffold-grouped slice of the *training* data is held out for early
          stopping, so the validation and test sets are never touched while fitting.
"""
from __future__ import annotations

import logging
import time
from typing import NamedTuple, Sequence

import numpy as np
from sklearn.model_selection import GroupShuffleSplit
import torch
from torch import nn

from cycloperm.dataset import murcko_scaffold
from cycloperm.features import (
    ATOM_FDIM,
    BOND_FDIM,
    MolGraph,
    build_descriptor_preprocessor,
    featurize_graphs,
    mol_to_graph,
    parse_smiles,
)

logger = logging.getLogger("cycloperm.gnn")

DEFAULT_EPOCHS = 60  # upper bound; early stopping usually ends training sooner
SUM_POOL_NORM = 100.0  # divides the sum readout so it is O(1) (Chemprop uses the same constant)


# --------------------------------------------------------------------------- #
# Batching: many small graphs -> one big disconnected graph
# --------------------------------------------------------------------------- #
class Batch(NamedTuple):
    x: torch.Tensor  # (N_atoms, ATOM_FDIM)
    edge_index: torch.Tensor  # (2, N_edges), atom indices already offset per molecule
    edge_attr: torch.Tensor  # (N_edges, BOND_FDIM)
    batch: torch.Tensor  # (N_atoms,) molecule id of every atom
    n_graphs: int
    desc: torch.Tensor | None = None  # (n_graphs, n_desc) normalised descriptors (hybrid only)

    def to(self, device) -> "Batch":
        return Batch(
            self.x.to(device), self.edge_index.to(device), self.edge_attr.to(device),
            self.batch.to(device), self.n_graphs,
            None if self.desc is None else self.desc.to(device),
        )


def collate(graphs: Sequence[MolGraph], desc: np.ndarray | None = None) -> Batch:
    n_atoms = [len(g.x) for g in graphs]
    offsets = np.concatenate([[0], np.cumsum(n_atoms)[:-1]])
    # Every molecule has an even number of directed edges, so the "reverse edge = e ^ 1"
    # trick from MolGraph still holds after concatenation.
    return Batch(
        torch.from_numpy(np.concatenate([g.x for g in graphs])),
        torch.from_numpy(np.concatenate([g.edge_index + o for g, o in zip(graphs, offsets)], axis=1)),
        torch.from_numpy(np.concatenate([g.edge_attr for g in graphs])),
        torch.from_numpy(np.repeat(np.arange(len(graphs)), n_atoms)),
        len(graphs),
        None if desc is None else torch.from_numpy(np.ascontiguousarray(desc, dtype=np.float32)),
    )


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #
def _readout(h: torch.Tensor, batch: torch.Tensor, n_graphs: int) -> torch.Tensor:
    """Per-molecule [mean | sum / SUM_POOL_NORM] of atom vectors."""
    total = h.new_zeros(n_graphs, h.shape[1]).index_add(0, batch, h)
    counts = torch.bincount(batch, minlength=n_graphs).clamp(min=1).unsqueeze(1).to(h.dtype)
    return torch.cat([total / counts, total / SUM_POOL_NORM], dim=1)


def _molecule_vector(h: torch.Tensor, b: Batch) -> torch.Tensor:
    """Pooled graph vector, with the descriptors appended when the batch carries them."""
    z = _readout(h, b.batch, b.n_graphs)
    return z if b.desc is None else torch.cat([z, b.desc], dim=1)


def _head(hidden: int, dropout: float, n_desc: int = 0) -> nn.Sequential:
    return nn.Sequential(
        nn.Dropout(dropout), nn.Linear(2 * hidden + n_desc, hidden), nn.ReLU(),
        nn.Dropout(dropout), nn.Linear(hidden, 1),
    )


class GCN(nn.Module):
    def __init__(self, hidden: int = 256, depth: int = 3, dropout: float = 0.1, n_desc: int = 0):
        super().__init__()
        dims = [ATOM_FDIM] + [hidden] * depth
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(depth)])
        self.drop = nn.Dropout(dropout)
        self.head = _head(hidden, dropout, n_desc)

    def forward(self, b: Batch) -> torch.Tensor:
        src, dst = b.edge_index
        # Normalised adjacency with self-loops: A_hat = D^-1/2 (A + I) D^-1/2
        deg = b.x.new_ones(b.x.shape[0]).index_add(0, dst, b.x.new_ones(dst.shape[0]))
        inv_sqrt = deg.rsqrt()
        edge_w = (inv_sqrt[src] * inv_sqrt[dst]).unsqueeze(1)
        self_w = (inv_sqrt * inv_sqrt).unsqueeze(1)

        h = b.x
        for layer in self.layers:
            z = layer(h)
            h = self.drop(torch.relu(self_w * z + torch.zeros_like(z).index_add(0, dst, edge_w * z[src])))
        return self.head(_molecule_vector(h, b)).squeeze(-1)


class DMPNN(nn.Module):
    def __init__(self, hidden: int = 256, depth: int = 3, dropout: float = 0.1, n_desc: int = 0):
        super().__init__()
        self.depth = depth
        self.W_i = nn.Linear(ATOM_FDIM + BOND_FDIM, hidden, bias=False)  # initial edge state
        self.W_h = nn.Linear(hidden, hidden, bias=False)  # message update (shared across steps)
        self.W_o = nn.Linear(ATOM_FDIM + hidden, hidden)  # edge states -> atom vectors
        self.drop = nn.Dropout(dropout)
        self.head = _head(hidden, dropout, n_desc)

    def _incoming(self, h_edge: torch.Tensor, dst: torch.Tensor, n_atoms: int) -> torch.Tensor:
        """Sum of the states of all directed edges that point INTO each atom."""
        return h_edge.new_zeros(n_atoms, h_edge.shape[1]).index_add(0, dst, h_edge)

    def forward(self, b: Batch) -> torch.Tensor:
        src, dst = b.edge_index
        n_atoms = b.x.shape[0]
        rev = torch.arange(src.shape[0], device=src.device) ^ 1  # reverse of every directed edge

        h0 = torch.relu(self.W_i(torch.cat([b.x[src], b.edge_attr], dim=1)))
        h = h0
        for _ in range(self.depth - 1):
            # Message along u->v = everything arriving at u EXCEPT what came from v.
            msg = self._incoming(h, dst, n_atoms)[src] - h[rev]
            h = self.drop(torch.relu(h0 + self.W_h(msg)))

        atom_h = self.drop(torch.relu(self.W_o(torch.cat([b.x, self._incoming(h, dst, n_atoms)], dim=1))))
        return self.head(_molecule_vector(atom_h, b)).squeeze(-1)


ARCHITECTURES = {"gcn": GCN, "dmpnn": DMPNN}


# --------------------------------------------------------------------------- #
# scikit-learn style wrapper
# --------------------------------------------------------------------------- #
class GNNRegressor:
    """Fit on SMILES + targets, predict from SMILES. Targets are standardised internally.

    With `use_descriptors=True` the input is instead the array from
    `features.pack_smiles_and_descriptors` (SMILES in column 0, raw RDKit descriptors after it).
    """

    takes_smiles = True  # train.py / predict.py pass SMILES instead of the tabular feature matrix
    use_descriptors = False  # class default, so models pickled before this option still load

    def __init__(
        self,
        arch: str = "dmpnn",
        hidden: int = 256,
        depth: int = 3,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 64,
        epochs: int = DEFAULT_EPOCHS,
        patience: int = 12,
        val_frac: float = 0.1,
        random_state: int = 42,
        device: str = "cpu",
        use_descriptors: bool = False,
    ):
        if arch not in ARCHITECTURES:
            raise ValueError(f"Unknown arch {arch!r}; choose from {sorted(ARCHITECTURES)}")
        self.arch, self.hidden, self.depth, self.dropout = arch, hidden, depth, dropout
        self.lr, self.weight_decay, self.batch_size = lr, weight_decay, batch_size
        self.epochs, self.patience, self.val_frac = epochs, patience, val_frac
        self.random_state, self.device = random_state, device
        self.use_descriptors = use_descriptors

    # -- inference helper (standardised units) -------------------------------- #
    @staticmethod
    def _forward_all(
        model: nn.Module, graphs: Sequence[MolGraph], desc: np.ndarray | None = None, batch_size: int = 256
    ) -> np.ndarray:
        device = next(model.parameters()).device
        model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(graphs), batch_size):
                d = None if desc is None else desc[s:s + batch_size]
                out.append(model(collate(graphs[s:s + batch_size], d).to(device)).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def _unpack(self, X):
        """-> (list of SMILES, raw descriptor matrix or None)."""
        if self.use_descriptors:
            X = np.asarray(X, dtype=object)
            return [str(s) for s in X[:, 0]], X[:, 1:].astype(np.float64)
        return [str(s) for s in X], None

    # -- training ------------------------------------------------------------- #
    def fit(self, X, y) -> "GNNRegressor":
        smiles, desc_raw = self._unpack(X)
        y = np.asarray(y, dtype=np.float64)
        mols = parse_smiles(smiles)
        graphs = [mol_to_graph(m) for m in mols]
        groups = [murcko_scaffold(m) or s for m, s in zip(mols, smiles)]

        # Early-stopping slice carved out of the TRAINING data, never from val/test.
        splitter = GroupShuffleSplit(n_splits=1, test_size=self.val_frac, random_state=self.random_state)
        fit_idx, stop_idx = next(splitter.split(np.zeros(len(smiles)), groups=groups))

        # Descriptor scaling is fit on the rows the network trains on (not early-stop/val/test).
        desc = None
        if self.use_descriptors:
            self.desc_prep_ = build_descriptor_preprocessor().fit(desc_raw[fit_idx])
            desc = self.desc_prep_.transform(desc_raw).astype(np.float32)
        n_desc = 0 if desc is None else desc.shape[1]

        self.y_mean_ = float(y[fit_idx].mean())
        self.y_std_ = float(y[fit_idx].std()) or 1.0
        y_z = ((y - self.y_mean_) / self.y_std_).astype(np.float32)

        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        model = ARCHITECTURES[self.arch](self.hidden, self.depth, self.dropout, n_desc).to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
        logger.info(
            "   %s%s: %d params | fit on %d, early-stop on %d molecules | up to %d epochs",
            self.arch.upper(), f" + {n_desc} descriptors" if n_desc else "",
            sum(p.numel() for p in model.parameters()),
            len(fit_idx), len(stop_idx), self.epochs,
        )

        stop_graphs = [graphs[i] for i in stop_idx]
        stop_desc = None if desc is None else desc[stop_idx]
        best_rmse, best_state, best_epoch, t_start = np.inf, None, 0, time.time()
        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            model.train()
            order = rng.permutation(fit_idx)
            loss_sum = 0.0
            for s in range(0, len(order), self.batch_size):
                ids = order[s:s + self.batch_size]
                batch = collate([graphs[i] for i in ids], None if desc is None else desc[ids]).to(self.device)
                target = torch.from_numpy(y_z[ids]).to(self.device)
                opt.zero_grad()
                loss = nn.functional.mse_loss(model(batch), target)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                loss_sum += loss.item() * len(ids)

            stop_rmse = float(np.sqrt(np.mean(
                (self._forward_all(model, stop_graphs, stop_desc) - y_z[stop_idx]) ** 2))) * self.y_std_
            sched.step(stop_rmse)
            if stop_rmse < best_rmse - 1e-4:
                best_rmse, best_epoch = stop_rmse, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if epoch == 1 or epoch % 5 == 0:
                logger.info(
                    "   epoch %3d | train MSE (z) %.3f | early-stop RMSE %.3f (best %.3f @ %d) | %.1fs/epoch",
                    epoch, loss_sum / len(order), stop_rmse, best_rmse, best_epoch, time.time() - t0,
                )
            if epoch - best_epoch >= self.patience:
                logger.info("   early stopping at epoch %d", epoch)
                break

        model.load_state_dict(best_state)
        self.model_ = model.to("cpu").eval()  # CPU copy so the pickle loads on any machine
        self.best_epoch_, self.best_stop_rmse_ = best_epoch, best_rmse
        logger.info("   done: best epoch %d (early-stop RMSE %.3f) in %.1f min",
                    best_epoch, best_rmse, (time.time() - t_start) / 60)
        return self

    def predict(self, X) -> np.ndarray:
        smiles, desc_raw = self._unpack(X)
        graphs = featurize_graphs(smiles)  # raises ValueError on invalid SMILES
        desc = None
        if self.use_descriptors:
            desc = self.desc_prep_.transform(desc_raw).astype(np.float32)
        return self._forward_all(self.model_, graphs, desc) * self.y_std_ + self.y_mean_
