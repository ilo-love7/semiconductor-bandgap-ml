"""Crystal-graph neural network (CGCNN-style) for band-gap regression.

Why a graph network at all: the tree models in ``models.py`` see a fixed-length
descriptor vector, so they can only reason about *aggregated* chemistry.  A
crystal graph keeps the actual connectivity - which atom bonds to which, at what
distance - and learns its own representation.  On matbench the two families land
in a similar accuracy range, so the interesting question is not "which wins" but
"how much data does each need".

Implementation notes
--------------------
* Nodes are element indices into a vocabulary; the model embeds them.  Storing
  one-hot vectors instead would cost ~360 MB for 25k crystals.
* Edges carry the **raw bond distance only**; the Gaussian basis is expanded
  inside ``forward``.  Storing 32-dim edge features would cost ~1.5 GB.
* Graphs are batched by concatenating them into one disconnected graph and
  offsetting ``edge_index``, which is the standard trick and avoids padding.
* Neighbour search uses a 3x3x3 supercell + ``cKDTree``; 8 A cutoff as in the
  original CGCNN paper, capped at ``MAX_NEIGHBORS`` per atom.

Public API
----------
``build_graph``        - one structure dict -> dict of numpy arrays
``GraphDataset``       - list of structure dicts -> cached graphs
``CrystalGCN``         - the torch module
``train_gnn``          - training loop with warm-up, early stopping, snapshots
``predict_gnn``        - batched inference
``predict_from_state`` - inference from a saved ``state_dict`` (epoch snapshots)
"""

from __future__ import annotations

import gc
import time
from typing import Dict, List, Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    TORCH_OK = True
except Exception:                                        # pragma: no cover
    TORCH_OK = False

CUTOFF = 8.0
MAX_NEIGHBORS = 12
N_GAUSS = 32
GAUSS_MIN, GAUSS_MAX = 0.0, 8.0


# --------------------------------------------------------------------------- #
# graph construction
# --------------------------------------------------------------------------- #
def _element_vocab(structs: Sequence[dict]) -> List[str]:
    seen = set()
    for st in structs:
        for site in st.get("sites", []):
            for sp in site.get("species", []):
                seen.add(sp.get("element", "X"))
    return sorted(seen)


def build_graph(struct: dict, vocab: Dict[str, int]) -> Dict[str, np.ndarray]:
    """Crystal graph with an 8 A cutoff, capped at ``MAX_NEIGHBORS`` per atom."""
    from scipy.spatial import cKDTree

    sites = struct.get("sites", [])
    matrix = np.asarray(struct["lattice"]["matrix"], float)
    n = len(sites)
    frac = np.array([s["abc"] for s in sites], float)

    # node indices: for disordered sites take the dominant species
    node_idx = np.zeros(n, dtype=np.int64)
    for i, site in enumerate(sites):
        sps = site.get("species", [])
        if sps:
            best = max(sps, key=lambda s: float(s.get("occu", 1.0)))
            node_idx[i] = vocab.get(best.get("element", "X"), 0)

    shifts = np.array([[i, j, k] for i in (-1, 0, 1)
                       for j in (-1, 0, 1) for k in (-1, 0, 1)], float)
    images = (frac[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    cart = images @ matrix
    center = frac @ matrix

    tree = cKDTree(cart)
    k = min(MAX_NEIGHBORS + 1, len(cart))
    dist, nbr = tree.query(center, k=k, distance_upper_bound=CUTOFF)

    src, dst, dd = [], [], []
    for i in range(n):
        for j in range(k):
            d = dist[i, j]
            if not np.isfinite(d) or d < 1e-6:
                continue
            src.append(i)
            dst.append(int(nbr[i, j]) % n)      # image index -> home atom
            dd.append(d)
    if not src:                                  # isolated atom fallback
        src, dst, dd = [0], [0], [0.0]

    return {
        "node_idx": node_idx,
        "edge_index": np.array([src, dst], dtype=np.int64),
        "edge_dist": np.array(dd, dtype=np.float32),
        "n_nodes": np.array([n], dtype=np.int64),
    }


def build_graphs(structs: Sequence[dict], verbose: bool = True,
                 max_atoms: int = 0) -> tuple[List[Dict[str, np.ndarray]], List[str]]:
    """Build graphs for every structure (optionally skipping very large cells)."""
    vocab_list = _element_vocab(structs)
    vocab = {el: i for i, el in enumerate(vocab_list)}
    graphs = []
    t0 = time.time()
    for i, st in enumerate(structs):
        if max_atoms and len(st.get("sites", [])) > max_atoms:
            graphs.append(None)
            continue
        graphs.append(build_graph(st, vocab))
        if verbose and (i + 1) % 5000 == 0:
            print(f"  graphs {i + 1}/{len(structs)} ({time.time() - t0:.0f}s)",
                  flush=True)
    return graphs, vocab_list


def gaussian_basis(dist: torch.Tensor) -> torch.Tensor:
    """Expand distances to a fixed-width Gaussian basis (CGCNN convention)."""
    centers = torch.linspace(GAUSS_MIN, GAUSS_MAX, N_GAUSS, device=dist.device)
    width = (GAUSS_MAX - GAUSS_MIN) / (N_GAUSS - 1)
    return torch.exp(-0.5 * ((dist.unsqueeze(-1) - centers) / width) ** 2)


# --------------------------------------------------------------------------- #
# dataset / collate
# --------------------------------------------------------------------------- #
if TORCH_OK:

    class GraphDataset(Dataset):
        """Holds pre-built graphs plus targets; collate concatenates them."""

        def __init__(self, graphs: List[Dict[str, np.ndarray]], targets: np.ndarray):
            self.graphs = graphs
            self.targets = np.asarray(targets, float)

        def __len__(self) -> int:
            return len(self.graphs)

        def __getitem__(self, i):
            return self.graphs[i], self.targets[i]


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
if TORCH_OK:

    class GraphConv(nn.Module):
        """Gated message passing, eq. (4)-(5) of Xie & Grossman (2018)."""

        def __init__(self, hidden: int, edge_dim: int, dropout: float = 0.0):
            super().__init__()
            self.fc_msg = nn.Linear(2 * hidden + edge_dim, hidden)
            self.fc_gate = nn.Linear(2 * hidden + edge_dim, hidden)
            self.bn = nn.BatchNorm1d(hidden)
            self.dropout = dropout

        def forward(self, h, edge_index, edge_attr):
            src, dst = edge_index[0], edge_index[1]
            pair = torch.cat([h[src], h[dst], edge_attr], dim=-1)
            msg = F.softplus(self.fc_msg(pair))
            gate = torch.sigmoid(self.fc_gate(pair))
            out = torch.zeros_like(h)
            out.index_add_(0, dst, msg * gate)
            h = h + out
            h = self.bn(h)
            h = F.softplus(h)
            return F.dropout(h, p=self.dropout, training=self.training)

    class CrystalGCN(nn.Module):
        """Embedding -> N gated conv layers -> mean+max pooling -> MLP head."""

        def __init__(self, n_elements: int, hidden: int = 128, n_conv: int = 3,
                     dropout: float = 0.05):
            super().__init__()
            self.embed = nn.Embedding(n_elements, hidden)
            self.convs = nn.ModuleList(
                [GraphConv(hidden, N_GAUSS, dropout) for _ in range(n_conv)])
            self.head = nn.Sequential(
                nn.Linear(2 * hidden, hidden), nn.Softplus(),
                nn.Dropout(dropout), nn.Linear(hidden, 1))

        def forward(self, node_idx, edge_index, edge_dist, graph_id):
            """``graph_id`` is a per-node long tensor with the crystal index."""
            h = self.embed(node_idx)
            e = gaussian_basis(edge_dist)
            for conv in self.convs:
                h = conv(h, edge_index, e)

            n_graph = int(graph_id.max().item()) + 1
            n_atoms = h.shape[0]
            sums = h.new_zeros((n_graph, h.shape[1]))
            sums.index_add_(0, graph_id, h)
            counts = h.new_zeros(n_graph).index_add_(
                0, graph_id, h.new_ones(n_atoms))
            mean = sums / counts.clamp(min=1.0).unsqueeze(-1)

            # max pooling per crystal
            mx = h.new_full((n_graph, h.shape[1]), -1e9)
            mx.index_reduce_(0, graph_id, h, "amax", include_self=True)
            pooled = torch.cat([mean, mx], dim=-1)
            return self.head(pooled).squeeze(-1)


def _collate_with_ids(batch):
    """Collate graphs into one disconnected graph.

    Returns ``(node_idx, edge_index, edge_dist, graph_id, target)`` so that
    ``model(*batch[:4])`` is a valid forward call.
    """
    node_idx, edge_index, edge_dist, target, graph_id = [], [], [], [], []
    offset = 0
    for gid, (g, y) in enumerate(batch):
        n = int(g["n_nodes"][0])
        node_idx.append(torch.from_numpy(g["node_idx"]).long())
        edge_index.append(torch.from_numpy(g["edge_index"]).long() + offset)
        edge_dist.append(torch.from_numpy(g["edge_dist"]))
        graph_id.append(torch.full((n,), gid, dtype=torch.long))
        target.append(float(y))
        offset += n
    return (torch.cat(node_idx), torch.cat(edge_index, dim=1),
            torch.cat(edge_dist), torch.cat(graph_id),
            torch.tensor(target, dtype=torch.float32))


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def _lr_lambda(warmup_epochs: int, total_epochs: int, floor: float = 0.01):
    """Constant LR during warm-up, then cosine decay to ``floor`` x base.

    The schedule is *deliberately* not a plain cosine over the whole run.  A
    cosine annealed over N epochs is not a prefix of one annealed over 2N, so a
    short run and a long run would differ in two ways at once (budget *and*
    learning-rate history) and the comparison would be uninterpretable.  With a
    flat warm-up the first ``warmup_epochs`` epochs of any run are identical, so
    an epoch-10 snapshot is literally "what a 10-epoch budget buys" and can be
    compared against the converged model without an asterisk.
    """

    def fn(epoch: int) -> float:
        if epoch < warmup_epochs:
            return 1.0
        span = max(total_epochs - warmup_epochs, 1)
        t = min((epoch - warmup_epochs) / span, 1.0)
        return floor + (1.0 - floor) * 0.5 * (1.0 + float(np.cos(np.pi * t)))

    return fn


def train_gnn(graphs_train, y_train, graphs_val, y_val, n_elements: int,
              epochs: int = 30, batch_size: int = 64, lr: float = 1e-3,
              hidden: int = 128, n_conv: int = 3, seed: int = 0,
              verbose: bool = True, warmup_epochs: int = 0,
              patience: int = 0, snapshot_epochs: Sequence[int] = (),
              snapshots: dict | None = None) -> tuple:
    """Train the CGCNN; returns ``(model, history)``.

    ``patience`` enables early stopping, but only *after* the warm-up phase:
    during the flat-LR warm-up a plateau is expected and stopping there would
    exit before the annealing that actually produces the final gain.

    ``snapshot_epochs`` + ``snapshots`` keep a copy of the weights at chosen
    epochs.  The caller uses them to price a shorter compute budget on the same
    test set instead of quoting a number from a different run.
    """
    if not TORCH_OK:
        raise RuntimeError("torch is not available in this interpreter")

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CrystalGCN(n_elements, hidden=hidden, n_conv=n_conv)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, _lr_lambda(warmup_epochs, epochs))

    train_loader = DataLoader(GraphDataset(graphs_train, y_train),
                              batch_size=batch_size, shuffle=True,
                              collate_fn=_collate_with_ids)
    val_loader = DataLoader(GraphDataset(graphs_val, y_val),
                            batch_size=256, shuffle=False,
                            collate_fn=_collate_with_ids)

    history = {"epoch": [], "train_mae": [], "val_mae": [], "lr": [],
               "epoch_seconds": []}
    best_state, best_val, best_epoch = None, np.inf, -1
    stopped_early = False

    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        total, seen = 0.0, 0
        for node_idx, edge_index, edge_dist, graph_id, target in train_loader:
            opt.zero_grad()
            pred = model(node_idx, edge_index, edge_dist, graph_id)
            loss = F.l1_loss(pred, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss) * len(target)
            seen += len(target)
        train_mae = total / max(seen, 1)

        val_mae = _eval_mae(model, val_loader)
        history["epoch"].append(ep)
        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_mae)
        history["lr"].append(float(opt.param_groups[0]["lr"]))
        history["epoch_seconds"].append(time.time() - t0)
        if val_mae < best_val:
            best_val, best_epoch = val_mae, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if snapshots is not None and ep in snapshot_epochs:
            snapshots[ep] = {k: v.clone() for k, v in model.state_dict().items()}
        sched.step()
        if verbose:
            print(f"  epoch {ep:3d}  train {train_mae:.3f}  val {val_mae:.3f}  "
                  f"lr {opt.param_groups[0]['lr']:.2e}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
        # The per-batch activation tensors are large (a 128-graph batch expands
        # ~60k edges to a 32-dim basis), and CPython's refcounting does not
        # always return them to the OS.  Releasing explicitly keeps the resident
        # set flat over a long run, which matters on machines with < 8 GB free.
        gc.collect()

        # Early stopping is gated on the warm-up: a flat-LR plateau is expected,
        # and quitting there would skip the annealing that delivers the gain.
        if patience and ep > warmup_epochs and (ep - best_epoch) >= patience:
            stopped_early = True
            if verbose:
                print(f"  early stop: no improvement for {patience} epochs "
                      f"after warm-up (best epoch {best_epoch})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_epoch"] = int(best_epoch)
    history["best_val"] = float(best_val)
    history["stopped_early"] = stopped_early
    history["epochs_run"] = len(history["epoch"])
    if verbose:
        print(f"  best val MAE {best_val:.3f} eV at epoch {best_epoch} "
              f"({len(history['epoch'])} epochs run)")
    return model, history


def _eval_mae(model, loader) -> float:
    model.eval()
    total, seen = 0.0, 0
    with torch.no_grad():
        for node_idx, edge_index, edge_dist, graph_id, target in loader:
            pred = model(node_idx, edge_index, edge_dist, graph_id)
            total += float(F.l1_loss(pred, target)) * len(target)
            seen += len(target)
    return total / max(seen, 1)


def predict_gnn(model, graphs, batch_size: int = 256) -> np.ndarray:
    """Batched inference; returns gaps clipped at zero."""
    if not TORCH_OK:
        raise RuntimeError("torch is not available in this interpreter")
    model.eval()
    loader = DataLoader(GraphDataset(graphs, np.zeros(len(graphs))),
                        batch_size=batch_size, shuffle=False,
                        collate_fn=_collate_with_ids)
    out = []
    with torch.no_grad():
        for node_idx, edge_index, edge_dist, graph_id, _ in loader:
            out.append(model(node_idx, edge_index, edge_dist, graph_id).numpy())
    return np.clip(np.concatenate(out), 0.0, None)


def predict_from_state(state: dict, graphs, n_elements: int, hidden: int = 96,
                       n_conv: int = 3, batch_size: int = 256) -> np.ndarray:
    """Inference from a saved ``state_dict``, rebuilding the module around it.

    Used to price an epoch snapshot on the test set: the alternative would be to
    keep several live models resident, and each one holds its own Adam state.
    """
    model = CrystalGCN(n_elements, hidden=hidden, n_conv=n_conv)
    model.load_state_dict(state)
    return predict_gnn(model, graphs, batch_size=batch_size)
