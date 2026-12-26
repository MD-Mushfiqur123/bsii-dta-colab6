"""Dataset, FastLoader, penalties and train_one_run.

FIXES applied here:
- AffinityDataset pre-stacks tokenized proteins / targets / env ids in
  __init__ and make_loader uses FastLoader (vectorized tensor slicing per
  batch) instead of per-item DataLoader collation on CPU.
- train_one_run: for bsii when lambda_hsic == 0.0 and lambda_cos == 0.0
  (the bsii_nohsic ablation) the decoupled-z HSIC/cosine computation is
  skipped entirely (zero-weight skip) — previously it paid the full HSIC
  cost for a zero-weighted term every step.
"""
import copy
import random

import numpy as np
import torch
import torch.nn.functional as F

from src.data.mol_graph import FEATURE_DIM, molecule_to_graph
from src.models.common import DTAModel, tokenize_protein
from src.models.hsic import cosine_penalty, hsic


# ---------------------------------------------------------------- dataset
class AffinityDataset:
    """Pre-stacked in-memory dataset (no per-item tokenization at train time)."""

    def __init__(self, smiles_list, protein_seqs, y, envs=None, max_len: int = 1000):
        self._smi_all = list(smiles_list)
        seqs = list(protein_seqs)
        self.n = len(self._smi_all)
        if len(seqs) != self.n or len(y) != self.n:
            raise ValueError("smiles/proteins/y length mismatch")
        self.max_len = max_len
        tokenized = [tokenize_protein(s, max_len=max_len) for s in seqs]
        width = max((len(t) for t in tokenized), default=1)
        pro = torch.zeros((self.n, width), dtype=torch.long)
        for i, t in enumerate(tokenized):
            if t:
                pro[i, :len(t)] = torch.tensor(t, dtype=torch.long)
        self._pro_all = pro
        self._y_all = torch.tensor(np.asarray(y, dtype=np.float32))
        if envs is None:
            envs = np.zeros(self.n, dtype=np.int64)
        self._env_all = torch.tensor(np.asarray(envs, dtype=np.int64))

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return molecule_to_graph(self._smi_all[idx]), self._pro_all[idx], self._y_all[idx], self._env_all[idx]


def collate_graphs(smiles_list) -> dict:
    """Pad cached molecular graphs in a batch into tensors."""
    graphs = [molecule_to_graph(s) for s in smiles_list]
    amax = max(g["x"].shape[0] for g in graphs)
    B = len(graphs)
    x = torch.zeros((B, amax, FEATURE_DIM), dtype=torch.float32)
    adj = torch.zeros((B, amax, amax), dtype=torch.float32)
    mask = torch.zeros((B, amax), dtype=torch.float32)
    for i, g in enumerate(graphs):
        a = g["x"].shape[0]
        x[i, :a] = torch.from_numpy(np.asarray(g["x"]))
        adj[i, :a, :a] = torch.from_numpy(np.asarray(g["adj"]))
        mask[i, :a] = 1.0
    return {"x": x, "adj": adj, "mask": mask}


class FastLoader:
    """Vectorized batch slicing (no per-item Python collation bottleneck)."""

    def __init__(self, dataset: AffinityDataset, batch_size: int = 256,
                 shuffle: bool = True, seed: int = 42, drop_last: bool = False):
        self.ds = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

    def __len__(self):
        n = len(self.ds)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self):
        n = len(self.ds)
        if self.shuffle:
            g = torch.Generator().manual_seed(self.seed + self.epoch)
            order = torch.randperm(n, generator=g)
        else:
            order = torch.arange(n)
        self.epoch += 1
        for i in range(0, n, self.batch_size):
            idx = order[i:i + self.batch_size]
            if self.drop_last and len(idx) < self.batch_size:
                break
            idx_list = idx.tolist()
            yield {
                "graph": collate_graphs([self.ds._smi_all[j] for j in idx_list]),
                "pro": self.ds._pro_all[idx],
                "y": self.ds._y_all[idx],
                "env": self.ds._env_all[idx],
            }


def make_loader(dataset, batch_size: int = 256, shuffle: bool = True, seed: int = 42) -> FastLoader:
    return FastLoader(dataset, batch_size=batch_size, shuffle=shuffle, seed=seed)


# ---------------------------------------------------------------- penalties
def _per_env_mse(pred, y, env):
    losses = {}
    for e in torch.unique(env).tolist():
        m = env == e
        if m.sum() >= 1:
            losses[e] = F.mse_loss(pred[m], y[m])
    return losses


def irm_penalty(pred, y, env):
    scale = torch.tensor(1.0, device=pred.device, dtype=pred.dtype, requires_grad=True)
    pen = torch.zeros((), device=pred.device, dtype=pred.dtype)
    for e in torch.unique(env).tolist():
        m = env == e
        if m.sum() < 2:
            continue
        loss_e = ((pred[m] * scale - y[m]) ** 2).mean()
        grad = torch.autograd.grad(loss_e, scale, create_graph=True)[0]
        pen = pen + grad ** 2
    return pen


def vrex_penalty(pred, y, env):
    losses = _per_env_mse(pred, y, env)
    if len(losses) < 2:
        return torch.zeros((), device=pred.device, dtype=pred.dtype)
    stacked = torch.stack(list(losses.values()))
    return stacked.var(unbiased=False)


# ---------------------------------------------------------------- metrics
def concordance_index(y_true, y_pred) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    n = len(y)
    if n < 2:
        return float("nan")
    ranks = {v: i + 1 for i, v in enumerate(sorted(set(p.tolist())))}
    size = len(ranks) + 2
    bit = np.zeros(size, dtype=np.int64)

    def bit_add(i, delta):
        while i < size:
            bit[i] += delta
            i += i & -i

    def bit_sum(i):
        s = 0
        while i > 0:
            s += bit[i]
            i -= i & -i
        return s

    order = np.argsort(-y, kind="mergesort")
    y_s, p_s = y[order], p[order]
    concordant = 0.0
    comparable = 0
    seen = 0
    i = 0
    while i < n:
        j = i
        while j < n and y_s[j] == y_s[i]:
            j += 1
        for k in range(i, j):
            r = ranks[p_s[k]]
            less = bit_sum(r - 1)
            equal = bit_sum(r) - less
            # FIX (Step 5 audit): previous pairs have higher/equal y. A pair is
            # concordant when the higher-y item also has the higher prediction,
            # i.e. previous predictions GREATER than current. The original code
            # counted `less` (discordant), inverting CI (perfect preds gave 0).
            greater = seen - less - equal
            concordant += greater + 0.5 * equal
            comparable += seen
        for k in range(i, j):
            bit_add(ranks[p_s[k]], 1)
            seen += 1
        i = j
    return float(concordant / comparable) if comparable else float("nan")


def _metrics(y_true, y_pred) -> dict:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    mse = float(np.mean((y - p) ** 2))
    pearson = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 and np.std(y) > 0 else float("nan")
    return {"mse": mse, "pearson": pearson, "ci": concordance_index(y, p)}


# ---------------------------------------------------------------- training
def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, loader: FastLoader, device) -> dict:
    model.eval()
    ys, ps = [], []
    for batch in loader:
        graph = {k: v.to(device) for k, v in batch["graph"].items()}
        pred = model(graph, batch["pro"].to(device))
        ys.append(batch["y"].cpu().numpy())
        ps.append(pred.cpu().numpy())
    return _metrics(np.concatenate(ys), np.concatenate(ps))


def train_one_run(train_ds, val_ds, test_ds, method: str, seed: int = 42,
                  epochs: int = 15, patience: int = 4, batch_size: int = 256,
                  device=None, lr: float = 1e-3, weight_decay: float = 1e-4,
                  lambda_irm: float = 1.0, lambda_vrex: float = 1.0,
                  lambda_hsic: float = 1.0, lambda_cos: float = 0.1,
                  feat_dim: int = FEATURE_DIM) -> dict:
    _set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DTAModel(method=method, feat_dim=feat_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_loader = make_loader(train_ds, batch_size=batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(val_ds, batch_size=batch_size, shuffle=False, seed=seed)

    best_val, best_state, bad_epochs = float("inf"), None, 0
    epochs_run = 0
    for epoch in range(epochs):
        epochs_run = epoch + 1
        model.train()
        for batch in train_loader:
            graph = {k: v.to(device) for k, v in batch["graph"].items()}
            pro, y, env = batch["pro"].to(device), batch["y"].to(device), batch["env"].to(device)
            pred, zp, zl = model(graph, pro, return_z=True)
            loss = F.mse_loss(pred, y)
            if method == "irm":
                loss = loss + lambda_irm * irm_penalty(pred, y, env)
            elif method == "vrex":
                loss = loss + lambda_vrex * vrex_penalty(pred, y, env)
            elif method in ("bsii", "bsii_nohsic"):
                # FIX (zero-weight skip): bsii_nohsic has both lambdas == 0.0,
                # so decoupled-z HSIC/cosine is not computed at all.
                if not (lambda_hsic == 0.0 and lambda_cos == 0.0):
                    decoupled_z_pro, decoupled_z_lig = zp, zl
                    loss = loss + lambda_hsic * hsic(decoupled_z_pro, decoupled_z_lig) \
                        + lambda_cos * cosine_penalty(decoupled_z_pro, decoupled_z_lig)
            opt.zero_grad()
            loss.backward()
            opt.step()
        val_mse = evaluate(model, val_loader, device)["mse"]
        if val_mse < best_val - 1e-8:
            best_val, bad_epochs = val_mse, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate(model, make_loader(test_ds, batch_size=batch_size, shuffle=False, seed=seed), device)
    return {"method": method, "seed": seed, "epochs_run": epochs_run,
            "best_val_mse": best_val, **{f"test_{k}": v for k, v in test_metrics.items()}}


@torch.no_grad()
def extract_representations(model, dataset: AffinityDataset, device=None, batch_size: int = 256):
    """FIX (batched linear probe): forward in batches of 256 (no OOM on T4)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    loader = FastLoader(dataset, batch_size=batch_size, shuffle=False, seed=0)
    zs, ys = [], []
    for batch in loader:
        graph = {k: v.to(device) for k, v in batch["graph"].items()}
        _, zp, zl = model(graph, batch["pro"].to(device), return_z=True)
        zs.append(torch.cat([zp, zl], dim=1).cpu().numpy())
        ys.append(batch["y"].cpu().numpy())
    return np.concatenate(zs), np.concatenate(ys)
