"""Shared encoders for the DTA experiment.

FIX (SequenceCNN fatal crash): the original code had `in_ch = ch` inside
the branch-construction loop, so branch i expected the *previous* branch's
channel count as input channels, while forward() feeds every branch the
same emb_dim-channel tensor `x`. With channels=(64, 96, 128) the 3rd block
expected 96 input channels but received emb_dim=64 -> crash on real data
(mocks used channels=(16, 16) and never caught it). Every branch now uses
in_channels=emb_dim directly; there is no `in_ch` variable.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i + 1 for i, aa in enumerate(AA_ALPHABET)}
SEQ_VOCAB_SIZE = 22  # 0 = pad, 1..20 = amino acids, 21 = unknown


def tokenize_protein(seq: str, max_len: int = 1000) -> list:
    return [AA_TO_IDX.get(aa.upper(), 21) for aa in seq[:max_len]]


class SequenceCNN(nn.Module):
    """Parallel multi-kernel CNN over the protein embedding."""

    def __init__(self, vocab_size: int = SEQ_VOCAB_SIZE, emb_dim: int = 64,
                 channels=(64, 96, 128), kernels=(3, 5, 9), dropout: float = 0.1):
        super().__init__()
        self.emb_dim = emb_dim
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.branches = nn.ModuleList()
        for ch, k in zip(channels, kernels):
            self.branches.append(nn.Sequential(
                nn.Conv1d(emb_dim, ch, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(ch),
                nn.ReLU(),
                nn.Dropout(dropout),
            ))
        self.proj = nn.Sequential(
            nn.Linear(sum(channels), emb_dim), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L) token ids -> (B, emb_dim)
        mask = (x != 0).float()                      # (B, L)
        h = self.embedding(x).transpose(1, 2)        # (B, emb_dim, L)
        counts = mask.sum(1).clamp(min=1.0)          # (B,)
        outs = []
        for branch in self.branches:                 # every branch takes emb_dim channels
            o = branch(h)                            # (B, ch, L)
            pooled = (o * mask.unsqueeze(1)).sum(2) / counts.unsqueeze(1)
            outs.append(pooled)
        return self.proj(torch.cat(outs, dim=1))


class GraphEncoder(nn.Module):
    """Simple GCN over batched padded molecular graphs."""

    def __init__(self, feat_dim: int, emb_dim: int = 64, hidden: int = 64, dropout: float = 0.1):
        super().__init__()
        self.W1 = nn.Linear(feat_dim, hidden)
        self.W2 = nn.Linear(hidden, hidden)
        self.out = nn.Sequential(nn.Linear(hidden, emb_dim), nn.ReLU(), nn.Dropout(dropout))
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _norm_adj(adj: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        a = adj + torch.eye(adj.size(1), device=adj.device).unsqueeze(0)
        a = a * mask.unsqueeze(1) * mask.unsqueeze(2)
        deg = a.sum(-1, keepdim=True).clamp(min=1.0)
        return a / deg

    def forward(self, x: torch.Tensor, adj: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, A, F), adj: (B, A, A), mask: (B, A)
        an = self._norm_adj(adj, mask)
        h = F.relu(torch.bmm(an, self.W1(x))) * mask.unsqueeze(-1)
        h = self.dropout(F.relu(torch.bmm(an, self.W2(h)))) * mask.unsqueeze(-1)
        counts = mask.sum(1).clamp(min=1.0)          # (B,)
        pooled = h.sum(1) / counts.unsqueeze(1)      # (B, hidden)
        return self.out(pooled)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class DTAModel(nn.Module):
    """Protein CNN + ligand GNN with method-specific heads."""

    def __init__(self, method: str = "erm", emb_dim: int = 64, feat_dim: int = 16,
                 vocab_size: int = SEQ_VOCAB_SIZE, dropout: float = 0.1):
        super().__init__()
        self.method = method
        self.protein_enc = SequenceCNN(vocab_size=vocab_size, emb_dim=emb_dim, dropout=dropout)
        self.ligand_enc = GraphEncoder(feat_dim=feat_dim, emb_dim=emb_dim, dropout=dropout)
        self.head_concat = MLP(2 * emb_dim, dropout=dropout)
        self.head_concat_deep = nn.Sequential(          # external-baseline head
            nn.Linear(2 * emb_dim, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 1))
        self.head_pro = MLP(emb_dim, dropout=dropout)
        self.head_lig = MLP(emb_dim, dropout=dropout)
        self.head_add_pro = MLP(emb_dim, dropout=dropout)
        self.head_add_lig = MLP(emb_dim, dropout=dropout)

    def forward(self, graph: dict, pro: torch.Tensor, return_z: bool = False):
        zp = self.protein_enc(pro)
        zl = self.ligand_enc(graph["x"], graph["adj"], graph["mask"])
        if self.method == "protein_only":
            pred = self.head_pro(zp)
        elif self.method == "ligand_only":
            pred = self.head_lig(zl)
        elif self.method == "additive":
            pred = self.head_add_pro(zp) + self.head_add_lig(zl)
        elif self.method == "graphdta_ext":
            pred = self.head_concat_deep(torch.cat([zp, zl], dim=1)).squeeze(-1)
        else:  # erm, irm, vrex, bsii, bsii_nohsic
            pred = self.head_concat(torch.cat([zp, zl], dim=1))
        if return_z:
            return pred, zp, zl
        return pred
