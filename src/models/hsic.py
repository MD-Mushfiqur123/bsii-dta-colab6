"""HSIC / cosine penalties between protein and ligand representations."""
import torch
import torch.nn.functional as F


def hsic(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Biased HSIC estimator with linear kernels (centered Gram matrices).

    FIX (n <= 1 zero-division guard): with a single-sample last batch the
    original code divided by (n - 1) ** 2 == 0 -> ZeroDivisionError / NaN.
    """
    n = x.shape[0]
    if n <= 1:
        return torch.zeros((), dtype=x.dtype, device=x.device)
    xc = x - x.mean(dim=0, keepdim=True)
    yc = y - y.mean(dim=0, keepdim=True)
    K = xc @ xc.T
    L = yc @ yc.T
    return (K * L).sum() / ((n - 1) ** 2)


def cosine_penalty(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Mean absolute cosine similarity between paired representations."""
    return F.cosine_similarity(a, b, dim=1).abs().mean()
