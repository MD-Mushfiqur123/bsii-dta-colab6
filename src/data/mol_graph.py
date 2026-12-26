"""SMILES -> molecular graph (atom features + adjacency) for the GNN encoder.

FIX (@functools.lru_cache): GraphDTA re-parsed every SMILES with RDKit on
every epoch (millions of MolFromSmiles calls; bsii_nohsic alone spent
~990 s in DataLoader + RDKit re-parsing). Results are now cached by SMILES,
so each unique molecule is parsed once. NOTE: the returned dict holds the
shared cached arrays — treat them as read-only downstream (copy before
mutating).
"""
import functools

import numpy as np
from rdkit import Chem

FEATURE_DIM = 16


def _atom_features(atom) -> np.ndarray:
    hyb = str(atom.GetHybridization())
    f = np.zeros(FEATURE_DIM, dtype=np.float32)
    f[0] = atom.GetAtomicNum() / 100.0
    f[1] = atom.GetDegree() / 4.0
    f[2] = float(atom.GetFormalCharge())
    f[3] = float(atom.GetIsAromatic())
    f[4] = float(atom.IsInRing())
    f[5] = atom.GetTotalNumHs() / 4.0
    f[6] = float(hyb == "SP")
    f[7] = float(hyb == "SP2")
    f[8] = float(hyb == "SP3")
    f[9] = float(atom.GetAtomicNum() in (7, 8) and atom.GetTotalNumHs() > 0)   # donor-like
    f[10] = float(atom.GetAtomicNum() in (7, 8))                               # acceptor-like
    f[11] = atom.GetMass() / 100.0
    f[12] = float(atom.GetNumRadicalElectrons())
    f[13] = float(atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED)
    f[14] = float(atom.GetTotalValence()) / 4.0
    f[15] = float(atom.IsInRingSize(3) or atom.IsInRingSize(4))
    return f


@functools.lru_cache(maxsize=16384)
def molecule_to_graph(smi: str) -> dict:
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return {"x": np.zeros((1, FEATURE_DIM), dtype=np.float32),
                "adj": np.zeros((1, 1), dtype=np.float32)}
    n = mol.GetNumAtoms()
    x = np.stack([_atom_features(a) for a in mol.GetAtoms()]).astype(np.float32)
    adj = np.zeros((n, n), dtype=np.float32)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adj[i, j] = adj[j, i] = 1.0
    return {"x": x, "adj": adj}
