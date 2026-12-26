"""Dataset download (retry), DeepDTA-format loaders and split builders.

FIX (download retry): GitHub sometimes answers 503 (Backend.max_conn) on
raw file downloads. download_with_retry uses urllib with a browser
User-Agent, exponential backoff + jitter, and validates nothing is
downloaded half-way before returning.
"""
import csv
import hashlib
import json
import random
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np


def download_with_retry(url: str, dst, tries: int = 6, timeout: int = 60) -> Path:
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_exc = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (BSII-DTA)"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(dst, "wb") as f:
                shutil.copyfileobj(resp, f)
            if dst.stat().st_size == 0:
                raise RuntimeError(f"empty download from {url}")
            return dst
        except Exception as exc:  # HTTPError 503 etc. -> retry with backoff
            last_exc = exc
            if attempt == tries - 1:
                break
            time.sleep(min(60, 2 ** attempt) + random.uniform(0, 1))
    raise RuntimeError(f"download failed after {tries} tries: {url} ({last_exc!r})")


def find_on_kaggle(name: str):
    """Locate a dataset folder/file under /kaggle/input (if present)."""
    root = Path("/kaggle/input")
    if not root.exists():
        return None
    hits = sorted(root.rglob(name))
    return hits[0] if hits else None


def load_deepdta_txt(folder) -> list:
    """DeepDTA/GraphDTA format: ligands(_can).txt {id: SMILES}, proteins.txt
    {id: seq}, Y affinity matrix (rows=drugs, cols=proteins). Y may be a
    whitespace text file (Y.txt) or a pickled ndarray (Y, GraphDTA style).
    Row/column order follows JSON file order (OrderedDict), matching how
    GraphDTA/DeepDTA build the matrix - NOT lexicographic key sorting.
    Returns [{'smiles':..., 'protein':..., 'y': float}, ...] for finite pairs.
    """
    from collections import OrderedDict
    folder = Path(folder)
    lig_path = folder / "ligands.txt"
    if not lig_path.exists():
        lig_path = folder / "ligands_can.txt"
    ligands = json.loads(lig_path.read_text(encoding="utf-8"), object_pairs_hook=OrderedDict)
    proteins = json.loads((folder / "proteins.txt").read_text(encoding="utf-8"), object_pairs_hook=OrderedDict)
    y_path = folder / "Y.txt"
    if y_path.exists():
        Y = np.loadtxt(str(y_path))
    else:
        y_path = folder / "Y"
        try:
            import pickle as _pickle
            with open(y_path, "rb") as _fh:
                Y = _pickle.load(_fh, encoding="latin1")
        except Exception:
            Y = np.load(str(y_path), allow_pickle=True)
    Y = np.asarray(Y, dtype=float)
    if Y.shape == (len(proteins), len(ligands)) and Y.shape != (len(ligands), len(proteins)):
        Y = Y.T
    if Y.shape != (len(ligands), len(proteins)):
        raise ValueError(f"Y shape {Y.shape} does not match ligands x proteins {(len(ligands), len(proteins))}")
    drug_ids = list(ligands.keys())
    prot_ids = list(proteins.keys())
    records = []
    for i, did in enumerate(drug_ids):
        for j, pid in enumerate(prot_ids):
            if i < Y.shape[0] and j < Y.shape[1] and np.isfinite(Y[i, j]):
                records.append({"smiles": ligands[did], "protein": proteins[pid],
                                "y": float(Y[i, j])})
    return records


def load_bindingdb_csv(path) -> list:
    """BindingDB/TDC-style CSV with flexible column names -> records."""
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cols = {c.lower().strip(): c for c in reader.fieldnames}
        def pick(*names):
            for n in names:
                if n in cols:
                    return cols[n]
            raise KeyError(f"none of {names} in {reader.fieldnames}")
        c_smi = pick("smiles", "canonical_smiles", "drug", "drug_smiles", "molecule sequence")
        c_seq = pick("target sequence", "protein sequence", "sequence", "target_seq", "target", "protein")
        c_y = pick("affinity", "binding affinity", "label", "y", "pic50", "pkd", "ki", "kd")
        records = []
        for row in reader:
            try:
                y = float(row[c_y])
            except (TypeError, ValueError):
                continue
            if row[c_smi] and row[c_seq]:
                records.append({"smiles": row[c_smi], "protein": row[c_seq], "y": y})
    return records


def assign_envs(smiles_list, n_env: int = 4) -> np.ndarray:
    """Deterministic environments from canonical SMILES hash (stable across runs)."""
    from rdkit import Chem
    envs = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        can = Chem.MolToSmiles(mol) if mol is not None else smi
        h = int(hashlib.md5(can.encode()).hexdigest()[:8], 16)
        envs.append(h % n_env)
    return np.asarray(envs, dtype=np.int64)


def _group_split(records, key, seed: int, fracs=(0.8, 0.1, 0.1)):
    groups = sorted({r[key] for r in records})
    rng = np.random.RandomState(seed)
    rng.shuffle(groups)
    n1 = int(len(groups) * fracs[0])
    n2 = int(len(groups) * fracs[1])
    return set(groups[:n1]), set(groups[n1:n1 + n2]), set(groups[n1 + n2:])


def make_splits(records: list, regime: str, seed: int = 42):
    """Return (train, val, test) record lists for warm / cold_* regimes."""
    n = len(records)
    rng = np.random.RandomState(seed)
    if regime == "warm":
        idx = rng.permutation(n)
        ntr, nva = int(0.8 * n), int(0.1 * n)
        te, va, tr = idx[:n - ntr - nva], idx[n - ntr - nva:n - ntr], idx[n - ntr:]
        return [records[i] for i in tr], [records[i] for i in va], [records[i] for i in te]
    if regime == "cold_drug":
        tr_g, va_g, te_g = _group_split(records, "smiles", seed)
    elif regime == "cold_protein":
        tr_g, va_g, te_g = _group_split(records, "protein", seed)
    elif regime == "cold_both":
        d_tr, d_va, d_te = _group_split(records, "smiles", seed)
        p_tr, p_va, p_te = _group_split(records, "protein", seed)
        train = [r for r in records if r["smiles"] in d_tr and r["protein"] in p_tr]
        val = [r for r in records if r["smiles"] in d_va and r["protein"] in p_va]
        test = [r for r in records if r["smiles"] in d_te and r["protein"] in p_te]
        if len(test) < 50:  # sparse observed-pair matrices: widen test corner
            test = [r for r in records if r["smiles"] in d_te and r["protein"] in (p_te | p_va)]
        if train and val and test:
            return train, val, test
        raise RuntimeError(f"cold_both split degenerate (train={len(train)}, val={len(val)}, test={len(test)})")
    else:
        raise ValueError(f"unknown regime {regime}")
    key = "smiles" if regime == "cold_drug" else "protein"
    train = [r for r in records if r[key] in tr_g]
    val = [r for r in records if r[key] in va_g]
    test = [r for r in records if r[key] in te_g]
    return train, val, test


def similarity_predict(train_records: list, test_records: list) -> np.ndarray:
    """Nearest-neighbour baseline: same-protein drug with max Morgan Tanimoto."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    def fp(smi):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return np.zeros(2048, dtype=np.int8)
        return np.asarray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048), dtype=np.int8)

    by_protein = {}
    global_mean_by_drug = {}
    all_y = [r["y"] for r in train_records]
    fallback = float(np.mean(all_y)) if all_y else 0.0
    drug_fps = {}
    drug_y_sum, drug_y_cnt = {}, {}
    for r in train_records:
        if r["smiles"] not in drug_fps:
            drug_fps[r["smiles"]] = fp(r["smiles"])
        by_protein.setdefault(r["protein"], []).append(r)
        drug_y_sum[r["smiles"]] = drug_y_sum.get(r["smiles"], 0.0) + r["y"]
        drug_y_cnt[r["smiles"]] = drug_y_cnt.get(r["smiles"], 0) + 1
    for smi in drug_y_sum:
        global_mean_by_drug[smi] = drug_y_sum[smi] / drug_y_cnt[smi]

    preds = []
    for r in test_records:
        cand = by_protein.get(r["protein"])
        if not cand:
            preds.append(global_mean_by_drug.get(r["smiles"], fallback))
            continue
        q = fp(r["smiles"])
        best_y, best_sim = fallback, -1.0
        for c in cand:
            cf = drug_fps[c["smiles"]]
            inter = float(np.dot(q, cf))
            union = float(q.sum() + cf.sum() - inter)
            sim = inter / union if union > 0 else 0.0
            if sim > best_sim:
                best_sim, best_y = sim, c["y"]
        preds.append(best_y)
    return np.asarray(preds, dtype=float)
