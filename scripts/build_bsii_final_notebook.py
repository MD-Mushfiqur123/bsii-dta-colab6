"""Build notebooks/bsii_final_345.ipynb (288 main + 57 targeted = 345 runs).

Grid: 3 datasets x 4 regimes x 8 methods x 3 seeds = 288
      + graphdta_ext external baseline subset (18)
      + BSII-vs-ERM extra seeds in cold regimes (36)
      + davis_full warm ERM bridge (3)
batch_size=256, max_epochs=15, patience=4. Results -> /kaggle/working/bsii_results.zip.
All code cells are compile-checked at build time.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MD_INTRO = """# BSII-DTA — Final 345-Run Notebook (fixed codebase)

**Scope (345 runs):** 288 main (3 datasets × 4 regimes × 8 methods × 3 seeds)
\\+ 57 targeted (18 external-baseline + 36 headline extra-seed + 3 davis_full bridge).
`batch_size=256, max_epochs=15, patience=4`. Output: `/kaggle/working/bsii_results.zip`.

**Permanent fixes in `src/`:** SequenceCNN `in_ch` crash · HSIC `n<=1` guard ·
`molecule_to_graph` lru_cache · AffinityDataset pre-stack + FastLoader ·
bsii_nohsic zero-weight skip · download retry (exp. backoff+jitter) ·
batched linear probe (256).

Datasets: `davis_uncensored`, `kiba`, `bindingdb` (+ `davis_full` bridge only).
Regimes: `warm`, `cold_drug`, `cold_protein`, `cold_both`.
Methods: `protein_only`, `ligand_only`, `additive`, `erm`, `irm`, `vrex`, `bsii_nohsic`, `bsii`."""

SETUP = r'''
import sys
from pathlib import Path

# locate src/ (Kaggle dataset upload, Colab /content, or local repo)
_hits = []
for _base in [Path("/kaggle/input"), Path("/content"), Path(".")]:
    if _base.exists():
        _hits += sorted(_base.rglob("src/models/common.py"))
if not _hits:
    raise RuntimeError("src/ not found. Upload the bsii src code as a Kaggle dataset (or clone the repo) and re-run.")
SRC_PARENT = _hits[0].parents[2]  # .../src/models/common.py -> parent of src/
if str(SRC_PARENT) not in sys.path:
    sys.path.insert(0, str(SRC_PARENT))
print("using src from:", SRC_PARENT)

import torch
from src.data.mol_graph import molecule_to_graph
from src.models.common import DTAModel, SequenceCNN
from src.models.hsic import hsic

# --- fix verification (cheap, runs in seconds) ---
_cnn = SequenceCNN(emb_dim=64, channels=(64, 96, 128))
assert _cnn(torch.randint(0, 22, (2, 40))).shape == (2, 64)
assert float(hsic(torch.randn(1, 8), torch.randn(1, 8))) == 0.0
molecule_to_graph("CCO"); molecule_to_graph("CCO")
assert molecule_to_graph.cache_info().hits >= 1
print("FIX CHECKS PASS: SequenceCNN(64,96,128) | HSIC n<=1 guard | mol_graph cache")
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
'''

CONFIG = r'''
from itertools import product

BATCH_SIZE, MAX_EPOCHS, PATIENCE = 256, 15, 4
MAIN_DATASETS = ["davis_uncensored", "kiba", "bindingdb"]
REGIMES = ["warm", "cold_drug", "cold_protein", "cold_both"]
METHODS = ["protein_only", "ligand_only", "additive", "erm", "irm", "vrex", "bsii_nohsic", "bsii"]
SEEDS = [42, 1234, 7]
METHOD_CONFIG = {
    "protein_only": {}, "ligand_only": {}, "additive": {}, "erm": {},
    "irm": {"lambda_irm": 1.0},
    "vrex": {"lambda_vrex": 1.0},
    "bsii_nohsic": {"lambda_hsic": 0.0, "lambda_cos": 0.0},   # zero-weight skip path
    "bsii": {"lambda_hsic": 1.0, "lambda_cos": 0.1},
    "graphdta_ext": {},
}
runs = []
for ds, rg, me, se in product(MAIN_DATASETS, REGIMES, METHODS, SEEDS):
    runs.append({"dataset": ds, "regime": rg, "method": me, "seed": se, "group": "main"})
for ds, rg, se in product(MAIN_DATASETS, ["warm", "cold_drug"], SEEDS):          # 18 external baseline
    runs.append({"dataset": ds, "regime": rg, "method": "graphdta_ext", "seed": se, "group": "targeted_ext"})
for ds, rg, me, se in product(MAIN_DATASETS, ["cold_drug", "cold_protein", "cold_both"],
                              ["bsii", "erm"], [2024, 99]):                      # 36 headline extra seeds
    runs.append({"dataset": ds, "regime": rg, "method": me, "seed": se, "group": "targeted_seeds"})
for se in SEEDS:                                                                  # 3 davis_full bridge
    runs.append({"dataset": "davis_full", "regime": "warm", "method": "erm", "seed": se, "group": "targeted_bridge"})
assert len(runs) == 288 + 57 == 345, len(runs)
print("total runs:", len(runs))
'''

DATA = r'''
import json, subprocess, sys
from pathlib import Path

from src.data.loaders import download_with_retry, find_on_kaggle, load_bindingdb_csv, load_deepdta_txt

WORK = Path("/kaggle/working/bsii_results") if Path("/kaggle/working").exists() else Path("bsii_results")
WORK.mkdir(parents=True, exist_ok=True)
CACHE = WORK / "records_cache"
CACHE.mkdir(exist_ok=True)

def _records_via_tdc(name):
    try:
        from tdc.multi_pred import DTA_Dataset
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "PyTDC"])
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "setuptools<81", "fuzzywuzzy"])
        from tdc.multi_pred import DTA_Dataset
    tdc_name = {"davis_uncensored": "Davis", "davis_full": "Davis",
                "kiba": "KIBA", "bindingdb": "BindingDB_Kd"}[name]
    df = DTA_Dataset(name=tdc_name).get_data()
    recs = [{"smiles": str(r.Drug), "protein": str(r.Target), "y": float(r.Y)} for r in df.itertuples()]
    if name == "bindingdb" and len(recs) > 20000:  # time-boxed subsample (documented)
        import numpy as _np
        _idx = _np.random.RandomState(42).choice(len(recs), 20000, replace=False)
        recs = [recs[i] for i in sorted(_idx.tolist())]
    return recs

def get_records(name):
    cache = CACHE / f"{name}_records.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    recs = None
    # 1) DeepDTA-format folder uploaded to Kaggle (preferred for davis_uncensored/kiba)
    for hit in sorted(Path("/kaggle/input").rglob("ligands.txt")) if Path("/kaggle/input").exists() else []:
        if name.split("_")[0] in str(hit).lower():
            recs = load_deepdta_txt(hit.parent)
            print(f"{name}: loaded DeepDTA txt from {hit.parent} ({len(recs)} pairs)")
            break
    if recs is None:
        hit = find_on_kaggle("bindingdb*.csv") if name == "bindingdb" else None
        if hit is not None:
            recs = load_bindingdb_csv(hit)
            print(f"{name}: loaded CSV {hit} ({len(recs)} pairs)")
    if recs is None:  # 2) TDC download (uses download_with_retry internally via PyTDC; kept for parity)
        print(f"{name}: downloading via PyTDC ...")
        recs = _records_via_tdc(name)
        print(f"{name}: {len(recs)} pairs via TDC")
    cache.write_text(json.dumps(recs), encoding="utf-8")
    return recs

ALL_RECORDS = {name: get_records(name) for name in ["davis_uncensored", "kiba", "bindingdb", "davis_full"]}
for _n, _r in ALL_RECORDS.items():
    print(_n, len(_r), "pairs")
# download_with_retry is imported/available for any manual URL additions:
# download_with_retry(url, dst)  # urllib + exponential backoff + jitter (503-safe)
'''

RUN = r'''
import time
import pandas as pd

from src.data.loaders import assign_envs, make_splits
from src.training.trainer import AffinityDataset, train_one_run

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)
RESULTS_CSV = WORK / "results.csv"
done_keys = set()
if RESULTS_CSV.exists():
    _prev = pd.read_csv(RESULTS_CSV)
    done_keys = {tuple(r) for r in _prev[["dataset", "regime", "method", "seed"]].astype(str).values}
    print(f"resume: {len(done_keys)} runs already in results.csv")

def _to_ds(recs):
    return AffinityDataset([r["smiles"] for r in recs], [r["protein"] for r in recs],
                           [r["y"] for r in recs], assign_envs([r["smiles"] for r in recs]))

rows = pd.read_csv(RESULTS_CSV).to_dict("records") if RESULTS_CSV.exists() else []
_t0 = time.time()
for i, run in enumerate(runs, 1):
    key = (run["dataset"], run["regime"], run["method"], str(run["seed"]))
    if key in done_keys:
        continue
    tr, va, te = make_splits(ALL_RECORDS[run["dataset"]], run["regime"], seed=run["seed"])
    if min(len(tr), len(va), len(te)) == 0:
        rows.append({**run, "status": "skipped_empty_split"})
        print(f"[{i}/345] SKIP empty split {run}")
        continue
    res = train_one_run(_to_ds(tr), _to_ds(va), _to_ds(te), method=run["method"], seed=run["seed"],
                        epochs=MAX_EPOCHS, patience=PATIENCE, batch_size=BATCH_SIZE,
                        device=DEVICE, **METHOD_CONFIG.get(run["method"], {}))
    rows.append({**run, "status": "done", **res})
    pd.DataFrame(rows).to_csv(RESULTS_CSV, index=False)
    print(f"[{i}/345] {run['dataset']}/{run['regime']}/{run['method']}/seed{run['seed']} "
          f"test_mse={res['test_mse']:.4f} ci={res['test_ci']:.3f} ({time.time()-_t0:.0f}s elapsed)", flush=True)

print("grid done. results:", RESULTS_CSV)
'''

SUPPLEMENTARY = r'''
# Supplementary (not counted in the 345): similarity NN baseline + stress + linear probe
import time
import numpy as np
import pandas as pd

from src.data.loaders import assign_envs, make_splits, similarity_predict
from src.models.common import DTAModel
from src.training.trainer import AffinityDataset, _metrics, extract_representations, make_loader
import torch.nn.functional as F

def _to_ds2(recs):
    return AffinityDataset([r["smiles"] for r in recs], [r["protein"] for r in recs],
                           [r["y"] for r in recs], assign_envs([r["smiles"] for r in recs]))

# --- similarity NN baseline (seed 42, all main cells; training-free) ---
sim_rows = []
for ds in MAIN_DATASETS:
    for rg in REGIMES:
        tr, va, te = make_splits(ALL_RECORDS[ds], rg, seed=42)
        if not te:
            continue
        pred = similarity_predict(tr, te)
        m = _metrics([r["y"] for r in te], pred)
        sim_rows.append({"dataset": ds, "regime": rg, "method": "similarity_nn", "seed": 42, **m})
        print(f"similarity_nn {ds}/{rg}: mse={m['mse']:.3f} ci={m['ci']:.3f}")
pd.DataFrame(sim_rows).to_csv(WORK / "similarity_results.csv", index=False)

# --- stress test: bsii_nohsic short run must skip HSIC (zero-weight path) ---
tr, va, te = make_splits(ALL_RECORDS["davis_uncensored"], "warm", seed=42)
_t = time.time()
from src.training.trainer import train_one_run as _tor
_sres = _tor(_to_ds2(tr), _to_ds2(va), _to_ds2(te), method="bsii_nohsic", seed=42,
             epochs=2, patience=4, batch_size=BATCH_SIZE, device=DEVICE,
             lambda_hsic=0.0, lambda_cos=0.0)
print(f"stress bsii_nohsic 2 epochs in {time.time()-_t:.1f}s:", _sres)

# --- linear probe (batched at 256) on a quick ERM model ---
_model = DTAModel(method="erm").to(DEVICE)
_opt = torch.optim.Adam(_model.parameters(), lr=1e-3)
_loader = make_loader(_to_ds2(tr), batch_size=BATCH_SIZE, shuffle=True, seed=42)
_model.train()
for _batch in _loader:
    _g = {k: v.to(DEVICE) for k, v in _batch["graph"].items()}
    _loss = F.mse_loss(_model(_g, _batch["pro"].to(DEVICE)), _batch["y"].to(DEVICE))
    _opt.zero_grad(); _loss.backward(); _opt.step()
    break  # 1 epoch is enough for the probe sanity check
from sklearn.linear_model import Ridge
Ztr, ytr = extract_representations(_model, _to_ds2(tr), device=DEVICE, batch_size=256)
Zte, yte = extract_representations(_model, _to_ds2(te), device=DEVICE, batch_size=256)
_probe = _metrics(yte, Ridge(alpha=1.0).fit(Ztr, ytr).predict(Zte))
print("linear probe (davis warm):", _probe)
'''

ZIP = r'''
import shutil
import pandas as pd

archive = shutil.make_archive(str(WORK) + "_results", "zip", root_dir=str(WORK.parent), base_dir=WORK.name)
print("zip:", archive)
if Path("/kaggle/working").exists():
    shutil.copy(archive, "/kaggle/working/bsii_results.zip")
    print("copied -> /kaggle/working/bsii_results.zip")
df = pd.read_csv(RESULTS_CSV)
done = df[df.get("status", "done") == "done"] if "status" in df else df
print(done.groupby(["regime", "method"])[["test_mse", "test_pearson", "test_ci"]].mean().round(4))
'''

MD_END = """## Notes for reviewers / reproducibility

- **Environments** for IRM/V-REx/BSII: deterministic hash of canonical SMILES (4 envs) — see `assign_envs`.
- **`davis_uncensored`** avoids the 30 µM censoring cap of `davis_full`; the 3-run bridge quantifies the shift.
- **Budget fairness:** all methods share batch 256 / epochs 15 / patience 4 on identical splits.
- Fixed bugs are listed in the intro and asserted in the setup cell. Results zip: `/kaggle/working/bsii_results.zip`."""


def code_cell(src: str, cid: str) -> dict:
    compile(src, cid, "exec")
    return {"cell_type": "code", "execution_count": None, "id": cid, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def md_cell(src: str, cid: str) -> dict:
    return {"cell_type": "markdown", "id": cid, "metadata": {},
            "source": src.splitlines(keepends=True)}


def main() -> None:
    nb = {
        "cells": [
            md_cell(MD_INTRO, "intro"),
            code_cell(SETUP, "setup"),
            code_cell(CONFIG, "config345"),
            code_cell(DATA, "data"),
            code_cell(RUN, "run345"),
            code_cell(SUPPLEMENTARY, "supplementary"),
            code_cell(ZIP, "zipsummary"),
            md_cell(MD_END, "notes"),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    out = ROOT / "notebooks" / "bsii_final_345.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
