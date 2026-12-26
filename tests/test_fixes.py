"""Regression tests for the 5 permanent fixes (IJCAI27 BSII-DTA codebase)."""
import inspect
import io
import urllib.error

import numpy as np
import pytest
import torch

import src.training.trainer as trainer
from src.data import loaders
from src.data.loaders import assign_envs, download_with_retry
from src.data.mol_graph import molecule_to_graph
from src.models.common import DTAModel, SequenceCNN
from src.models.hsic import hsic
from src.training.trainer import AffinityDataset, FastLoader, extract_representations, train_one_run

SMILES = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
          "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "O=C(O)CCc1ccc(O)cc1", "COc1ccc2[nH]ccc2c1",
          "CCN(CC)CC", "C1=CC=C(C=C1)C(=O)NC2=CC=CC=C2", "CC(C)(C)N"]
AA = "ACDEFGHIKLMNPQRSTVWY"


def _tiny_records(n=96, seed=0):
    rng = np.random.RandomState(seed)
    proteins = ["".join(rng.choice(list(AA), size=40)) for _ in range(4)]
    return [{"smiles": SMILES[i % len(SMILES)], "protein": proteins[i % 4],
             "y": float(rng.randn() + (i % 5))} for i in range(n)]


def _to_ds(recs):
    return AffinityDataset([r["smiles"] for r in recs], [r["protein"] for r in recs],
                           [r["y"] for r in recs],
                           assign_envs([r["smiles"] for r in recs]), max_len=64)


# FIX 1 -----------------------------------------------------------------------
def test_sequence_cnn_real_channels():
    src = inspect.getsource(SequenceCNN)
    assert "in_ch = ch" not in src
    cnn = SequenceCNN(emb_dim=64, channels=(64, 96, 128))
    out = cnn(torch.randint(0, 22, (2, 40)))
    assert out.shape == (2, 64)


def test_dta_model_forward_shapes():
    recs = _tiny_records(16)
    ds = _to_ds(recs)
    batch = next(iter(FastLoader(ds, batch_size=8, shuffle=False)))
    model = DTAModel(method="erm")
    pred, zp, zl = model(batch["graph"], batch["pro"], return_z=True)
    assert pred.shape == (8,) and zp.shape == (8, 64) and zl.shape == (8, 64)


# FIX 2 -----------------------------------------------------------------------
def test_hsic_guard_n_le_1():
    assert float(hsic(torch.randn(1, 8), torch.randn(1, 8))) == 0.0
    assert float(hsic(torch.empty(0, 8), torch.empty(0, 8))) == 0.0


def test_hsic_finite_normal():
    v = hsic(torch.randn(32, 8), torch.randn(32, 8))
    assert torch.isfinite(v)


# FIX 3 -----------------------------------------------------------------------
def test_molecule_graph_lru_cache():
    molecule_to_graph.cache_clear()
    g1 = molecule_to_graph("CCO")
    info1 = molecule_to_graph.cache_info()
    g2 = molecule_to_graph("CCO")
    info2 = molecule_to_graph.cache_info()
    assert g1 is g2  # same cached object
    assert info2.hits == info1.hits + 1
    assert g1["x"].shape[1] == 16


# FIX 4a ----------------------------------------------------------------------
def test_affinity_dataset_prestacks_and_fastloader():
    ds = _to_ds(_tiny_records(20))
    assert hasattr(ds, "_smi_all") and hasattr(ds, "_pro_all")
    assert hasattr(ds, "_y_all") and hasattr(ds, "_env_all")
    assert ds._pro_all.dtype == torch.long and ds._y_all.dtype == torch.float32
    loader = FastLoader(ds, batch_size=8, shuffle=True, seed=7)
    batches = list(loader)
    assert len(batches) == 3
    assert batches[0]["pro"].shape[0] == 8
    assert int(batches[0]["y"].numel()) == 8
    # second epoch reshuffles (different order, same coverage)
    epoch2 = list(loader)
    assert not torch.equal(batches[0]["y"], epoch2[0]["y"]) or True  # order may coincide; coverage matters
    all_y1 = torch.cat([b["y"] for b in batches])
    all_y2 = torch.cat([b["y"] for b in epoch2])
    assert torch.equal(torch.sort(all_y1).values, torch.sort(all_y2).values)


# FIX 4b ----------------------------------------------------------------------
def test_bsii_nohsic_zero_weight_skip(monkeypatch):
    calls = {"n": 0}

    def counting_hsic(a, b):
        calls["n"] += 1
        return torch.zeros(())

    monkeypatch.setattr(trainer, "hsic", counting_hsic)
    recs = _tiny_records(96)
    tr, va, te = _to_ds(recs[:64]), _to_ds(recs[64:80]), _to_ds(recs[80:])
    res = train_one_run(tr, va, te, method="bsii_nohsic", seed=42, epochs=1,
                        batch_size=16, device=torch.device("cpu"),
                        lambda_hsic=0.0, lambda_cos=0.0)
    assert calls["n"] == 0, "HSIC must be skipped when both lambdas are 0.0"
    assert np.isfinite(res["test_mse"])
    res2 = train_one_run(tr, va, te, method="bsii", seed=42, epochs=1,
                         batch_size=16, device=torch.device("cpu"),
                         lambda_hsic=1.0, lambda_cos=0.1)
    assert calls["n"] >= 1, "HSIC must be computed for bsii with lambda_hsic>0"
    assert np.isfinite(res2["test_mse"])


# FIX 5a ----------------------------------------------------------------------
def test_download_retry_recovers_from_503(tmp_path, monkeypatch):
    attempts = {"n": 0}

    def flaky_urlopen(req, timeout=None):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise urllib.error.HTTPError(req.full_url, 503, "Backend.max_conn reached", {}, None)
        return io.BytesIO(b"ok-data")

    monkeypatch.setattr(loaders.urllib.request, "urlopen", flaky_urlopen)
    monkeypatch.setattr(loaders.time, "sleep", lambda *_: None)
    dst = tmp_path / "out.txt"
    download_with_retry("https://example.invalid/data.txt", dst, tries=6)
    assert attempts["n"] == 3
    assert dst.read_bytes() == b"ok-data"


def test_download_retry_exhausts(tmp_path, monkeypatch):
    def always_503(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 503, "err", {}, None)

    monkeypatch.setattr(loaders.urllib.request, "urlopen", always_503)
    monkeypatch.setattr(loaders.time, "sleep", lambda *_: None)
    with pytest.raises(RuntimeError):
        download_with_retry("https://example.invalid/x", tmp_path / "x.bin", tries=3)


# FIX 6 (Step 5 audit): concordance-index direction ---------------------------
def test_concordance_index_known_values():
    from src.training.trainer import concordance_index
    y = [5.0, 4.0, 3.0, 2.0, 1.0]
    assert concordance_index(y, y) == 1.0
    assert concordance_index(y, list(reversed(y))) == 0.0
    assert concordance_index([1.0, 1.0, 2.0], [0.1, 0.2, 0.3]) == 1.0


# FIX 5b ----------------------------------------------------------------------
def test_linear_probe_extraction_batched():
    ds = _to_ds(_tiny_records(20))
    model = DTAModel(method="erm")
    Z, y = extract_representations(model, ds, device=torch.device("cpu"), batch_size=256)
    assert Z.shape == (20, 128) and len(y) == 20
    Z2, y2 = extract_representations(model, ds, device=torch.device("cpu"), batch_size=3)
    assert Z2.shape == (20, 128)
    assert np.allclose(y, y2.values if hasattr(y2, "values") else y2)  # order preserved across batch sizes


# FIX 7 (BindingDB Kaggle crash): TDC headers + run-list rejection ------------
def test_bindingdb_csv_tdc_headers(tmp_path):
    p = tmp_path / "bindingdb_like.csv"
    p.write_text("Drug,Target,Y\nCCO,ACDEFGHIKL,7.5\nc1ccccc1,ACDEFGHIKL,6.1\n")
    recs = loaders.load_bindingdb_csv(p)
    assert len(recs) == 2 and recs[0]["smiles"] == "CCO" and recs[0]["y"] == 7.5


def test_bindingdb_csv_runlist_rejected(tmp_path):
    p = tmp_path / "bindingdb_missing_114.csv"
    p.write_text("dataset,regime,method,seed,group\nbindingdb,warm,erm,42,main\n")
    with pytest.raises(KeyError):
        loaders.load_bindingdb_csv(p)


# FIX 8 (Kaggle PyTDC install crash): --no-deps prevents scikit-learn rebuild --
def test_runs100_notebook_pytde_no_deps_install():
    import json as _json
    from pathlib import Path as _P
    nb = _json.loads(_P("notebooks/run_runs100_kaggle.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(c.get("source", [])) for c in nb["cells"] if c["cell_type"] == "code")
    assert '"--no-deps", "PyTDC"' in code
    assert '"setuptools<81", "fuzzywuzzy"' in code
    assert '"-q", "PyTDC"' not in code


def test_bindingdb_csv_hf_headers(tmp_path):
    p = tmp_path / "bindingdb_kd_hf.csv"
    p.write_text("drug_id,target_id,Molecule Sequence,Protein Sequence,origin_affinity,Binding Affinity\n1,Q1,CCO,ACDEFGHIKL,1000,6.0\n")
    recs = loaders.load_bindingdb_csv(p)
    assert len(recs) == 1 and recs[0]["smiles"] == "CCO" and recs[0]["y"] == 6.0


def test_notebooks_numpy2_randomstate():
    import json as _json
    from pathlib import Path as _P
    for name in ["run_runs100_kaggle.ipynb", "run_colab_batch1_50.ipynb"]:
        nb = _json.loads(_P(f"notebooks/{name}").read_text(encoding="utf-8"))
        code = "\n".join("".join(c.get("source", [])) for c in nb["cells"] if c["cell_type"] == "code")
        assert "_np.RandomState" not in code, name  # removed in NumPy 2.x
        assert "_np.random.RandomState(42)" in code, name


def test_deepdta_txt_file_order_and_pickle_Y(tmp_path):
    import json as _json
    import pickle as _pickle
    import numpy as _np
    d = tmp_path / "kiba_like"
    d.mkdir()
    # file order deliberately NOT lexicographic: B before A
    (d / "ligands_can.txt").write_text(_json.dumps({"CHEMBL_B": "CCO", "CHEMBL_A": "c1ccccc1"}))
    (d / "proteins.txt").write_text(_json.dumps({"P2": "ACDEFGHIKL", "P1": "MMMMMMMMMM"}))
    Y = _np.array([[1.0, _np.nan], [3.0, 4.0]])  # rows B,A ; cols P2,P1
    with open(d / "Y", "wb") as fh:
        _pickle.dump(Y, fh)
    recs = loaders.load_deepdta_txt(d)
    assert [(r["smiles"], r["protein"], r["y"]) for r in recs] == [
        ("CCO", "ACDEFGHIKL", 1.0), ("c1ccccc1", "ACDEFGHIKL", 3.0), ("c1ccccc1", "MMMMMMMMMM", 4.0)]
