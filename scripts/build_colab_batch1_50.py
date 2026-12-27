"""Build notebooks/run_colab_batch1_50.ipynb from run_runs100_kaggle.ipynb.

Colab batch 1: first 50 priority runs (BindingDB main warm 24 + cold_drug 24
+ cold_protein protein_only seeds 42/1234). Dataset loading WITHOUT PyTDC:
BindingDB via TDC Dataverse direct download, HF-mirror fallback (printed);
KIBA via GraphDTA txt (for later batches, not loaded in batch 1).
Subsample: BindingDB capped 20,000 pairs seed 42 (existing design).
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "notebooks" / "run_runs100_kaggle.ipynb"
DST = ROOT / "notebooks" / "run_colab_batch1_50.ipynb"
LIST100 = ROOT / "reports" / "step5" / "runs100_list.csv"

MD_TITLE = """# BSII-DTA - Colab Batch 1: First 50 Missing Runs

**Scope (50 runs):** first 50 of the priority-100 list: BindingDB main
warm (24) + cold_drug (24) + cold_protein protein_only (2).
`batch_size=256, max_epochs=15, patience=4`.

**No PyTDC:** BindingDB loads via TDC Dataverse direct download
(dataverse.harvard.edu file 4291555), with a printed HF-mirror fallback.
Please note which source the notebook prints - later batches must use the
same source. BindingDB capped at 20,000 pairs (seed 42).

**Colab usage:** Runtime > T4 GPU. Put `src/` under /content (see pack README),
Run All, and keep the tab open (free Colab stops when the tab closes).
results.csv saved after every run: `bsii_results/results.csv`.
Download it (or bsii_results_results.zip) when done/interrupted.
"""

MD_NOTES = """## Colab batch 1 notes

- Runs: exactly the first 50 rows of runs100_list.csv (all BindingDB main).
- Dataset source printed at load (TDC Dataverse or HF-mirror fallback):
  report which one was used so later batches stay consistent.
- Keep the tab open; download bsii_results/results.csv periodically as backup.
- Merge: send the results.csv/zip back; batches merge by
  (dataset, regime, method, seed) key, no overlap between batches.
"""

CELL3 = '''
import json, subprocess, sys
from pathlib import Path

from src.data.loaders import download_with_retry, find_on_kaggle, load_bindingdb_csv, load_deepdta_txt

WORK = Path("/kaggle/working/bsii_results") if Path("/kaggle/working").exists() else Path("bsii_results")
WORK.mkdir(parents=True, exist_ok=True)
CACHE = WORK / "records_cache"
CACHE.mkdir(exist_ok=True)

def _subsample(recs, name, cap=20000):
    if name == "bindingdb" and len(recs) > cap:
        import numpy as _np
        _idx = _np.random.RandomState(42).choice(len(recs), cap, replace=False)
        recs = [recs[i] for i in sorted(_idx.tolist())]
        print(f"bindingdb: subsampled to {cap} pairs (seed 42)")
    return recs

def _bindingdb_direct():
    # 1) TDC Dataverse BindingDB_Kd - same population as the PyTDC path
    try:
        _f = download_with_retry("https://dataverse.harvard.edu/api/access/datafile/4291555", CACHE / "BindingDB_Kd.tab")
        recs = load_bindingdb_csv(_f)
        if len(recs) > 1000:
            print(f"bindingdb: loaded TDC Dataverse ({len(recs)} pairs) SOURCE=TDC-Dataverse")
            return recs
        print("bindingdb: Dataverse file parsed to too few records, trying fallback")
    except Exception as _e:
        print(f"bindingdb: Dataverse download failed ({_e}); trying HF mirror fallback")
    # 2) HF mirror fallback (processed BindingDB Kd: Molecule/Protein Sequence, Binding Affinity = pKd)
    _f = download_with_retry("https://huggingface.co/datasets/amirhallaji/bindingdb_kd/resolve/main/bindingdb_kd.csv", CACHE / "bindingdb_kd_hf.csv")
    recs = load_bindingdb_csv(_f)
    print(f"bindingdb: loaded HF mirror fallback ({len(recs)} pairs) SOURCE=HF-mirror")
    return recs

def _kiba_direct():
    _base = "https://raw.githubusercontent.com/thinng/GraphDTA/master/data/kiba"
    _d = CACHE / "kiba_txt"
    _d.mkdir(exist_ok=True)
    download_with_retry(f"{_base}/ligands_can.txt", _d / "ligands.txt")
    download_with_retry(f"{_base}/proteins.txt", _d / "proteins.txt")
    download_with_retry(f"{_base}/Y", _d / "Y")
    recs = load_deepdta_txt(_d)
    print(f"kiba: loaded GraphDTA txt ({len(recs)} pairs) SOURCE=GraphDTA-txt")
    return recs

def get_records(name):
    cache = CACHE / f"{name}_records.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    recs = None
    # uploaded DeepDTA txt folders first (Kaggle), if any
    for hit in sorted(Path("/kaggle/input").rglob("ligands.txt")) if Path("/kaggle/input").exists() else []:
        if name.split("_")[0] in str(hit).lower():
            recs = load_deepdta_txt(hit.parent)
            print(f"{name}: loaded DeepDTA txt from {hit.parent} ({len(recs)} pairs)")
            break
    if recs is None and name == "bindingdb":
        # header-checked CSV candidates (skip run-list files such as bindingdb_missing_114.csv)
        _roots = [Path("/kaggle/input")] if Path("/kaggle/input").exists() else [Path("/content"), Path(".")]
        _cands = []
        for _rt in _roots:
            if _rt.exists():
                _cands += sorted(_rt.rglob("bindingdb*.csv"))
        for _cand in _cands:
            try:
                _hdr = _cand.open(encoding="utf-8", errors="ignore").readline().lower()
            except OSError:
                continue
            _is_data = (("smiles" in _hdr or "drug" in _hdr or "molecule" in _hdr) and ("sequence" in _hdr or "target" in _hdr or "protein" in _hdr)
                        and any(k in _hdr for k in ("affinity", ",y", "label", "pic50", "pkd")))
            if not _is_data:
                print(f"{name}: skipping non-data CSV {_cand}")
                continue
            try:
                recs = load_bindingdb_csv(_cand)
            except Exception as _e:
                print(f"{name}: skipping unreadable BindingDB CSV {_cand} ({_e})")
                continue
            print(f"{name}: loaded CSV {_cand} ({len(recs)} pairs)")
            break
    if recs is None:
        if name == "bindingdb":
            recs = _bindingdb_direct()
        elif name == "kiba":
            recs = _kiba_direct()
        else:
            raise RuntimeError(f"direct loader not implemented for {name} in Colab batch notebook")
    recs = _subsample(recs, name)
    cache.write_text(json.dumps(recs), encoding="utf-8")
    return recs

ALL_RECORDS = {name: get_records(name) for name in ["bindingdb"]}
for _n, _r in ALL_RECORDS.items():
    print(_n, len(_r), "pairs")
'''


def patch(code: str, old: str, new: str, label: str, count: int = 1) -> str:
    assert code.count(old) == count, f"{label}: expected {count}, got {code.count(old)}"
    return code.replace(old, new)


def main() -> None:
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    nb["cells"][0] = {"cell_type": "markdown", "id": "intro", "metadata": {},
                      "source": MD_TITLE.splitlines(keepends=True)}
    nb["cells"][-1] = {"cell_type": "markdown", "id": "notes", "metadata": {},
                       "source": MD_NOTES.splitlines(keepends=True)}

    # cell 1: rdkit safety install (Colab may lack it; Kaggle has it)
    code = "".join(nb["cells"][1]["source"])
    code = patch(code, "\nimport torch\n",
                 "\ntry:\n    import rdkit\nexcept ImportError:\n"
                 "    import subprocess as _sp\n"
                 "    _sp.check_call([sys.executable, \"-m\", \"pip\", \"install\", \"-q\", \"rdkit\"])\n"
                 "import torch\n", "rdkit safety")
    nb["cells"][1]["source"] = code.splitlines(keepends=True)

    # cell 2: slice first 50 runs
    code = "".join(nb["cells"][2]["source"])
    code = patch(code,
                 'assert len(runs) == 96 + 4 == 100, len(runs)\nprint("total runs:", len(runs))',
                 'assert len(runs) == 96 + 4 == 100, len(runs)\n'
                 'runs = runs[:50]  # Colab batch 1: first 50 priority runs\n'
                 'assert len(runs) == 50, len(runs)\n'
                 'print("colab batch1 runs:", len(runs))', "slice50")
    nb["cells"][2]["source"] = code.splitlines(keepends=True)

    # cell 3: direct loaders, no PyTDC
    nb["cells"][3]["source"] = CELL3.splitlines(keepends=True)

    # cell 4: denominator
    code = "".join(nb["cells"][4]["source"])
    code = patch(code, "[{i}/100]", "[{i}/50]", "progress prints", count=2)
    nb["cells"][4]["source"] = code.splitlines(keepends=True)

    # cell 5: comment denominator
    code = "".join(nb["cells"][5]["source"])
    code = patch(code, "(not counted in the 100)", "(not counted in the 50)", "supp comment")
    nb["cells"][5]["source"] = code.splitlines(keepends=True)

    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell.get("id", "cell"), "exec")

    ns: dict = {}
    exec("".join(nb["cells"][2]["source"]), ns)
    runs = ns["runs"]
    assert len(runs) == 50 and all(r["dataset"] == "bindingdb" for r in runs)
    have = [(r["dataset"], r["regime"], r["method"], str(r["seed"]), r["group"]) for r in runs]
    want = []
    with LIST100.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            want.append((row["dataset"], row["regime"], row["method"], row["seed"], row["group"]))
    assert have == want[:50], "batch1 != first 50 of runs100_list"

    DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {DST} ({DST.stat().st_size} bytes), cells={len(nb['cells'])}, runs={len(runs)}")
    print("VALIDATION PASS: batch1 == first 50 of runs100_list (BindingDB main warm+cold_drug+2)")


if __name__ == "__main__":
    main()
