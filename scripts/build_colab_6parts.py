"""Build 6 Colab notebooks splitting the 229 remaining runs (priority order).

Priority: BindingDB main 96 -> KIBA warm missing 4 -> BindingDB targeted 18
-> KIBA cold main 72 -> KIBA targeted 18 -> Davis targeted 18 -> bridge 3.
Parts are contiguous slices (39,38,38,38,38,38). Each notebook loads only the
datasets it needs, WITHOUT PyTDC, with ONE locked source per dataset:
- bindingdb: HF mirror BindingDB Kd (57,002 -> 20,000 subsample seed 42) primary
- kiba: GraphDTA txt (file-order pickle Y via fixed loaders.load_deepdta_txt)
- davis_uncensored/davis_full: TDC Dataverse Davis primary, HF mirror fallback
Validated exactly against reports/step5/missing_runs.csv (229 keys total).
"""
import csv
import json
import sys
import textwrap
from collections import Counter
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "notebooks" / "run_colab_batch1_50.ipynb"
DST_DIR = ROOT / "notebooks"
MISSING = ROOT / "reports" / "step5" / "missing_runs.csv"
NPARTS = int(sys.argv[1]) if len(sys.argv) > 1 else 6
PARTS_LIST = ROOT / "reports" / "step5" / f"parts{NPARTS}_list.csv"

REGIMES = ["warm", "cold_drug", "cold_protein", "cold_both"]
METHODS = ["protein_only", "ligand_only", "additive", "erm", "irm", "vrex", "bsii_nohsic", "bsii"]
SEEDS = [42, 1234, 7]
SIZES = [229 // NPARTS + (1 if i < 229 % NPARTS else 0) for i in range(NPARTS)]


def priority_runs() -> list[dict]:
    runs: list[dict] = []

    def add(ds, rg_list, me_list, se_list, group):
        for rg, me, se in product(rg_list, me_list, se_list):
            runs.append({"dataset": ds, "regime": rg, "method": me, "seed": se, "group": group})

    add("bindingdb", REGIMES, METHODS, SEEDS, "main")                                        # 96
    runs += [                                                                                 # 4
        {"dataset": "kiba", "regime": "warm", "method": "bsii", "seed": 42, "group": "main"},
        {"dataset": "kiba", "regime": "warm", "method": "bsii", "seed": 1234, "group": "main"},
        {"dataset": "kiba", "regime": "warm", "method": "bsii", "seed": 7, "group": "main"},
        {"dataset": "kiba", "regime": "warm", "method": "bsii_nohsic", "seed": 7, "group": "main"},
    ]
    add("bindingdb", ["warm", "cold_drug"], ["graphdta_ext"], SEEDS, "targeted_ext")          # 6
    add("bindingdb", ["cold_drug", "cold_protein", "cold_both"], ["bsii", "erm"], [2024, 99], "targeted_seeds")  # 12
    add("kiba", ["cold_drug", "cold_protein", "cold_both"], METHODS, SEEDS, "main")           # 72
    add("kiba", ["warm", "cold_drug"], ["graphdta_ext"], SEEDS, "targeted_ext")               # 6
    add("kiba", ["cold_drug", "cold_protein", "cold_both"], ["bsii", "erm"], [2024, 99], "targeted_seeds")        # 12
    add("davis_uncensored", ["warm", "cold_drug"], ["graphdta_ext"], SEEDS, "targeted_ext")   # 6
    add("davis_uncensored", ["cold_drug", "cold_protein", "cold_both"], ["bsii", "erm"], [2024, 99], "targeted_seeds")  # 12
    add("davis_full", ["warm"], ["erm"], SEEDS, "targeted_bridge")                            # 3
    assert len(runs) == 229, len(runs)
    return runs


CELL3_TEMPLATE = '''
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
    # PRIMARY locked for all parts (deterministic): HF mirror processed BindingDB Kd
    try:
        _f = download_with_retry("https://huggingface.co/datasets/amirhallaji/bindingdb_kd/resolve/main/bindingdb_kd.csv", CACHE / "bindingdb_kd_hf.csv")
        recs = load_bindingdb_csv(_f)
        if len(recs) > 1000:
            print(f"bindingdb: loaded HF mirror ({len(recs)} pairs) SOURCE=HF-mirror-BindingDB-Kd")
            return recs
    except Exception as _e:
        print(f"bindingdb: HF mirror failed ({_e}); trying TDC Dataverse")
    _f = download_with_retry("https://dataverse.harvard.edu/api/access/datafile/4291555", CACHE / "BindingDB_Kd.tab")
    recs = load_bindingdb_csv(_f)
    print(f"bindingdb: loaded TDC Dataverse ({len(recs)} pairs) SOURCE=TDC-Dataverse")
    return recs

def _txt_direct(name):
    _base = f"https://raw.githubusercontent.com/thinng/GraphDTA/master/data/{name}"
    _d = CACHE / f"{name}_txt"
    _d.mkdir(exist_ok=True)
    download_with_retry(f"{_base}/ligands_can.txt", _d / "ligands_can.txt")
    download_with_retry(f"{_base}/proteins.txt", _d / "proteins.txt")
    download_with_retry(f"{_base}/Y", _d / "Y")
    recs = load_deepdta_txt(_d)
    print(f"{name}: loaded GraphDTA txt ({len(recs)} pairs) SOURCE=GraphDTA-txt")
    return recs

def _davis_direct():
    try:
        _f = download_with_retry("https://dataverse.harvard.edu/api/access/datafile/5219748", CACHE / "Davis.tab")
        recs = load_bindingdb_csv(_f)
        if len(recs) > 1000:
            print(f"davis: loaded TDC Dataverse ({len(recs)} pairs) SOURCE=TDC-Dataverse-Davis")
            return recs
    except Exception as _e:
        print(f"davis: Dataverse failed ({_e}); trying HF mirror fallback")
    _f = download_with_retry("https://huggingface.co/datasets/amirhallaji/davis/resolve/main/davis.csv", CACHE / "davis_hf.csv")
    recs = load_bindingdb_csv(_f)
    print(f"davis: loaded HF mirror fallback ({len(recs)} pairs) SOURCE=HF-mirror-Davis")
    return recs

def get_records(name):
    cache = CACHE / f"{name}_records.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    recs = None
    for hit in sorted(Path("/kaggle/input").rglob("ligands.txt")) if Path("/kaggle/input").exists() else []:
        if name.split("_")[0] in str(hit).lower():
            recs = load_deepdta_txt(hit.parent)
            print(f"{name}: loaded DeepDTA txt from {hit.parent} ({len(recs)} pairs)")
            break
    if recs is None and name == "bindingdb":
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
            recs = _txt_direct("kiba")
        elif name in ("davis_uncensored", "davis_full"):
            recs = _davis_direct()
        else:
            raise RuntimeError(f"direct loader not implemented for {name}")
    recs = _subsample(recs, name)
    cache.write_text(json.dumps(recs), encoding="utf-8")
    return recs

ALL_RECORDS = {name: get_records(name) for name in __DATASETS__}
for _n, _r in ALL_RECORDS.items():
    print(_n, len(_r), "pairs")
'''


def patch(code: str, old: str, new: str, label: str, count: int = 1) -> str:
    assert code.count(old) == count, f"{label}: expected {count}, got {code.count(old)}"
    return code.replace(old, new)


def main() -> None:
    priority = priority_runs()

    # validate vs missing_runs.csv exactly
    want = set()
    with MISSING.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            want.add((row["dataset"], row["regime"], row["method"], int(row["seed"]), row["group"]))
    have_all = {(r["dataset"], r["regime"], r["method"], r["seed"], r["group"]) for r in priority}
    assert have_all == want and len(priority) == 229, (len(want - have_all), len(have_all - want))
    print("priority 229 == missing_runs.csv exact")

    bounds = [0]
    for s in SIZES:
        bounds.append(bounds[-1] + s)
    slices = [priority[bounds[i]:bounds[i + 1]] for i in range(NPARTS)]

    with PARTS_LIST.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["part", "dataset", "regime", "method", "seed", "group"])
        w.writeheader()
        for i, part in enumerate(slices, 1):
            for r in part:
                w.writerow({"part": i, **r})
    print(f"wrote {PARTS_LIST} (229 rows)")

    base = json.loads(SRC.read_text(encoding="utf-8"))

    for idx, part in enumerate(slices, 1):
        nb = json.loads(json.dumps(base))  # deep copy
        datasets = sorted({r["dataset"] for r in part})
        breakdown = ", ".join(f"{k}:{v}" for k, v in sorted(Counter(r["dataset"] for r in part).items()))
        groups = ", ".join(f"{k}:{v}" for k, v in sorted(Counter(r["group"] for r in part).items()))

        title = f"""# BSII-DTA - Colab Part {idx} of {NPARTS} ({len(part)} runs)

**Slice:** priority runs {bounds[idx - 1] + 1}-{bounds[idx]} of the remaining 229.
**This part:** {len(part)} runs - {breakdown} ({groups}).
Datasets loaded: {", ".join(datasets)}. `batch_size=256, max_epochs=15, patience=4`.

**No PyTDC.** Locked sources: BindingDB = HF mirror processed Kd (57,002 -> 20,000
subsample seed 42); KIBA = GraphDTA txt; Davis = TDC Dataverse (HF fallback).
Notebook prints SOURCE=... at load - keep all parts on the same source.

**Colab:** T4 GPU, src/ under /content (pack README), Run All, keep tab open.
results.csv in `bsii_results/results.csv` after every run - download as backup.
"""
        nb["cells"][0] = {"cell_type": "markdown", "id": "intro", "metadata": {},
                          "source": title.splitlines(keepends=True)}
        notes = f"""## Part {idx} of {NPARTS} notes

- Runs {bounds[idx - 1] + 1}-{bounds[idx]} of priority-229 (see parts6_list.csv).
- This part: {breakdown}; groups {groups}.
- Send this part's results.csv back; merge script checks all 229 keys exactly.
- Keep the Colab tab open; download results.csv periodically as backup.
"""
        nb["cells"][-1] = {"cell_type": "markdown", "id": "notes", "metadata": {},
                           "source": notes.splitlines(keepends=True)}

        # cell 2: embed this part's runs literally
        code = "".join(nb["cells"][2]["source"])
        items = ",\n        ".join(
            "{{'dataset': {d!r}, 'regime': {r!r}, 'method': {m!r}, 'seed': {s}, 'group': {g!r}}}".format(
                d=r["dataset"], r=r["regime"], m=r["method"], s=r["seed"], g=r["group"])
            for r in part)
        code = patch(code, "runs = runs[:50]  # Colab batch 1: first 50 priority runs",
                     f"runs = [\n        {items},\n    ]  # Colab part {idx} of {NPARTS}: priority slice", "embed runs")
        code = patch(code, "assert len(runs) == 50, len(runs)",
                     f"assert len(runs) == {len(part)}, len(runs)", "assert size")
        code = patch(code, 'print("colab batch1 runs:", len(runs))',
                     f'print("colab part {idx}/{NPARTS} runs:", len(runs))', "print label")
        nb["cells"][2]["source"] = code.splitlines(keepends=True)

        # cell 3: direct loaders, only needed datasets
        cell3 = CELL3_TEMPLATE.replace("__DATASETS__", repr(datasets))
        nb["cells"][3]["source"] = cell3.splitlines(keepends=True)

        # cell 4: denominator
        code = "".join(nb["cells"][4]["source"])
        code = patch(code, "[{i}/50]", f"[{i}/{len(part)}]", "progress prints", count=2)
        nb["cells"][4]["source"] = code.splitlines(keepends=True)

        # cell 5: robust to any dataset subset + denominator comment
        code = "".join(nb["cells"][5]["source"])
        code = patch(code, "(not counted in the 50)", f"(not counted in the {len(part)})", "supp comment")
        code = patch(code, "for ds in MAIN_DATASETS:", "for ds in list(ALL_RECORDS.keys()):", "supp datasets")
        code = patch(code, 'ALL_RECORDS["bindingdb"]', "ALL_RECORDS[next(iter(ALL_RECORDS))]", "stress dataset")
        nb["cells"][5]["source"] = code.splitlines(keepends=True)

        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell.get("id", f"part{idx}"), "exec")

        ns: dict = {}
        exec("".join(nb["cells"][2]["source"]), ns)
        assert ns["runs"] == part, f"part {idx} runs mismatch"

        dst = DST_DIR / f"run_colab_part{idx}_of{NPARTS}.ipynb"
        dst.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"part {idx}: {len(part)} runs [{breakdown}] groups[{groups}] datasets={datasets} -> {dst.name} ({dst.stat().st_size} B)")

    print(f"VALIDATION PASS: {NPARTS} parts partition the 229 priority runs exactly")


if __name__ == "__main__":
    main()
