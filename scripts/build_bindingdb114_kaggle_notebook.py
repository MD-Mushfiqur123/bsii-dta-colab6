"""Build notebooks/run_bindingdb114_kaggle.ipynb from run_ijcai27_kaggle.ipynb.

BindingDB-only variant: runs exactly the 114 missing BindingDB runs
(96 main + 6 targeted_ext + 12 targeted_seeds) verified against
reports/step5/missing_runs.csv. Loads only BindingDB records (no Davis/KIBA
download), claims no other dataset. All code cells compile-checked.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "notebooks" / "run_ijcai27_kaggle.ipynb"
DST = ROOT / "notebooks" / "run_bindingdb114_kaggle.ipynb"
MISSING = ROOT / "reports" / "step5" / "missing_runs.csv"

MD_TITLE = """# BSII-DTA - BindingDB 114 Runs First (Kaggle)

**Scope (114 runs, BindingDB only):** 96 main (4 regimes x 8 methods x 3 seeds)
+ 6 targeted_ext (`graphdta_ext`, warm + cold_drug) + 12 targeted_seeds
(BSII vs ERM, seeds 2024/99, cold regimes).
`batch_size=256, max_epochs=15, patience=4`. Output: `/kaggle/working/bsii_results.zip`.

**Why only BindingDB first:** Davis main grid is already complete (96/96) and
KIBA warm is partial (20/24). BindingDB had 0 completed runs, so these 114 are
the largest missing block. Run order: main 96 first, then the 18 targeted.

**Dataset note (existing notebook design, unchanged):** BindingDB_Kd via PyTDC,
subsampled to 20,000 pairs (seed 42) if larger, for time-boxing. This cap is
printed by the notebook when records load. CSV candidates are header-checked:
run-list files (non-data headers) are skipped and TDC fallback applies (v2 bugfix).

**Fixes (from src/, pytest-verified):** SequenceCNN in_ch crash removed, HSIC
n<=1 guard, mol_graph lru_cache, FastLoader pre-stack + bsii_nohsic zero-weight
skip, download retry + batched linear probe.

**Kaggle usage:** attach the `src/` code (bsii_bindingdb114_pack.zip contents
or a Kaggle dataset), enable Internet + GPU T4, Run All. The notebook writes
results.csv after every run and resumes from an existing
`/kaggle/working/bsii_results/results.csv` if one is placed there.
"""

MD_NOTES = """## BindingDB-only notebook notes

- Runs: exactly the 114 BindingDB rows of reports/step5/missing_runs.csv
  (96 main + 6 targeted_ext + 12 targeted_seeds). No Davis/KIBA runs here.
- Records: BindingDB_Kd via PyTDC, capped at 20,000 pairs (seed 42) by the
  existing time-box rule in the loader cell.
- Resume: copy a previous results.csv to bsii_results/results.csv and re-run;
  completed (dataset, regime, method, seed) keys are skipped.
- Output zip: /kaggle/working/bsii_results.zip (bsii_results/results.csv inside).
  Merge these 114 rows with the previous 116-run results.csv for Step 5 re-run.
- Stored test_ci uses the corrected concordance logic in current src/;
  for the old 116-run file corrected CI = 1 - reported.
"""


def patch(code: str, old: str, new: str, label: str, count: int = 1) -> str:
    assert code.count(old) == count, f"{label}: expected {count}, got {code.count(old)}"
    return code.replace(old, new)


def main() -> None:
    nb = json.loads(SRC.read_text(encoding="utf-8"))

    # title cell
    nb["cells"][0] = {"cell_type": "markdown", "id": "intro", "metadata": {},
                      "source": MD_TITLE.splitlines(keepends=True)}
    # closing notes cell
    nb["cells"][-1] = {"cell_type": "markdown", "id": "notes", "metadata": {},
                       "source": MD_NOTES.splitlines(keepends=True)}

    # cell 2: runs definition -> BindingDB only, 114
    code = "".join(nb["cells"][2]["source"])
    code = patch(code, 'MAIN_DATASETS = ["davis_uncensored", "kiba", "bindingdb"]',
                 'MAIN_DATASETS = ["bindingdb"]', "MAIN_DATASETS")
    code = patch(code, "# 18 external baseline", "# 6 external baseline (bindingdb only)", "ext comment")
    code = patch(code, "# 36 headline extra seeds", "# 12 headline extra seeds (bindingdb only)", "seeds comment")
    code = patch(code,
                 'for se in SEEDS:                                                                  # 3 davis_full bridge\n'
                 '    runs.append({"dataset": "davis_full", "regime": "warm", "method": "erm", "seed": se, "group": "targeted_bridge"})\n'
                 'assert len(runs) == 288 + 57 == 345, len(runs)',
                 '# davis_full bridge excluded: this is the BindingDB-only notebook\n'
                 'assert len(runs) == 96 + 6 + 12 == 114, len(runs)', "bridge+assert")
    nb["cells"][2]["source"] = code.splitlines(keepends=True)

    # cell 3: load only BindingDB records
    code = "".join(nb["cells"][3]["source"])
    code = patch(code,
                 'ALL_RECORDS = {name: get_records(name) for name in ["davis_uncensored", "kiba", "bindingdb", "davis_full"]}',
                 'ALL_RECORDS = {name: get_records(name) for name in ["bindingdb"]}', "ALL_RECORDS")
    _old_csv = '    if recs is None:\n        hit = find_on_kaggle("bindingdb*.csv") if name == "bindingdb" else None\n        if hit is not None:\n            recs = load_bindingdb_csv(hit)\n            print(f"{name}: loaded CSV {hit} ({len(recs)} pairs)")'
    _new_csv = '    if recs is None and name == "bindingdb":\n        # BUGFIX (Kaggle crash): only accept real BindingDB data CSVs by header check.\n        # Run-list files (e.g. bindingdb_missing_114.csv) are skipped; TDC fallback then applies.\n        _cands = sorted(Path("/kaggle/input").rglob("bindingdb*.csv")) if Path("/kaggle/input").exists() else []\n        for _cand in _cands:\n            try:\n                _hdr = _cand.open(encoding="utf-8", errors="ignore").readline().lower()\n            except OSError:\n                continue\n            _is_data = (("smiles" in _hdr or "drug" in _hdr) and ("sequence" in _hdr or "target" in _hdr or "protein" in _hdr)\n                        and any(k in _hdr for k in ("affinity", "pic50", "pkd", ",y", "label")))\n            if not _is_data:\n                print(f"{name}: skipping non-data CSV {_cand}")\n                continue\n            try:\n                recs = load_bindingdb_csv(_cand)\n            except Exception as _e:\n                print(f"{name}: skipping unreadable BindingDB CSV {_cand} ({_e})")\n                continue\n            print(f"{name}: loaded CSV {_cand} ({len(recs)} pairs)")\n            break'
    code = patch(code, _old_csv, _new_csv, "bindingdb csv candidates")
    nb["cells"][3]["source"] = code.splitlines(keepends=True)

    # cell 4: progress denominator 345 -> 114
    code = "".join(nb["cells"][4]["source"])
    code = patch(code, "[{i}/345]", "[{i}/114]", "progress prints", count=2)
    nb["cells"][4]["source"] = code.splitlines(keepends=True)

    # cell 5: supplementary on bindingdb warm instead of davis
    code = "".join(nb["cells"][5]["source"])
    code = patch(code, "(not counted in the 345)", "(not counted in the 114)", "supp comment")
    code = patch(code, 'ALL_RECORDS["davis_uncensored"]', 'ALL_RECORDS["bindingdb"]', "stress split")
    code = patch(code, "(davis warm)", "(bindingdb warm)", "probe label")
    nb["cells"][5]["source"] = code.splitlines(keepends=True)

    # compile-check every code cell
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell.get("id", "cell"), "exec")

    # validate run list == missing BindingDB rows exactly (keys + groups)
    ns: dict = {}
    exec("".join(nb["cells"][2]["source"]), ns)
    runs = ns["runs"]
    assert len(runs) == 114
    assert all(r["dataset"] == "bindingdb" for r in runs)
    have = {(r["dataset"], r["regime"], r["method"], r["seed"], r["group"]) for r in runs}
    want = set()
    with MISSING.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["dataset"] == "bindingdb":
                want.add((row["dataset"], row["regime"], row["method"], int(row["seed"]), row["group"]))
    assert have == want, f"missing-diff {len(want - have)} extra-diff {len(have - want)}"
    by_group = {}
    for r in runs:
        by_group[r["group"]] = by_group.get(r["group"], 0) + 1
    assert by_group == {"main": 96, "targeted_ext": 6, "targeted_seeds": 12}, by_group

    DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {DST} ({DST.stat().st_size} bytes), cells={len(nb['cells'])}, runs={len(runs)} {by_group}")
    print("VALIDATION PASS: 114 runs == missing_runs.csv BindingDB rows (keys+groups exact)")


if __name__ == "__main__":
    main()
