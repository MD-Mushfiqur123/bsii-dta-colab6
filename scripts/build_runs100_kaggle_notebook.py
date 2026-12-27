"""Build notebooks/run_runs100_kaggle.ipynb from run_bindingdb114_kaggle.ipynb.

First-100 batch from the 229 missing runs:
- BindingDB main grid complete: 96 (4 regimes x 8 methods x 3 seeds)
- KIBA warm missing 4: bsii seeds 42/1234/7 + bsii_nohsic seed 7
  (completes the KIBA warm grid 24/24, incl. the previously absent BSII rows)
Excluded this batch: all 57 targeted runs + KIBA cold main (72) = 129 runs.
Validated exactly against reports/step5/missing_runs.csv. Inherits the
BindingDB CSV header-check bugfix from the 114 notebook.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "notebooks" / "run_bindingdb114_kaggle.ipynb"
DST = ROOT / "notebooks" / "run_runs100_kaggle.ipynb"
MISSING = ROOT / "reports" / "step5" / "missing_runs.csv"

MD_TITLE = """# BSII-DTA - First 100 Missing Runs (Kaggle)

**Scope (100 runs):** BindingDB main grid complete (96 = 4 regimes x 8 methods
x 3 seeds) + KIBA warm missing 4 (bsii seeds 42/1234/7, bsii_nohsic seed 7),
which completes the KIBA warm grid (24/24).
`batch_size=256, max_epochs=15, patience=4`. Output: `/kaggle/working/bsii_results.zip`.

**Not in this batch (129 runs left after):** BindingDB targeted 18, KIBA cold
main 72 + targeted 18, Davis targeted 18 + bridge 3. Do these 100 first, merge
with previous 116 (total 216), re-run Step 5, then continue with the rest.

**Includes the Kaggle crash bugfix:** BindingDB CSV candidates are header-checked;
run-list files (e.g. bindingdb_missing_114.csv) are skipped and PyTDC fallback
applies. BindingDB records capped at 20,000 pairs (seed 42, existing design).

**Kaggle usage:** attach the `src/` code (same dataset as before is fine),
enable Internet + GPU T4, Run All. results.csv is written after every run:
`/kaggle/working/bsii_results/results.csv`.
"""

MD_NOTES = """## Runs-100 notebook notes

- Runs: exactly 100 rows (BindingDB main 96 + KIBA warm missing 4), validated
  against reports/step5/missing_runs.csv.
- After this batch, completed = 216/345. Remaining 129: targeted 57
  (minus none here) + KIBA cold main 72.
- Output zip: /kaggle/working/bsii_results.zip (bsii_results/results.csv inside).
  Merge with previous 116-run results.csv for the Step 5 re-run.
- Resume: copy a previous results.csv to bsii_results/results.csv and re-run;
  completed keys are skipped.
"""


def patch(code: str, old: str, new: str, label: str, count: int = 1) -> str:
    assert code.count(old) == count, f"{label}: expected {count}, got {code.count(old)}"
    return code.replace(old, new)


KIBA_EXTRA = [
    ("kiba", "warm", "bsii", 42, "main"),
    ("kiba", "warm", "bsii", 1234, "main"),
    ("kiba", "warm", "bsii", 7, "main"),
    ("kiba", "warm", "bsii_nohsic", 7, "main"),
]


def main() -> None:
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    nb["cells"][0] = {"cell_type": "markdown", "id": "intro", "metadata": {},
                      "source": MD_TITLE.splitlines(keepends=True)}
    nb["cells"][-1] = {"cell_type": "markdown", "id": "notes", "metadata": {},
                       "source": MD_NOTES.splitlines(keepends=True)}

    # cell 2: remove targeted loops, add KIBA warm missing 4, assert 100
    code = "".join(nb["cells"][2]["source"])
    code = patch(code,
                 'for ds, rg, se in product(MAIN_DATASETS, ["warm", "cold_drug"], SEEDS):          # 6 external baseline (bindingdb only)\n'
                 '    runs.append({"dataset": ds, "regime": rg, "method": "graphdta_ext", "seed": se, "group": "targeted_ext"})\n'
                 'for ds, rg, me, se in product(MAIN_DATASETS, ["cold_drug", "cold_protein", "cold_both"],\n'
                 '                              ["bsii", "erm"], [2024, 99]):                      # 12 headline extra seeds (bindingdb only)\n'
                 '    runs.append({"dataset": ds, "regime": rg, "method": me, "seed": se, "group": "targeted_seeds"})\n',
                 '# targeted_ext / targeted_seeds excluded from this 100-run batch (later)\n'
                 '# KIBA warm missing 4 (completes KIBA warm grid incl. BSII rows)\n'
                 'runs += [\n'
                 '    {"dataset": "kiba", "regime": "warm", "method": "bsii", "seed": 42, "group": "main"},\n'
                 '    {"dataset": "kiba", "regime": "warm", "method": "bsii", "seed": 1234, "group": "main"},\n'
                 '    {"dataset": "kiba", "regime": "warm", "method": "bsii", "seed": 7, "group": "main"},\n'
                 '    {"dataset": "kiba", "regime": "warm", "method": "bsii_nohsic", "seed": 7, "group": "main"},\n'
                 ']\n', "targeted->kiba4")
    code = patch(code, "# davis_full bridge excluded: this is the BindingDB-only notebook",
                 "# davis_full bridge excluded from this batch", "bridge comment")
    code = patch(code, "assert len(runs) == 96 + 6 + 12 == 114, len(runs)",
                 "assert len(runs) == 96 + 4 == 100, len(runs)", "assert100")
    nb["cells"][2]["source"] = code.splitlines(keepends=True)

    # cell 3: also load KIBA records
    code = "".join(nb["cells"][3]["source"])
    code = patch(code,
                 'ALL_RECORDS = {name: get_records(name) for name in ["bindingdb"]}',
                 'ALL_RECORDS = {name: get_records(name) for name in ["bindingdb", "kiba"]}', "ALL_RECORDS")
    nb["cells"][3]["source"] = code.splitlines(keepends=True)

    # cell 4: denominator
    code = "".join(nb["cells"][4]["source"])
    code = patch(code, "[{i}/114]", "[{i}/100]", "progress prints", count=2)
    nb["cells"][4]["source"] = code.splitlines(keepends=True)

    # cell 5: comment denominator
    code = "".join(nb["cells"][5]["source"])
    code = patch(code, "(not counted in the 114)", "(not counted in the 100)", "supp comment")
    nb["cells"][5]["source"] = code.splitlines(keepends=True)

    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell.get("id", "cell"), "exec")

    ns: dict = {}
    exec("".join(nb["cells"][2]["source"]), ns)
    runs = ns["runs"]
    assert len(runs) == 100
    have = {(r["dataset"], r["regime"], r["method"], r["seed"], r["group"]) for r in runs}
    want = set()
    with MISSING.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["dataset"], row["regime"], row["method"], int(row["seed"]), row["group"])
            if row["dataset"] == "bindingdb" and row["group"] == "main":
                want.add(key)
            elif key in KIBA_EXTRA:
                want.add(key)
    assert have == want, f"missing-diff {len(want - have)} extra-diff {len(have - want)}"
    assert set(KIBA_EXTRA) <= have
    n_bdb = sum(1 for r in runs if r["dataset"] == "bindingdb")
    n_kiba = sum(1 for r in runs if r["dataset"] == "kiba")
    assert (n_bdb, n_kiba) == (96, 4), (n_bdb, n_kiba)

    DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {DST} ({DST.stat().st_size} bytes), cells={len(nb['cells'])}, runs={len(runs)} bindingdb={n_bdb} kiba={n_kiba}")
    print("VALIDATION PASS: 100 runs == BindingDB main 96 + KIBA warm missing 4 (exact vs missing_runs.csv)")


if __name__ == "__main__":
    main()
