"""Merge Colab part results.csv files (6 parts, 229 runs) into one file.

Usage:
  python3 merge_colab_parts.py --expected parts6_list.csv --out merged_229.csv part1.csv part2.csv ... part6.csv

Checks: duplicate (dataset, regime, method, seed) keys, missing/extra vs the
expected 229-key list. Writes merged rows in expected-list order.
Also accepts .zip files containing results.csv (bsii_results/results.csv).
"""
import argparse
import csv
import io
import zipfile
from pathlib import Path

import pandas as pd

KEY = ["dataset", "regime", "method", "seed"]


def read_rows(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith("results.csv")]
            if not names:
                raise ValueError(f"no results.csv inside {path}: {z.namelist()}")
            return pd.read_csv(io.BytesIO(z.read(names[0])), dtype={"seed": str})
    return pd.read_csv(path, dtype={"seed": str})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="part results.csv or .zip files")
    ap.add_argument("--expected", default="parts6_list.csv", help="229-key list csv (with part column ok)")
    ap.add_argument("--out", default="merged_229.csv")
    args = ap.parse_args()

    frames = []
    for p in args.inputs:
        df = read_rows(Path(p))
        df = df.copy()
        df["seed"] = df["seed"].astype(str)
        print(f"{p}: {len(df)} rows")
        frames.append(df)
    merged = pd.concat(frames, ignore_index=True)

    dup = merged[merged.duplicated(subset=KEY, keep=False)]
    if len(dup):
        raise SystemExit(f"DUPLICATE keys across parts:\n{dup[KEY].drop_duplicates().to_string(index=False)}")

    exp_path = Path(args.expected)
    if exp_path.exists():
        exp = pd.read_csv(exp_path, dtype={"seed": str})
        exp_keys = set(map(tuple, exp[KEY].astype(str).values))
        got_keys = set(map(tuple, merged[KEY].astype(str).values))
        missing = sorted(exp_keys - got_keys)
        extra = sorted(got_keys - exp_keys)
        print(f"expected {len(exp_keys)} | merged {len(got_keys)} | missing {len(missing)} | extra {len(extra)}")
        if missing:
            print("MISSING (first 20):")
            for k in missing[:20]:
                print("  ", k)
        if extra:
            print("EXTRA (first 20):")
            for k in extra[:20]:
                print("  ", k)
        if missing or extra:
            raise SystemExit("key mismatch - not writing merged file")
        order = {tuple(map(str, r)): i for i, r in enumerate(exp[KEY].values)}
        merged["_ord"] = [order[tuple(map(str, r))] for r in merged[KEY].values]
        merged = merged.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)

    merged.to_csv(args.out, index=False)
    print(f"WROTE {args.out}: {len(merged)} rows")
    print(merged.groupby("dataset").size().to_string())


if __name__ == "__main__":
    main()
