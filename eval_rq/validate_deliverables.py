"""Validate both the raw audit CSVs (`eval_rq/raw/RQ{1,2,3}_raw.csv`) and the
reorganized Table 4-style deliverables (`eval_rq/RQ{1,2,3}.csv`).
"""
from __future__ import annotations

import collections
import csv
import os
import sys

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(EVAL_DIR, "raw")


def _read_raw(name: str):
    path = os.path.join(RAW_DIR, name)
    if not os.path.isfile(path):
        # Fallback if raw/ hasn't been created yet
        path = os.path.join(EVAL_DIR, name.replace("_raw", ""))
    if not os.path.isfile(path):
        print(f"MISSING: {path}")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _validate_table4(
    name: str,
    expected_cols: int,
    expected_data_rows: int,
    key_cols: tuple[int, ...] = (0, 1),
) -> bool:
    path = os.path.join(EVAL_DIR, name)
    if not os.path.isfile(path):
        print(f"MISSING Table 4 CSV: {path}")
        return False
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if len(rows) < 4:
        print(f"ERROR {name}: fewer than 4 rows (needs 3-level header + data)")
        return False
    bad_widths = [i for i, r in enumerate(rows) if len(r) != expected_cols]
    data_rows = rows[3:]
    keys = [tuple(r[k] for k in key_cols) for r in data_rows]
    dups = len(keys) - len(set(keys))
    st = collections.Counter(r[-1] for r in data_rows)
    print(f"  [Table 4] {name}: {len(data_rows)} data rows x {expected_cols} cols "
          f"(+ 3-level header, dups={dups}, status={dict(st)})")
    ok = True
    if bad_widths:
        print(f"  ERROR {name}: inconsistent column width on rows {bad_widths[:5]}")
        ok = False
    if len(data_rows) != expected_data_rows:
        print(f"  ERROR {name}: expected {expected_data_rows} data rows, got {len(data_rows)}")
        ok = False
    if dups > 0:
        print(f"  ERROR {name}: duplicate key tuples found!")
        ok = False
    return ok


def main():
    ok = True
    r1 = _read_raw("RQ1_raw.csv")
    r2 = _read_raw("RQ2_raw.csv")
    r3 = _read_raw("RQ3_raw.csv")
    rpf = _read_raw("Prediction_Flip_raw.csv")

    for name, rows in (("RQ1_raw.csv", r1), ("RQ2_raw.csv", r2), ("RQ3_raw.csv", r3)):
        if rows is None:
            ok = False
            continue
        cids = [r["config_id"] for r in rows]
        dups = len(cids) - len(set(cids))
        st = collections.Counter(r["status"] for r in rows)
        by_p = collections.Counter((r["paradigm"], r["status"]) for r in rows)
        print(f"\n=== {name}: {len(rows)} rows (duplicates={dups}) ===")
        print(f"  status: {dict(st)}")
        print(f"  by paradigm: {dict(by_p)}")
        if dups > 0:
            print("  ERROR: duplicate config_ids found!")
            ok = False

    if rpf is not None:
        pf_keys = [(r["setting_id"], r["model_id"], r["cert_mode"]) for r in rpf]
        pf_dups = len(pf_keys) - len(set(pf_keys))
        pf_st = collections.Counter(r["status"] for r in rpf)
        pf_viols = sum(int(r["per_logit_soundness_violations"]) for r in rpf if r["status"] == "completed")
        pf_flips = sum(int(r["empirical_flip_count"]) for r in rpf if r["status"] == "completed")
        print(f"\n=== Prediction_Flip_raw.csv: {len(rpf)} rows (duplicates={pf_dups}) ===")
        print(f"  status: {dict(pf_st)}, per_logit_violations={pf_viols}, empirical_flips={pf_flips}")
        if pf_dups > 0 or pf_viols > 0:
            ok = False
    else:
        ok = False

    if r1:
        viols = 0
        for r in r1:
            if r["status"] == "completed":
                v = int(r["num_bound_violations"])
                viols += v
                if v > 0:
                    print(f"  [RQ1 VIOLATION] {r['config_id']}: violations={v}")
        print(f"  RQ1 total bound violations across completed configs: {viols}")
        if viols > 0:
            ok = False

    if r2:
        uncovered = 0
        for r in r2:
            if r["status"] == "completed":
                if r["bound_covers_enumerated"] != "True":
                    uncovered += 1
                    print(f"  [RQ2 UNCOVERED] {r['config_id']}")
        print(f"  RQ2 total uncovered configs: {uncovered}")
        if uncovered > 0:
            ok = False

    if r3:
        comp_ok = sum(1 for r in r3 if r["status"] == "completed")
        print(f"  RQ3 completed configs: {comp_ok}")

    print("\n=== Table 4-Style Formatted Deliverables ===")
    ok &= _validate_table4("RQ1.csv", expected_cols=16, expected_data_rows=99)
    ok &= _validate_table4("RQ2.csv", expected_cols=24, expected_data_rows=92)
    ok &= _validate_table4("RQ3.csv", expected_cols=22, expected_data_rows=121)
    ok &= _validate_table4("Prediction_Flip.csv", expected_cols=22, expected_data_rows=95, key_cols=(0, 1, 3))

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
