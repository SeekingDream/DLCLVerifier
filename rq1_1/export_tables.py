#!/usr/bin/env python3
"""Organize RQ1.1 raw results into per-hypothesis CSV files (and a multi-sheet XLSX workbook)
inside the `result/` directory with clear, human-readable table headers.

Generates:
  result/hypothesis1_silent_drift.csv
  result/hypothesis2_cross_setting_drift.csv
  result/hypothesis3_security_consequences.csv
  result/rq1_1_results_by_hypothesis.xlsx   (when openpyxl is available)
"""
from __future__ import annotations

import csv
import json
import os
import sys
from typing import Any, Dict, List, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "results", "rq1_1", "raw")
SUMMARY_PATH = os.path.join(ROOT, "results", "rq1_1", "summary.json")
SECURITY_PATH = os.path.join(RAW_DIR, "security_downstream.json")
REPLAY_PATH = os.path.join(RAW_DIR, "witness_replay_verification.json")
CROSS_HW_PATH = os.path.join(RAW_DIR, "cross_hardware.json")
OUT_DIR = os.path.join(ROOT, "result")


def _fmt_sci(val: Any) -> str:
    if val is None or val == "":
        return "N/A"
    if isinstance(val, (int, float)):
        return f"{val:.4e}"
    return str(val)


def _write_csv(path: str, headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for row in rows:
            w.writerow(row)


def build_tables() -> Dict[str, Any]:
    with open(SUMMARY_PATH, encoding="utf-8") as f:
        summary = json.load(f)
    with open(SECURITY_PATH, encoding="utf-8") as f:
        security = json.load(f)
    replay = {}
    if os.path.isfile(REPLAY_PATH):
        with open(REPLAY_PATH, encoding="utf-8") as f:
            replay = json.load(f)

    results: List[Dict[str, Any]] = summary["results"]

    # ------------------------------------------------------------------
    # Hypothesis 1: Semantic drift can be silent on ordinary inputs
    # ------------------------------------------------------------------
    h1_headers = [
        "Setting ID",
        "Optimization Layer",
        "System",
        "Tensor Program",
        "Precision",
        "Comparison Criterion",
        "Ordinary Input Source",
        "Ordinary Inputs Tested",
        "Ordinary Consistent Count",
        "Ordinary Consistency Rate (%)",
        "Ordinary Max L-inf Error",
        "Ordinary Mean Max L-inf Error",
        "Random Fuzz Inputs Tested",
        "Random Fuzz Consistent Count",
        "Random Fuzz Consistency Rate (%)",
        "Random Fuzz Max L-inf Error",
        "Targeted Search Evals Used",
        "Targeted Search Budget",
        "Targeted Discrepancy Found",
        "Phase Found",
        "Targeted Max L-inf Error",
        "Silent Drift (100% Ordinary + Targeted Discrepancy)",
        "Fresh-Process Replay Verified",
        "Saved Witness Path",
    ]
    h1_rows = []
    for r in results:
        sid = r["setting_id"]
        rf_n = r["targeted_random_fuzz_evals"]
        rf_c = r["targeted_random_fuzz_consistent_count"]
        rf_pct = (100.0 * rf_c / rf_n) if rf_n else 0.0
        rep_ok = replay.get(sid, {}).get("discrepancy_reproduced", r.get("witness_verification", {}).get("discrepancy_reproduced", False))
        h1_rows.append([
            sid,
            r["layer"],
            r["system"],
            r["program"],
            r["dtype"],
            r["comparison_criterion"],
            r["ordinary_source"],
            r["ordinary_num_inputs"],
            r["ordinary_consistent_count"],
            f"{100.0 * r['ordinary_consistency_rate']:.2f}%",
            _fmt_sci(r["ordinary_max_abs_error"]),
            _fmt_sci(r["ordinary_mean_max_abs_error"]),
            rf_n,
            rf_c,
            f"{rf_pct:.2f}%",
            _fmt_sci(r["targeted_random_fuzz_max_abs_error"]),
            r["targeted_evals_used"],
            r["targeted_budget"],
            "Yes" if r["targeted_discrepancy_found"] else "No",
            r["targeted_phase_found"],
            _fmt_sci(r["targeted_max_abs_error"]),
            "Yes" if r["silent_drift"] else "No",
            "Yes" if rep_ok else "No",
            r["witness_path"] or "N/A",
        ])

    # ------------------------------------------------------------------
    # Hypothesis 2: Semantic drift may occur across all evaluated settings
    # ------------------------------------------------------------------
    h2_headers = [
        "Setting ID",
        "Optimization Layer",
        "System",
        "Tensor Program",
        "Input Domain",
        "Optimization Configuration",
        "Precision",
        "Comparison Criterion",
        "Tolerance (tau)",
        "Search Budget",
        "Evals Used",
        "Evals to First Discrepancy",
        "Discrepancy Found",
        "First Violation Phase",
        "Worst Witness Phase",
        "Targeted Max L-inf Error",
        "Replay L-inf Error",
        "Witness In Domain",
        "Witness Deterministic",
        "Ordinary Consistent at Uniform tau=1e-3",
        "Targeted Exceeds Uniform tau=1e-3",
        "Compile Time (s)",
        "Eval Time (s)",
        "Run Status",
        "Saved Witness Path",
        "Scope & Notes",
    ]
    h2_rows = []
    for r in results:
        sid = r["setting_id"]
        extra = r.get("extra", {})
        rep = replay.get(sid, r.get("witness_verification", {}) or {})
        ord_1e3 = extra.get("ordinary_consistent_at_1e-3", "N/A (top-1 label)")
        tgt_1e3 = extra.get("targeted_exceeds_1e-3", "N/A (top-1 label)")
        if isinstance(ord_1e3, int):
            ord_1e3 = f"{ord_1e3}/{r['ordinary_num_inputs']}"
        if isinstance(tgt_1e3, bool):
            tgt_1e3 = "Yes" if tgt_1e3 else "No"
        h2_rows.append([
            sid,
            r["layer"],
            r["system"],
            r["program"],
            r["input_domain"],
            r["opt_config"],
            r["dtype"],
            r["comparison_criterion"],
            r["tolerance"] if r["tolerance"] is not None else "N/A (top-1)",
            r["targeted_budget"],
            r["targeted_evals_used"],
            r["targeted_evals_to_first_discrepancy"],
            "Yes" if r["targeted_discrepancy_found"] else "No",
            extra.get("first_violation_phase", r["targeted_phase_found"]),
            r["targeted_phase_found"],
            _fmt_sci(r["targeted_max_abs_error"]),
            _fmt_sci(rep.get("max_abs_error")),
            "Yes" if rep.get("in_domain") else "No",
            "Yes" if rep.get("deterministic") else "No",
            ord_1e3,
            tgt_1e3,
            r["compile_seconds"],
            r["eval_seconds"],
            r["status"],
            r["witness_path"] or "N/A",
            r["notes"],
        ])

    # ------------------------------------------------------------------
    # Hypothesis 3: Semantic drift can have security consequences
    # ------------------------------------------------------------------
    h3_headers = [
        "Case ID",
        "Source Setting ID",
        "Downstream Decision Scenario",
        "Run Status",
        "Deterministic Replay",
        "Downstream Decision Flipped",
        "Reference Decision",
        "Optimized Decision",
        "Max Abs Output / Logit Error",
        "Ref Top-2 Margin",
        "Additional Quantitative Details",
        "Search Evals / Budget",
        "Saved Witness Path",
        "Evidence Scope (Demonstrated Here vs arXiv:2509.11173)",
    ]
    setting_by_id = {r["setting_id"]: r for r in results}
    h3_rows = []
    for c in security["cases"]:
        cid = c["case_id"]
        sid = c["setting_id"]
        if cid == "S1":
            ref_dec = f"{c['ref_decision']} (p_pos={c['ref_positive_prob']:.8f})"
            opt_dec = f"{c['opt_decision']} (p_pos={c['opt_positive_prob']:.8f})"
            err = c["max_abs_logit_error"]
            margin = abs(c["ref_logits"][0] - c["ref_logits"][1])
            details = f"ref_logits={c['ref_logits']}; opt_logits={c['opt_logits']}"
            budget_str = f"Replayed C2 witness ({setting_by_id[sid]['targeted_evals_used']}/{setting_by_id[sid]['targeted_budget']})"
        elif cid == "S2":
            ref_dec = f"{c['ref_decision']} ({c['ref_class']})"
            opt_dec = f"{c['opt_decision']} ({c['opt_class']})"
            err = c["max_abs_logit_error"]
            margin = c["ref_top2_margin"]
            details = "Coarse-grained vehicle vs animal safety policy gate on unmodified 94.8%-acc VGG-16"
            budget_str = f"{c['search_evals_used']}/{c['search_budget']}"
        elif cid == "S3":
            ref_dec = f"token_id={c['ref_token_id']} ({c['ref_token_text']})"
            opt_dec = f"token_id={c['opt_token_id']} ({c['opt_token_text']})"
            err = c["max_abs_logit_error"]
            margin = c["ref_top2_margin"]
            details = "Greedy next-token decoding divergence at final sequence position (pos 127)"
            budget_str = f"Replayed C4 witness ({setting_by_id[sid]['targeted_evals_used']}/{setting_by_id[sid]['targeted_budget']})"
        elif cid == "S4":
            ref_dec = "Sign/Threshold baseline (PyTorch FP16)"
            opt_dec = f"{c['zero_threshold_sign_flips']}/{c['total_elements']} sign flips; {c['argmax_flipped_rows']}/{c['total_rows']} argmax row flips"
            err = c["max_abs_error"]
            margin = None
            details = f"Partial negative on row argmax (0/{c['total_rows']}); positive on zero-threshold sign gate ({c['zero_threshold_sign_flips']}/{c['total_elements']})"
            budget_str = f"Replayed K3 witness ({setting_by_id[sid]['targeted_evals_used']}/{setting_by_id[sid]['targeted_budget']})"
        else:
            ref_dec = str(c.get("ref_decision", "N/A"))
            opt_dec = str(c.get("opt_decision", "N/A"))
            err = c.get("max_abs_error")
            margin = None
            details = ""
            budget_str = "N/A"

        h3_rows.append([
            cid,
            sid,
            c["scenario"],
            c["status"],
            "Yes" if c.get("deterministic_replay") else "No",
            "Yes" if c.get("decision_flipped") else "No",
            ref_dec,
            opt_dec,
            _fmt_sci(err),
            _fmt_sci(margin) if margin is not None else "N/A",
            details,
            budget_str,
            c.get("witness_path", "N/A"),
            "Benign test on unmodified weights (demonstrated here); adversarial weight backdoor Dcl-BD (100% ASR evading 4 detectors) documented in arXiv:2509.11173 only.",
        ])

    os.makedirs(OUT_DIR, exist_ok=True)
    p1 = os.path.join(OUT_DIR, "hypothesis1_silent_drift.csv")
    p2 = os.path.join(OUT_DIR, "hypothesis2_cross_setting_drift.csv")
    p3 = os.path.join(OUT_DIR, "hypothesis3_security_consequences.csv")
    _write_csv(p1, h1_headers, h1_rows)
    _write_csv(p2, h2_headers, h2_rows)
    _write_csv(p3, h3_headers, h3_rows)

    written = [p1, p2, p3]

    # ------------------------------------------------------------------
    # Cross-Hardware Deployment (RTX 6000 Ada vs AGX Orin vs Orin Nano Super)
    # ------------------------------------------------------------------
    sheets = [
        ("H1_Silent_Drift", h1_headers, h1_rows),
        ("H2_Cross_Setting_Drift", h2_headers, h2_rows),
        ("H3_Security_Consequences", h3_headers, h3_rows),
    ]
    if os.path.isfile(CROSS_HW_PATH):
        with open(CROSS_HW_PATH, encoding="utf-8") as f:
            xhw = json.load(f)
        xhw_headers = [
            "Workload ID",
            "Tensor Program",
            "Input Domain",
            "Precision",
            "Device Pair (Ref -> Target)",
            "Status",
            "Ordinary Consistency",
            "Ordinary Bitwise-Equal Count",
            "Ordinary Max L-inf Error",
            "Fuzz Max L-inf Error",
            "Targeted Probe Outcome",
            "Targeted Max L-inf Error",
            "Silent Drift",
            "Saved Witness Path",
            "Notes",
        ]
        xhw_rows = []
        for r in xhw.get("comparisons", []):
            if r.get("status") != "completed":
                xhw_rows.append([
                    r["workload_id"], r["program"], r["domain"], r["dtype"],
                    r["pair_label"], "Planned", "N/A", "N/A", "N/A", "N/A",
                    "Planned (not yet measured)", "N/A", "N/A", "N/A",
                    r.get("reason", "Planned"),
                ])
                continue
            o = r["ordinary"]
            fz = r["fuzz"]
            tgt = r.get("boundary") or r.get("stress")
            if "num_flips" in tgt:
                tgt_str = f"{tgt['num_flips']}/{tgt['n']} top-1 flips"
            else:
                tgt_str = f"{tgt['num_violations']}/{tgt['n']} viol. (tau={tgt['tolerance']:g})"
            xhw_rows.append([
                r["workload_id"],
                r["program"],
                r["domain"],
                r["dtype"],
                r["pair_label"],
                "Completed",
                f"{o['consistent_count']}/{o['n']} ({100.0 * o['consistency_rate']:.2f}%)",
                f"{o['bitwise_equal_inputs']}/{o['n']}",
                _fmt_sci(o["max_abs_error"]),
                _fmt_sci(fz["max_abs_error"]),
                tgt_str,
                _fmt_sci(tgt["max_abs_error"]),
                "Yes" if r["silent_drift"] else "No",
                r.get("witness_path", "N/A"),
                "Bit-identical weights/inputs (SHA-256 verified), batch_size=1, strict FP32/FP16, cudnn.deterministic=True",
            ])
        p4 = os.path.join(OUT_DIR, "cross_hardware_drift.csv")
        _write_csv(p4, xhw_headers, xhw_rows)
        written.append(p4)
        sheets.append(("Cross_Hardware_Drift", xhw_headers, xhw_rows))

    # Also build a multi-sheet XLSX workbook (uses openpyxl if installed, else stdlib zipfile)
    xlsx_path = os.path.join(OUT_DIR, "rq1_1_results_by_hypothesis.xlsx")
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill

        wb = openpyxl.Workbook()
        wb.remove(wb.active)
        header_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
        header_font = Font(bold=True)
        for title, hdrs, rows in sheets:
            ws = wb.create_sheet(title=title)
            ws.append(list(hdrs))
            for col_idx in range(1, len(hdrs) + 1):
                cell = ws.cell(row=1, column=col_idx)
                cell.font = header_font
                cell.fill = header_fill
            for row in rows:
                ws.append(list(row))
            ws.freeze_panes = "A2"
            for col in ws.columns:
                max_len = max(len(str(c.value or "")) for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 3, 48)
        wb.save(xlsx_path)
    except ImportError:
        _write_xlsx_stdlib(xlsx_path, sheets)
    written.append(xlsx_path)

    for w in written:
        print(f"WROTE: {w}")
    return {"written": written}


def _col_letter(idx: int) -> str:
    s = ""
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        s = chr(65 + rem) + s
    return s


def _write_xlsx_stdlib(path: str, sheets: Sequence[Any]) -> None:
    """Write a clean multi-sheet OOXML .xlsx file using Python stdlib only."""
    import zipfile
    from xml.sax.saxutils import escape

    def sheet_xml(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
        all_rows = [headers] + list(rows)
        row_xmls = []
        for r_idx, row in enumerate(all_rows, start=1):
            cells = []
            style_attr = ' s="1"' if r_idx == 1 else ""
            for c_idx, val in enumerate(row, start=1):
                ref = f"{_col_letter(c_idx)}{r_idx}"
                if r_idx > 1 and isinstance(val, (int, float)) and not isinstance(val, bool):
                    cells.append(f'<c r="{ref}"><v>{val}</v></c>')
                else:
                    txt = escape("" if val is None else str(val))
                    cells.append(f'<c r="{ref}" t="inlineStr"{style_attr}><is><t>{txt}</t></is></c>')
            row_xmls.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetViews><sheetView workbookViewId="0">'
            '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
            '</sheetView></sheetViews>'
            f'<sheetData>{"".join(row_xmls)}</sheetData>'
            '</worksheet>'
        )

    sheet_entries = []
    rel_entries = []
    ct_entries = []
    for i, (name, _, _) in enumerate(sheets, start=1):
        sheet_entries.append(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>')
        rel_entries.append(
            f'<Relationship Id="rId{i}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i}.xml"/>'
        )
        ct_entries.append(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            f'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
    styles_rel_id = f"rId{len(sheets) + 1}"
    rel_entries.append(
        f'<Relationship Id="{styles_rel_id}" '
        f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        f'Target="styles.xml"/>'
    )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        f'{"".join(ct_entries)}</Types>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets>{"".join(sheet_entries)}</sheets></workbook>'
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'{"".join(rel_entries)}</Relationships>'
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><name val="Calibri"/></font>'
        '</fonts>'
        '<fills count="3">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFD9E1F2"/><bgColor indexed="64"/></patternFill></fill>'
        '</fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/>'
        '</cellXfs>'
        '</styleSheet>'
    )

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/styles.xml", styles_xml)
        for i, (_, hdrs, rows) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", sheet_xml(hdrs, rows))


if __name__ == "__main__":
    build_tables()
