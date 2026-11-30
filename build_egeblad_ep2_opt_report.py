#!/usr/bin/env python3
"""Build an EP2 optimization PDF report from SLURM output logs.

This mirrors the style of the EP3 consolidated PDFs and is intended for cases
where JSON result files are unavailable locally but solver logs are present.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


INSTANCE_RE = re.compile(r"results_EG2D_opt/(ep2-\d+-[A-Z]-[CR]-\d+)\.json")
BEST_RE = re.compile(
    r"Best objective\s+([0-9.eE+\-]+),\s+best bound\s+([0-9.eE+\-]+),\s+gap\s+([0-9.]+)%"
)
RUNTIME_RE = re.compile(r"Explored .* in ([0-9.]+) seconds")


@dataclass
class Record:
    instance: str
    n: int
    best: float
    upper_bound: float
    gap_pct: float
    proven_optimal: bool
    runtime_s: float | None
    log_file: str


def parse_log(path: Path) -> Record | None:
    text = path.read_text(encoding="utf-8", errors="replace")
    instance_match = INSTANCE_RE.search(text)
    if not instance_match:
        return None

    best_matches = list(BEST_RE.finditer(text))
    if not best_matches:
        raise ValueError(f"{path}: no 'Best objective ...' line found")
    best_obj, best_bound, gap_pct = best_matches[-1].groups()

    runtime_matches = list(RUNTIME_RE.finditer(text))
    runtime = float(runtime_matches[-1].group(1)) if runtime_matches else None

    instance = instance_match.group(1)
    n = int(instance.split("-")[1])
    proven = "Optimal solution found" in text and "Optimality not proven" not in text

    return Record(
        instance=instance,
        n=n,
        best=float(best_obj),
        upper_bound=float(best_bound),
        gap_pct=float(gap_pct),
        proven_optimal=proven,
        runtime_s=runtime,
        log_file=path.name,
    )


def gather_records(log_dir: Path) -> list[Record]:
    records: dict[str, Record] = {}
    for log in sorted(log_dir.glob("slurm-*.out")):
        parsed = parse_log(log)
        if parsed is None:
            continue
        records[parsed.instance] = parsed
    return sorted(records.values(), key=lambda r: (r.n, r.instance))


def _pct(value: float) -> str:
    return f"{value:.2f}%"


def _intish(value: float) -> str:
    return f"{value:,.0f}"


def _runtime(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value >= 3600:
        return f"{value / 3600:.2f} h"
    if value >= 60:
        return f"{value / 60:.1f} m"
    return f"{value:.1f} s"


def _draw_header_footer(fig, title: str, subtitle: str, footer: str):
    fig.text(0.5, 0.965, title, ha="center", va="top", fontsize=18, fontweight="bold")
    fig.text(0.5, 0.935, subtitle, ha="center", va="top", fontsize=11)
    fig.text(0.5, 0.03, footer, ha="center", va="bottom", fontsize=9, color="#444444")


def _summary_page(pdf: PdfPages, records: list[Record], generated: str):
    proven = sum(1 for r in records if r.proven_optimal)
    unresolved = len(records) - proven
    mean_gap = mean(r.gap_pct for r in records) if records else 0.0
    med_gap = median(r.gap_pct for r in records) if records else 0.0
    max_gap = max((r.gap_pct for r in records), default=0.0)
    max_row = max(records, key=lambda r: r.gap_pct) if records else None

    by_n = defaultdict(list)
    for row in records:
        by_n[row.n].append(row)

    fig = plt.figure(figsize=(11.69, 8.27))
    _draw_header_footer(
        fig,
        "EG2D OPTIMIZATION / COMPLETE SUMMARY",
        f"Egeblad EP2 exact optimization results | Consolidated through {generated}",
        f"EP2 | Exact optimization | Generated {generated} | 1",
    )

    fig.text(0.10, 0.80, f"{proven} / {len(records)}", fontsize=32, fontweight="bold")
    fig.text(0.10, 0.76, "proven optimal", fontsize=11)
    fig.text(0.36, 0.80, f"{unresolved}", fontsize=32, fontweight="bold")
    fig.text(0.36, 0.76, "unresolved instances", fontsize=11)
    fig.text(0.54, 0.80, _pct(mean_gap), fontsize=32, fontweight="bold")
    fig.text(0.54, 0.76, "overall mean gap", fontsize=11)

    fig.text(0.10, 0.69, "Results by problem size", fontsize=13, fontweight="bold")
    header = ["Rectangles", "Instances", "Proven optimal", "Unresolved", "Mean gap", "Median gap"]
    table_rows = []
    for n in (30, 50, 100, 200):
        rows = by_n.get(n, [])
        if rows:
            p = sum(r.proven_optimal for r in rows)
            table_rows.append([
                str(n),
                str(len(rows)),
                str(p),
                str(len(rows) - p),
                _pct(mean(r.gap_pct for r in rows)),
                _pct(median(r.gap_pct for r in rows)),
            ])
        else:
            table_rows.append([str(n), "0", "0", "0", "n/a", "n/a"])

    table_rows.append([
        "All",
        str(len(records)),
        str(proven),
        str(unresolved),
        _pct(mean_gap),
        _pct(med_gap),
    ])

    ax = fig.add_axes([0.10, 0.49, 0.80, 0.17])
    ax.axis("off")
    tab = ax.table(cellText=table_rows, colLabels=header, loc="center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(10)
    tab.scale(1.0, 1.5)

    fig.text(0.10, 0.41, "Scope and interpretation", fontsize=12, fontweight="bold")
    if max_row:
        fig.text(
            0.10,
            0.37,
            f"Largest remaining gap: {_pct(max_gap)} on {max_row.instance}.",
            fontsize=10,
        )
    fig.text(
        0.10,
        0.34,
        "Rows are reconstructed from SLURM logs by parsing the final 'Best objective' line.",
        fontsize=10,
    )
    fig.text(
        0.10,
        0.31,
        "Gap = 100(upper bound - best packing value)/best packing value.",
        fontsize=10,
    )
    fig.text(
        0.10,
        0.28,
        "A zero gap and Gurobi 'Optimal solution found' imply a proven optimum for that run.",
        fontsize=10,
    )
    fig.text(
        0.10,
        0.25,
        "This report does not re-run the solver; it consolidates existing logs in results_EG2D_opt/.",
        fontsize=10,
    )

    pdf.savefig(fig)
    plt.close(fig)


def _cohort_page(pdf: PdfPages, n: int, rows: list[Record], generated: str, page_no: int):
    rows = sorted(rows, key=lambda r: r.instance)
    proven = sum(r.proven_optimal for r in rows)
    unresolved = len(rows) - proven
    mean_gap = mean(r.gap_pct for r in rows) if rows else 0.0

    fig = plt.figure(figsize=(11.69, 8.27))
    _draw_header_footer(
        fig,
        f"{n}-RECTANGLE RESULTS",
        f"Egeblad EP2 | {len(rows)} instances | From SLURM log consolidation",
        f"EP2 | Exact optimization | Generated {generated} | {page_no}",
    )

    fig.text(0.08, 0.87, f"{proven} / {len(rows)}", fontsize=20, fontweight="bold")
    fig.text(0.08, 0.84, "proven optimal", fontsize=10)
    fig.text(0.30, 0.87, _pct(mean_gap), fontsize=20, fontweight="bold")
    fig.text(0.30, 0.84, "mean remaining gap", fontsize=10)
    fig.text(0.47, 0.87, str(unresolved), fontsize=20, fontweight="bold")
    fig.text(0.47, 0.84, "unresolved", fontsize=10)

    if rows:
        col_labels = ["Instance", "Best", "UB", "Gap", "Proven", "Runtime"]
        cell_data = [
            [
                r.instance,
                _intish(r.best),
                _intish(r.upper_bound),
                _pct(r.gap_pct),
                "Yes" if r.proven_optimal else "No",
                _runtime(r.runtime_s),
            ]
            for r in rows
        ]

        ax = fig.add_axes([0.05, 0.10, 0.90, 0.70])
        ax.axis("off")
        tab = ax.table(cellText=cell_data, colLabels=col_labels, loc="upper center", cellLoc="center")
        tab.auto_set_font_size(False)
        tab.set_fontsize(8.5)
        tab.scale(1.0, 1.2)

        for row_index, record in enumerate(rows, start=1):
            if record.proven_optimal:
                tab[(row_index, 4)].set_text_props(color="#1b7f1b", fontweight="bold")
    else:
        fig.text(0.5, 0.45, f"No parsed records found for n={n}.", ha="center", fontsize=12)
        fig.text(0.5, 0.41, "Check log directory completeness.", ha="center", fontsize=10)

    pdf.savefig(fig)
    plt.close(fig)


def build_pdf(records: list[Record], output_pdf: Path, output_json: Path):
    generated = datetime.now().strftime("%d %B %Y")
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_on": generated,
        "records": [asdict(r) for r in records],
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with PdfPages(output_pdf) as pdf:
        _summary_page(pdf, records, generated)
        page_no = 2
        by_n = defaultdict(list)
        for r in records:
            by_n[r.n].append(r)
        for n in (30, 50, 100, 200):
            _cohort_page(pdf, n, by_n.get(n, []), generated, page_no)
            page_no += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=Path("results_EG2D_opt"))
    parser.add_argument("--output", type=Path, default=Path("egeblad_ep2_opt_chef.pdf"))
    parser.add_argument("--data-json", type=Path,
                        default=Path("egeblad_ep2_opt_chef_data.json"))
    args = parser.parse_args()

    records = gather_records(args.log_dir)
    if not records:
        raise SystemExit(f"No EG2D records found in {args.log_dir}")

    expected = 80
    if len(records) != expected:
        print(f"Warning: expected {expected} records, found {len(records)}", flush=True)

    build_pdf(records, args.output, args.data_json)
    print(f"Wrote {args.output}")
    print(f"Wrote {args.data_json}")


if __name__ == "__main__":
    main()
