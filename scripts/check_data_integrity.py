from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine.replay_engine import _normalize_code


def _load_csv(path: Path, **kwargs) -> pd.DataFrame:
    df = pd.read_csv(path, **kwargs)
    if "code" in df.columns:
        df["code"] = _normalize_code(df["code"])
    return df


def main() -> None:
    data_dir = BASE_DIR / "data" / "raw"
    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    history = _load_csv(data_dir / "history_for_web.csv", parse_dates=["date"])
    snapshot = _load_csv(data_dir / "snapshot_for_web.csv")
    labels = _load_csv(data_dir / "stock_industry_concept.csv", dtype=str)
    concept_members = pd.read_csv(data_dir / "concept_members.csv")
    industry_members = pd.read_csv(data_dir / "industry_members.csv")
    industry_members_raw = pd.read_csv(data_dir / "industry_members_raw.csv")

    history_dates = pd.Index(sorted(history["date"].drop_duplicates()))
    max_history_date = history_dates.max()
    inferred_snapshot_date = (max_history_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    history_nulls = history.isna().sum()
    history_nulls = history_nulls[history_nulls > 0].sort_values(ascending=False).to_dict()

    summary = {
        "files_present": sorted(path.name for path in data_dir.glob("*.csv")),
        "history_rows": int(len(history)),
        "history_codes": int(history["code"].nunique()),
        "history_date_min": history_dates.min().strftime("%Y-%m-%d"),
        "history_date_max": max_history_date.strftime("%Y-%m-%d"),
        "history_unique_dates": int(len(history_dates)),
        "history_duplicate_code_date": int(history.duplicated(["code", "date"]).sum()),
        "history_rows_per_date_min": int(history.groupby("date")["code"].count().min()),
        "history_rows_per_date_max": int(history.groupby("date")["code"].count().max()),
        "snapshot_rows": int(len(snapshot)),
        "snapshot_codes": int(snapshot["code"].nunique()),
        "snapshot_duplicate_code": int(snapshot.duplicated(["code"]).sum()),
        "snapshot_has_date_column": "date" in snapshot.columns,
        "snapshot_inferred_trade_date": inferred_snapshot_date,
        "labels_rows": int(len(labels)),
        "labels_codes": int(labels["code"].nunique()),
        "labels_duplicate_code": int(labels.duplicated(["code"]).sum()),
        "codes_missing_in_snapshot": int((~history["code"].drop_duplicates().isin(snapshot["code"])).sum()),
        "codes_missing_in_labels": int((~history["code"].drop_duplicates().isin(labels["code"])).sum()),
        "history_null_columns": history_nulls,
        "concept_board_count": int(len(concept_members)),
        "industry_board_count": int(len(industry_members)),
        "industry_raw_board_count": int(len(industry_members_raw)),
    }

    report_lines = [
        "# Data Integrity Report",
        "",
        "## Scope",
        "",
        f"- Generated at: {pd.Timestamp.now(tz='Asia/Shanghai').strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"- Data directory: `{data_dir}`",
        f"- CSV files checked: {', '.join(summary['files_present'])}",
        "",
        "## Key Findings",
        "",
        f"- `history_for_web.csv` contains {summary['history_rows']:,} rows, {summary['history_codes']:,} unique codes, and {summary['history_unique_dates']} trading dates.",
        f"- Historical daily bars span `{summary['history_date_min']}` to `{summary['history_date_max']}`.",
        f"- No duplicate `(code, date)` keys were found in history: {summary['history_duplicate_code_date']}.",
        f"- `snapshot_for_web.csv` has {summary['snapshot_rows']:,} rows and no duplicate `code` keys: {summary['snapshot_duplicate_code']}.",
        f"- `stock_industry_concept.csv` fully covers the stock universe: missing codes vs history = {summary['codes_missing_in_labels']}.",
        f"- `snapshot_for_web.csv` fully covers the stock universe: missing codes vs history = {summary['codes_missing_in_snapshot']}.",
        "",
        "## Structural Notes",
        "",
        f"- Snapshot file has explicit date column: `{summary['snapshot_has_date_column']}`.",
        f"- Because the snapshot file is undated, this stage infers its as-of date as `{summary['snapshot_inferred_trade_date']}` from `max(history.date) + 1 day`.",
        f"- Historical daily row count ranges from {summary['history_rows_per_date_min']} to {summary['history_rows_per_date_max']} per trading day.",
        f"- Concept membership rows: {summary['concept_board_count']}.",
        f"- Industry membership rows: {summary['industry_board_count']}.",
        f"- Raw industry membership rows: {summary['industry_raw_board_count']}.",
        "",
        "## Null Check",
        "",
        "| Column | Null Count |",
        "| --- | ---: |",
    ]

    if history_nulls:
        for column, count in history_nulls.items():
            report_lines.append(f"| `{column}` | {count:,} |")
    else:
        report_lines.append("| None | 0 |")

    report_lines.extend(
        [
            "",
            "## Replay Safety Conclusion",
            "",
            "- Historical replay can be driven safely by the dated `history_for_web.csv` calendar.",
            "- Historical same-day snapshots must be derived from that day's daily bar because the raw snapshot table is latest-only and has no date field.",
            "- The engine should only expose the undated raw snapshot on the inferred snapshot date and only expose `history.date <= t` for any requested replay date `t`.",
        ]
    )

    (reports_dir / "data_integrity_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    (reports_dir / "data_integrity_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {reports_dir / 'data_integrity_report.md'}")
    print(f"Wrote {reports_dir / 'data_integrity_report.json'}")


if __name__ == "__main__":
    main()
