from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine import DailyReplayEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a daily replay demo without future leakage.")
    parser.add_argument("--start-date", default="2023-10-24")
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--output-dir", default="reports/replay_demo")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = BASE_DIR / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    engine = DailyReplayEngine(data_dir=BASE_DIR / args.data_dir)
    rows: list[dict[str, object]] = []
    for bundle in engine.iter_bundles(start_date=args.start_date, end_date=args.end_date):
        rows.append(
            {
                "trade_date": bundle.trade_date.strftime("%Y-%m-%d"),
                "history_rows": int(len(bundle.historical)),
                "history_max_date": bundle.historical["date"].max().strftime("%Y-%m-%d"),
                "snapshot_rows": int(len(bundle.snapshot)),
                "labels_rows": int(len(bundle.labels)),
                "snapshot_source": bundle.snapshot_source,
            }
        )

    demo_df = pd.DataFrame(rows)
    demo_df.to_csv(output_dir / "replay_log.csv", index=False)

    preview_df = pd.concat([demo_df.head(3), demo_df.tail(3)]).drop_duplicates().reset_index(drop=True)
    summary_lines = [
        "# Replay Demo Summary",
        "",
        f"- Start date: `{args.start_date}`",
        f"- End date: `{demo_df['trade_date'].iloc[-1]}`",
        f"- Trading days replayed: {len(demo_df)}",
        f"- Snapshot mode on historical days: `{demo_df['snapshot_source'].mode().iloc[0]}`",
        "",
        "## Preview",
        "",
        preview_df.to_string(index=False),
    ]
    (output_dir / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    sample_date = demo_df["trade_date"].iloc[min(4, len(demo_df) - 1)]
    engine.write_bundle(sample_date, output_dir / "sample_bundle")

    print(f"Wrote {output_dir / 'replay_log.csv'}")
    print(f"Wrote {output_dir / 'summary.md'}")
    print(f"Wrote sample bundle for {sample_date} to {output_dir / 'sample_bundle'}")


if __name__ == "__main__":
    main()
