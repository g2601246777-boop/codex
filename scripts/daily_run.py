from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine import DailyReplayEngine
from engine.simulator import DailySimulator, SimulatorConfig, build_round_trip_frame, build_summary
from strategies.current_strategy import CurrentStrategy


INITIAL_CASH = 5_000.0
START_DATE = "2023-10-24"


def _latest_available_date() -> str:
    replay_engine = DailyReplayEngine(data_dir=BASE_DIR / "data" / "raw")
    return replay_engine.max_history_date.strftime("%Y-%m-%d")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run current strategy through one simulation date.")
    parser.add_argument("--date", default=None, help="Simulation date, inclusive. Defaults to latest raw history date.")
    parser.add_argument("--start-date", default=START_DATE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_date = args.date or _latest_available_date()
    replay_engine = DailyReplayEngine(data_dir=BASE_DIR / "data" / "raw")
    if run_date not in {date.strftime("%Y-%m-%d") for date in replay_engine.trading_dates}:
        raise ValueError(f"{run_date} is not an available trading date in raw history.")

    strategy = CurrentStrategy(replay_engine=replay_engine, data_dir=BASE_DIR / "data" / "raw")
    simulator = DailySimulator(
        replay_engine=replay_engine,
        strategy=strategy,
        config=SimulatorConfig(initial_cash=INITIAL_CASH),
    )
    result = simulator.run(start_date=args.start_date, end_date=run_date, ledger_dir=BASE_DIR / "ledger")

    summary = build_summary(result["trades"], result["equity_curve"])
    round_trips = build_round_trip_frame(result["trades"])
    average_holding_days = float(round_trips["holding_days"].mean()) if not round_trips.empty else 0.0
    metrics = {
        **summary,
        "average_holding_days": average_holding_days,
        "strategy_name": "current_strategy_v2",
        "start_date": args.start_date,
        "end_date": run_date,
        "initial_cash": INITIAL_CASH,
    }

    report_dir = BASE_DIR / "reports" / "daily_run" / run_date
    report_dir.mkdir(parents=True, exist_ok=True)
    result["trades"].to_csv(report_dir / "trades.csv", index=False)
    result["positions"].to_csv(report_dir / "positions.csv", index=False)
    result["equity_curve"].to_csv(report_dir / "equity_curve.csv", index=False)
    result["daily_candidates"].to_csv(report_dir / "daily_candidates.csv", index=False)
    (report_dir / "summary.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_text = "\n".join(
        [
            "# Daily Run Report",
            "",
            f"- Run date: `{run_date}`",
            f"- Strategy: `current_strategy_v2`",
            f"- Initial cash: `{INITIAL_CASH:.2f}`",
            f"- Total trades: `{metrics['total_trades']}`",
            f"- Ending NAV: `{metrics['ending_nav']:.6f}`",
            f"- Max drawdown: `{metrics['max_drawdown']:.6%}`",
            f"- Win rate: `{metrics['win_rate']:.2%}`",
            f"- Average holding days: `{average_holding_days:.2f}`",
            "",
            "This run uses only raw records with `date <= run_date` through the replay engine.",
        ]
    )
    (report_dir / "summary.md").write_text(summary_text, encoding="utf-8")
    (BASE_DIR / "reports" / "daily_report.md").write_text(summary_text, encoding="utf-8")
    (BASE_DIR / "evals" / "strategy_eval.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Wrote {BASE_DIR / 'ledger' / 'trades.csv'}")
    print(f"Wrote {BASE_DIR / 'ledger' / 'positions.csv'}")
    print(f"Wrote {BASE_DIR / 'ledger' / 'equity_curve.csv'}")
    print(f"Wrote {report_dir / 'summary.md'}")
    print(f"Wrote {BASE_DIR / 'evals' / 'strategy_eval.json'}")


if __name__ == "__main__":
    main()
