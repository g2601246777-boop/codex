from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine import DailyReplayEngine
from engine.simulator import DailySimulator, FixedHoldEqualWeightStrategy, SimulatorConfig, build_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a daily simulation demo with a placeholder strategy.")
    parser.add_argument("--start-date", default="2023-10-24")
    parser.add_argument("--end-date", default="2026-04-10")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--ledger-dir", default="ledger")
    parser.add_argument("--summary-dir", default="reports/sim_demo")
    parser.add_argument("--initial-cash", type=float, default=1_000_000.0)
    parser.add_argument("--hold-days", type=int, default=3)
    parser.add_argument("--max-new-positions", type=int, default=3)
    parser.add_argument("--commission-rate", type=float, default=0.0003)
    parser.add_argument("--commission-min", type=float, default=0.0)
    parser.add_argument("--stamp-duty-rate", type=float, default=0.001)
    parser.add_argument("--slippage-rate", type=float, default=0.0005)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_dir = BASE_DIR / args.summary_dir
    summary_dir.mkdir(parents=True, exist_ok=True)

    replay_engine = DailyReplayEngine(data_dir=BASE_DIR / args.data_dir)
    strategy = FixedHoldEqualWeightStrategy(
        hold_days=args.hold_days,
        max_new_positions=args.max_new_positions,
    )
    config = SimulatorConfig(
        initial_cash=args.initial_cash,
        commission_rate=args.commission_rate,
        commission_min=args.commission_min,
        stamp_duty_rate=args.stamp_duty_rate,
        slippage_rate=args.slippage_rate,
    )
    simulator = DailySimulator(replay_engine=replay_engine, strategy=strategy, config=config)
    result = simulator.run(
        start_date=args.start_date,
        end_date=args.end_date,
        ledger_dir=BASE_DIR / args.ledger_dir,
    )

    summary = build_summary(result["trades"], result["equity_curve"])
    summary["start_date"] = args.start_date
    summary["end_date"] = args.end_date
    summary["hold_days"] = args.hold_days
    summary["max_new_positions"] = args.max_new_positions

    summary_lines = [
        "# Simulation Summary",
        "",
        f"- Start date: `{args.start_date}`",
        f"- End date: `{args.end_date}`",
        f"- Total trades: {summary['total_trades']}",
        f"- Ending NAV: {summary['ending_nav']:.6f}",
        f"- Max drawdown: {summary['max_drawdown']:.6%}",
        f"- Win rate: {summary['win_rate']:.2%}",
    ]
    (summary_dir / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")
    (summary_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {BASE_DIR / args.ledger_dir / 'trades.csv'}")
    print(f"Wrote {BASE_DIR / args.ledger_dir / 'positions.csv'}")
    print(f"Wrote {BASE_DIR / args.ledger_dir / 'equity_curve.csv'}")
    print(f"Wrote {summary_dir / 'summary.md'}")
    print(f"Wrote {summary_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
