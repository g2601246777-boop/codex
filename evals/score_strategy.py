from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine import DailyReplayEngine
from engine.simulator import DailySimulator, SimulatorConfig, build_round_trip_frame, build_summary


DEFAULT_START_DATE = "2023-10-24"
DEFAULT_END_DATE = "2026-04-10"
DEFAULT_INITIAL_CASH = 5_000.0

FIXED_EVAL_RULES = {
    "min_trades": 2,
    "min_win_rate": 0.20,
    "min_ending_nav": 1.0,
    "max_drawdown_floor": -0.35,
}


def load_strategy_class(module_name: str, class_name: str) -> type:
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def instantiate_strategy(
    strategy_class: type,
    replay_engine: DailyReplayEngine,
    data_dir: Path,
) -> Any:
    return strategy_class(replay_engine=replay_engine, data_dir=data_dir)


def evaluate_strategy(
    strategy_module: str,
    strategy_class_name: str,
    start_date: str,
    end_date: str,
    output_dir: Path,
    initial_cash: float = DEFAULT_INITIAL_CASH,
    write_global_eval: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    replay_engine = DailyReplayEngine(data_dir=BASE_DIR / "data" / "raw")
    strategy_class = load_strategy_class(strategy_module, strategy_class_name)
    strategy = instantiate_strategy(strategy_class, replay_engine, BASE_DIR / "data" / "raw")

    simulator = DailySimulator(
        replay_engine=replay_engine,
        strategy=strategy,
        config=SimulatorConfig(initial_cash=initial_cash),
    )
    result = simulator.run(start_date=start_date, end_date=end_date, ledger_dir=output_dir / "ledger")

    trades = result["trades"]
    equity = result["equity_curve"]
    candidates = result["daily_candidates"]
    positions = result["positions"]
    summary = build_summary(trades, equity)
    round_trips = build_round_trip_frame(trades)
    average_holding_days = float(round_trips["holding_days"].mean()) if not round_trips.empty else 0.0

    score = calculate_score(summary)
    passed = passes_fixed_gate(summary)
    metrics = {
        **summary,
        "average_holding_days": average_holding_days,
        "score": score,
        "passed_fixed_gate": passed,
        "strategy_module": strategy_module,
        "strategy_class": strategy_class_name,
        "start_date": start_date,
        "end_date": end_date,
        "initial_cash": initial_cash,
        "fixed_eval_rules": FIXED_EVAL_RULES,
    }

    trades.to_csv(output_dir / "trades.csv", index=False)
    positions.to_csv(output_dir / "positions.csv", index=False)
    equity.to_csv(output_dir / "equity_curve.csv", index=False)
    candidates.to_csv(output_dir / "daily_candidates.csv", index=False)
    (output_dir / "summary.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(build_summary_markdown(metrics), encoding="utf-8")

    if write_global_eval:
        (BASE_DIR / "evals").mkdir(parents=True, exist_ok=True)
        (BASE_DIR / "evals" / "strategy_eval.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return metrics


def calculate_score(summary: dict[str, Any]) -> float:
    ending_nav = float(summary.get("ending_nav", 1.0))
    max_drawdown = float(summary.get("max_drawdown", 0.0))
    win_rate = float(summary.get("win_rate", 0.0))
    total_trades = int(summary.get("total_trades", 0))
    trade_penalty = 0.0 if total_trades <= 120 else (total_trades - 120) / 1000.0
    return float((ending_nav - 1.0) + max_drawdown * 0.40 + win_rate * 0.10 - trade_penalty)


def passes_fixed_gate(summary: dict[str, Any]) -> bool:
    return (
        int(summary.get("total_trades", 0)) >= FIXED_EVAL_RULES["min_trades"]
        and float(summary.get("win_rate", 0.0)) >= FIXED_EVAL_RULES["min_win_rate"]
        and float(summary.get("ending_nav", 1.0)) >= FIXED_EVAL_RULES["min_ending_nav"]
        and float(summary.get("max_drawdown", 0.0)) >= FIXED_EVAL_RULES["max_drawdown_floor"]
    )


def challenger_beats_current(challenger: dict[str, Any], current: dict[str, Any]) -> bool:
    if not passes_fixed_gate(challenger):
        return False
    return (
        float(challenger["ending_nav"]) >= float(current["ending_nav"]) * 1.03
        and float(challenger["max_drawdown"]) >= float(current["max_drawdown"])
        and float(challenger["score"]) > float(current["score"])
    )


def build_summary_markdown(metrics: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Strategy Evaluation",
            "",
            f"- Strategy: `{metrics['strategy_module']}.{metrics['strategy_class']}`",
            f"- Period: `{metrics['start_date']}` to `{metrics['end_date']}`",
            f"- Initial cash: `{metrics['initial_cash']:.2f}`",
            f"- Total trades: `{metrics['total_trades']}`",
            f"- Ending NAV: `{metrics['ending_nav']:.6f}`",
            f"- Max drawdown: `{metrics['max_drawdown']:.6%}`",
            f"- Win rate: `{metrics['win_rate']:.2%}`",
            f"- Average holding days: `{metrics['average_holding_days']:.2f}`",
            f"- Score: `{metrics['score']:.6f}`",
            f"- Passed fixed gate: `{metrics['passed_fixed_gate']}`",
            "",
            "## Fixed Evaluation Rules",
            "",
            f"- Minimum trades: `{FIXED_EVAL_RULES['min_trades']}`",
            f"- Minimum win rate: `{FIXED_EVAL_RULES['min_win_rate']:.2%}`",
            f"- Minimum ending NAV: `{FIXED_EVAL_RULES['min_ending_nav']:.2f}`",
            f"- Max drawdown floor: `{FIXED_EVAL_RULES['max_drawdown_floor']:.2%}`",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the fixed strategy evaluation.")
    parser.add_argument("--strategy-module", default="strategies.current_strategy")
    parser.add_argument("--strategy-class", default="CurrentStrategy")
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=DEFAULT_END_DATE)
    parser.add_argument("--initial-cash", type=float, default=DEFAULT_INITIAL_CASH)
    parser.add_argument("--output-dir", default=str(BASE_DIR / "reports" / "evals" / "current_strategy"))
    parser.add_argument("--write-global-eval", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate_strategy(
        strategy_module=args.strategy_module,
        strategy_class_name=args.strategy_class,
        start_date=args.start_date,
        end_date=args.end_date,
        output_dir=Path(args.output_dir),
        initial_cash=args.initial_cash,
        write_global_eval=args.write_global_eval,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
