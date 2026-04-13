from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from evals.score_strategy import DEFAULT_INITIAL_CASH, challenger_beats_current, evaluate_strategy


START_DATE = "2023-10-24"
END_DATE = "2026-04-10"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate and evaluate at most one monthly challenger.")
    parser.add_argument("--month", default="2026-04", help="YYYY-MM month key for challenger limit.")
    parser.add_argument("--start-date", default=START_DATE)
    parser.add_argument("--end-date", default=END_DATE)
    parser.add_argument("--force", action="store_true", help="Rebuild this month's challenger proposal.")
    return parser.parse_args()


def write_challenger(month: str, force: bool = False) -> tuple[str, str, Path]:
    safe_month = month.replace("-", "_")
    challenger_dir = BASE_DIR / "strategies" / "challengers"
    challenger_dir.mkdir(parents=True, exist_ok=True)
    init_file = challenger_dir / "__init__.py"
    if not init_file.exists():
        init_file.write_text('"""Monthly challenger strategy proposals."""\n', encoding="utf-8")
    challenger_path = challenger_dir / f"challenger_{safe_month}.py"
    if challenger_path.exists() and not force:
        return f"strategies.challengers.challenger_{safe_month}", "ChallengerStrategy", challenger_path

    source = f'''from __future__ import annotations

from pathlib import Path

from engine.replay_engine import DailyReplayEngine
from strategies.leader_short_v2 import LeaderShortV2Config, LeaderShortV2Strategy


class ChallengerStrategy(LeaderShortV2Strategy):
    """Single monthly challenger for {month}.

    This is a conservative 龙头超短 candidate derived from current V2 diagnosis.
    It tightens pseudo-leader and overheat filters, but it must not replace
    current_strategy.py automatically.
    """

    strategy_name = "challenger_{safe_month}"

    def __init__(self, replay_engine: DailyReplayEngine, data_dir: str | Path = "data/raw") -> None:
        config = LeaderShortV2Config(
            max_candidates=1,
            max_active_positions=1,
            top_board_count=1,
            min_pct_change=8.0,
            max_pct_change=16.0,
            min_return_3d=0.12,
            max_return_3d=0.45,
            min_turnover_3d=5.0,
            min_amount_3d=300_000_000.0,
            min_board_heat=32.0,
            min_leader_score=0.95,
            min_board_strength_count=5,
            min_board_limit_like_count=3,
            hold_days=2,
            stop_loss_pct=-2.5,
            weak_pct_change=3.5,
            weak_intraday_return=-0.025,
            board_cooldown_ratio=0.78,
        )
        super().__init__(replay_engine=replay_engine, data_dir=data_dir, config=config)
'''
    challenger_path.write_text(source, encoding="utf-8")
    return f"strategies.challengers.challenger_{safe_month}", "ChallengerStrategy", challenger_path


def main() -> None:
    args = parse_args()
    month_dir = BASE_DIR / "reports" / "monthly_upgrade" / args.month
    decision_path = month_dir / "upgrade_decision.json"
    if decision_path.exists() and not args.force:
        print(f"Skipped: monthly challenger already exists at {decision_path}")
        return

    month_dir.mkdir(parents=True, exist_ok=True)
    challenger_module, challenger_class, challenger_path = write_challenger(args.month, force=args.force)

    current_metrics = evaluate_strategy(
        strategy_module="strategies.current_strategy",
        strategy_class_name="CurrentStrategy",
        start_date=args.start_date,
        end_date=args.end_date,
        output_dir=month_dir / "current_eval",
        initial_cash=DEFAULT_INITIAL_CASH,
    )
    challenger_metrics = evaluate_strategy(
        strategy_module=challenger_module,
        strategy_class_name=challenger_class,
        start_date=args.start_date,
        end_date=args.end_date,
        output_dir=month_dir / "challenger_eval",
        initial_cash=DEFAULT_INITIAL_CASH,
    )

    allow_upgrade = challenger_beats_current(challenger_metrics, current_metrics)
    decision = {
        "month": args.month,
        "candidate_file": str(challenger_path.relative_to(BASE_DIR)),
        "current": current_metrics,
        "challenger": challenger_metrics,
        "recommendation": "manual_review_upgrade_candidate" if allow_upgrade else "keep_current",
        "auto_replaced_current_strategy": False,
        "reason": (
            "Challenger passed fixed gate and beat current on NAV, drawdown, and score."
            if allow_upgrade
            else "Challenger did not clear the fixed upgrade gate; keep current_strategy.py unchanged."
        ),
    }
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")

    report = "\n".join(
        [
            "# Monthly Upgrade Report",
            "",
            f"- Month: `{args.month}`",
            f"- Candidate file: `{decision['candidate_file']}`",
            f"- Recommendation: `{decision['recommendation']}`",
            "- Auto replacement: `False`",
            "",
            "## Current",
            "",
            f"- Ending NAV: `{current_metrics['ending_nav']:.6f}`",
            f"- Max drawdown: `{current_metrics['max_drawdown']:.6%}`",
            f"- Win rate: `{current_metrics['win_rate']:.2%}`",
            f"- Total trades: `{current_metrics['total_trades']}`",
            f"- Score: `{current_metrics['score']:.6f}`",
            "",
            "## Challenger",
            "",
            f"- Ending NAV: `{challenger_metrics['ending_nav']:.6f}`",
            f"- Max drawdown: `{challenger_metrics['max_drawdown']:.6%}`",
            f"- Win rate: `{challenger_metrics['win_rate']:.2%}`",
            f"- Total trades: `{challenger_metrics['total_trades']}`",
            f"- Score: `{challenger_metrics['score']:.6f}`",
            "",
            "## Fixed Gate",
            "",
            f"- Current passed: `{current_metrics['passed_fixed_gate']}`",
            f"- Challenger passed: `{challenger_metrics['passed_fixed_gate']}`",
            f"- Decision reason: {decision['reason']}",
        ]
    )
    (month_dir / "upgrade_report.md").write_text(report, encoding="utf-8")
    print(f"Wrote {challenger_path}")
    print(f"Wrote {month_dir / 'upgrade_report.md'}")
    print(f"Wrote {decision_path}")


if __name__ == "__main__":
    main()
