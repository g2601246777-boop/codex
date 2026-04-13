from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine import DailyReplayEngine
from engine.simulator import DailySimulator, SimulatorConfig, build_round_trip_frame, build_summary
from strategies import LeaderShortV3Config, LeaderShortV3Strategy


def main() -> None:
    start_date = "2023-10-24"
    end_date = "2026-04-10"
    ledger_dir = BASE_DIR / "ledger"
    report_dir = BASE_DIR / "reports" / "leader_v3"
    report_dir.mkdir(parents=True, exist_ok=True)

    replay_engine = DailyReplayEngine(data_dir=BASE_DIR / "data" / "raw")
    strategy = LeaderShortV3Strategy(
        replay_engine=replay_engine,
        data_dir=BASE_DIR / "data" / "raw",
        config=LeaderShortV3Config(),
    )
    simulator = DailySimulator(
        replay_engine=replay_engine,
        strategy=strategy,
        config=SimulatorConfig(),
    )
    result = simulator.run(start_date=start_date, end_date=end_date, ledger_dir=ledger_dir)

    summary = build_summary(result["trades"], result["equity_curve"])
    round_trips = build_round_trip_frame(result["trades"])
    average_holding_days = float(round_trips["holding_days"].mean()) if not round_trips.empty else 0.0

    result["daily_candidates"].to_csv(report_dir / "daily_candidates.csv", index=False)
    result["equity_curve"].to_csv(report_dir / "equity_curve.csv", index=False)
    result["trades"].to_csv(report_dir / "trades.csv", index=False)

    summary_lines = [
        "# Leader Short V3 Summary",
        "",
        "## V3 相比 V2 改了什么",
        "",
        "- V3 只保留 1 个主线板块，继续每天最多 1 只候选，有持仓或待执行订单时空仓。",
        "- V3 要求更高的板块内相对地位：更高 `leader_score`、涨幅排名、成交额排名和换手排名。",
        "- V3 加入日线可见的承接代理：信号日收盘相对日内位置、收盘相对开盘强度，过滤弱收盘和长上影高位票。",
        "- V3 对 3 日过热和单日极端追高更敏感，超过过热惩罚阈值直接剔除。",
        "- V3 不增加交易次数，机会不够核心时直接空仓；仍不使用分钟级封板、竞价或盘口未来信息。",
        "",
        "## 绩效",
        "",
        f"- 期末净值: {summary['ending_nav']:.6f}",
        f"- 最大回撤: {summary['max_drawdown']:.6%}",
        f"- 胜率: {summary['win_rate']:.2%}",
        f"- 平均持有天数: {average_holding_days:.2f}",
        f"- 总交易次数: {summary['total_trades']}",
        "",
        "## V3 仍然存在的 3 个最大缺陷",
        "",
        "- 仍然没有分钟级封板质量、竞价强弱、排板失败、炸板回封等真实龙头超短核心数据。",
        "- 收盘位置和日内涨幅只是日线承接代理，不能替代次日竞价和盘中承接确认。",
        "- 静态行业/概念标签仍可能误判主线题材强度，无法识别新闻驱动和题材切换节奏。",
    ]
    summary_text = "\n".join(summary_lines)
    (report_dir / "summary.md").write_text(summary_text, encoding="utf-8")
    (report_dir / "summary.json").write_text(
        json.dumps(
            {
                **summary,
                "average_holding_days": average_holding_days,
                "start_date": start_date,
                "end_date": end_date,
                "strategy_name": "leader_short_v3",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (BASE_DIR / "evals").mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "reports" / "daily_report.md").write_text(summary_text, encoding="utf-8")
    (BASE_DIR / "evals" / "strategy_eval.json").write_text(
        json.dumps(
            {
                **summary,
                "average_holding_days": average_holding_days,
                "strategy_name": "leader_short_v3",
                "start_date": start_date,
                "end_date": end_date,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Wrote {report_dir / 'summary.md'}")
    print(f"Wrote {report_dir / 'daily_candidates.csv'}")
    print(f"Wrote {report_dir / 'equity_curve.csv'}")
    print(f"Wrote {report_dir / 'trades.csv'}")
    print(f"Wrote {BASE_DIR / 'reports' / 'daily_report.md'}")
    print(f"Wrote {BASE_DIR / 'evals' / 'strategy_eval.json'}")


if __name__ == "__main__":
    main()
