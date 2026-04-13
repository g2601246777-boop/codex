from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine import DailyReplayEngine
from engine.simulator import DailySimulator, SimulatorConfig, build_round_trip_frame, build_summary
from strategies import LeaderShortV2Config, LeaderShortV2Strategy


def main() -> None:
    start_date = "2023-10-24"
    end_date = "2026-04-10"
    ledger_dir = BASE_DIR / "ledger"
    report_dir = BASE_DIR / "reports" / "leader_v2"
    report_dir.mkdir(parents=True, exist_ok=True)

    replay_engine = DailyReplayEngine(data_dir=BASE_DIR / "data" / "raw")
    strategy = LeaderShortV2Strategy(
        replay_engine=replay_engine,
        data_dir=BASE_DIR / "data" / "raw",
        config=LeaderShortV2Config(),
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
        "# Leader Short V2 Summary",
        "",
        "## V2 相比 V1 改了什么",
        "",
        "- V1 是先找大量日线强势股再排序；V2 先找少数主线高热板块，再只选板块内相对地位最强的核心股。",
        "- V1 每天最多 3 只且可连续开仓；V2 每天最多 1 只，有持仓或待执行订单时直接空仓。",
        "- V1 对涨得好的股票奖励偏多；V2 对极端追高和 3 日过热加入硬过滤与分数惩罚。",
        "- V1 主要靠固定持有上限退出；V2 对弱承接、板块降温、龙头分下降做更快退出。",
        "- V2 仍然不使用分钟级封板、竞价、排板、炸板数据，不假装拥有这些信息。",
        "",
        "## 绩效",
        "",
        f"- 期末净值: {summary['ending_nav']:.6f}",
        f"- 最大回撤: {summary['max_drawdown']:.6%}",
        f"- 胜率: {summary['win_rate']:.2%}",
        f"- 平均持有天数: {average_holding_days:.2f}",
        f"- 总交易次数: {summary['total_trades']}",
        "",
        "## V2 仍然存在的 3 个最大缺陷",
        "",
        "- 仍然没有分钟级封板质量、竞价强弱、炸板回封、盘口承接，龙头超短的核心盘中确认只能缺失。",
        "- 板块热度仍来自静态行业/概念标签和日线横截面，不能识别新闻驱动、题材主次和真实市场叙事。",
        "- 次日开盘统一成交仍然过于简化，无法表达高标龙头常见的一字板买不到、排板失败和炸板滑点。",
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
                "strategy_name": "leader_short_v2",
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


if __name__ == "__main__":
    main()
