from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from engine import DailyReplayEngine
from engine.simulator import DailySimulator, SimulatorConfig, build_round_trip_frame, build_summary
from strategies import LeaderShortV1Config, LeaderShortV1Strategy


def main() -> None:
    start_date = '2023-10-24'
    end_date = '2026-04-10'
    ledger_dir = BASE_DIR / 'ledger'
    report_dir = BASE_DIR / 'reports' / 'leader_v1'
    report_dir.mkdir(parents=True, exist_ok=True)

    replay_engine = DailyReplayEngine(data_dir=BASE_DIR / 'data' / 'raw')
    strategy = LeaderShortV1Strategy(
        replay_engine=replay_engine,
        data_dir=BASE_DIR / 'data' / 'raw',
        config=LeaderShortV1Config(),
    )
    simulator = DailySimulator(
        replay_engine=replay_engine,
        strategy=strategy,
        config=SimulatorConfig(),
    )
    result = simulator.run(start_date=start_date, end_date=end_date, ledger_dir=ledger_dir)

    summary = build_summary(result['trades'], result['equity_curve'])
    round_trips = build_round_trip_frame(result['trades'])
    average_holding_days = float(round_trips['holding_days'].mean()) if not round_trips.empty else 0.0

    result['daily_candidates'].to_csv(report_dir / 'daily_candidates.csv', index=False)
    result['equity_curve'].to_csv(report_dir / 'equity_curve.csv', index=False)
    result['trades'].to_csv(report_dir / 'trades.csv', index=False)

    summary_lines = [
        '# Leader Short V1 Summary',
        '',
        '## 策略规则概要',
        '',
        '- 只使用日线历史、当日 snapshot 派生数据、行业概念标签与板块成员表。',
        '- 先筛选当日强势股：当日涨幅、近 3 日涨幅、近 3 日换手和成交额都必须过门槛。',
        '- 再计算板块热度：热点板块由当日板块内头部涨幅、强势股数量、近似涨停数量共同决定。',
        '- 再计算龙头辨识度：个股在所属行业或概念里按涨幅、成交额、换手做截面排名，取最强板块结果。',
        '- 次日开盘等权买入，持有最多 3 个交易日；若单日跌幅过大或板块明显降温则提前退出。',
        '- 后续升级点：当前没有分钟级封板质量、竞价强弱、炸板回封、盘口承接等龙头超短核心盘中因子。',
        '',
        '## 绩效',
        '',
        f"- 期末净值: {summary['ending_nav']:.6f}",
        f"- 最大回撤: {summary['max_drawdown']:.6%}",
        f"- 胜率: {summary['win_rate']:.2%}",
        f"- 平均持有天数: {average_holding_days:.2f}",
        '',
        '## 当前 V1 最大缺陷',
        '',
        '- 没有真实涨停封单、开板回封、竞价强弱等分钟级信息，只能用日线涨幅和板块热度近似替代。',
        '- 板块热度完全来自静态标签和当日横截面统计，无法识别题材叠加的先后主次与新闻驱动强度。',
        '- 买卖统一按次日开盘成交，无法表达龙头超短里常见的打板成交失败、排板、炸板滑点差异。',
    ]
    summary_text = '\n'.join(summary_lines)
    (report_dir / 'summary.md').write_text(summary_text, encoding='utf-8')
    (report_dir / 'summary.json').write_text(
        json.dumps(
            {
                **summary,
                'average_holding_days': average_holding_days,
                'start_date': start_date,
                'end_date': end_date,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding='utf-8',
    )
    (BASE_DIR / 'reports' / 'daily_report.md').write_text(summary_text, encoding='utf-8')
    (BASE_DIR / 'evals' / 'strategy_eval.json').write_text(
        json.dumps(
            {
                **summary,
                'average_holding_days': average_holding_days,
                'strategy_name': 'leader_short_v1',
                'start_date': start_date,
                'end_date': end_date,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding='utf-8',
    )

    print(f"Wrote {report_dir / 'summary.md'}")
    print(f"Wrote {report_dir / 'daily_candidates.csv'}")
    print(f"Wrote {report_dir / 'equity_curve.csv'}")
    print(f"Wrote {report_dir / 'trades.csv'}")


if __name__ == '__main__':
    main()
